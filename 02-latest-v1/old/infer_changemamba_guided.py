"""Inference for the ChangeMamba-guided CMDD restoration model.

The script loads a full checkpoint written by ``train.py``.
It predicts a building mask from a post-disaster image, reconstructs the
building content, and preserves the observed image outside the predicted mask.

Large source images are processed with overlapping tiles by default so that
512x512 training checkpoints can be used on an 8 GB GPU without resizing the
whole image.
"""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

if __package__ and "." in __package__:
    from ..train import (
        DEFAULT_CHANGEMAMBA_ROOT,
        DEFAULT_MAMBA_CONFIG,
        ChangeMambaGuidedCMDD,
        assert_selective_scan_runtime,
        import_changemamba,
        set_mamba_checkpointing,
        torch_load_checkpoint,
    )
else:  # Support ``python -m old.infer_changemamba_guided``.
    from train import (
        DEFAULT_CHANGEMAMBA_ROOT,
        DEFAULT_MAMBA_CONFIG,
        ChangeMambaGuidedCMDD,
        assert_selective_scan_runtime,
        import_changemamba,
        set_mamba_checkpointing,
        torch_load_checkpoint,
    )


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore pre-disaster buildings with a trained ChangeMamba-CMDD model."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Full training checkpoint, normally runs_changemamba_guided_v2/checkpoints/best.pth.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="A post-disaster image or a directory containing images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("inference_changemamba_guided"),
    )
    parser.add_argument(
        "--changemamba-root",
        type=Path,
        default=None,
        help="Override the ChangeMamba repository stored in the checkpoint.",
    )
    parser.add_argument(
        "--mamba-cfg",
        type=Path,
        default=None,
        help="Override the VMamba YAML stored in the checkpoint.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA float16 autocast.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Square tile size. Use a multiple of 32 matching the training crop.",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=64,
        help="Overlap between adjacent tiles.",
    )
    parser.add_argument(
        "--tile-batch-size",
        type=int,
        default=1,
        help="Tiles evaluated together. Keep this at 1 on an 8 GB GPU.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used for the saved binary mask.",
    )
    parser.add_argument(
        "--binary-composite",
        action="store_true",
        help="Use the thresholded mask for the restored output instead of the soft mask.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search input subdirectories recursively.",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Also save the generator output before building-mask compositing.",
    )
    parser.add_argument(
        "--save-preview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save a post | probability mask | restored comparison image.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")
    if args.tile_size < 32 or args.tile_size % 32 != 0:
        raise ValueError("--tile-size must be a multiple of 32 and at least 32.")
    if not 0 <= args.tile_overlap < args.tile_size:
        raise ValueError("--tile-overlap must satisfy 0 <= overlap < tile size.")
    if args.tile_batch_size < 1:
        raise ValueError("--tile-batch-size must be positive.")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if name == "cpu":
        raise RuntimeError(
            "This ChangeMamba configuration uses a custom CUDA selective-scan kernel. "
            "Run inference with a CUDA-enabled Linux/WSL PyTorch environment."
        )
    return torch.device(name)


def _existing_path(
    override: Path | None,
    saved_value: Any,
    fallback: Path,
    description: str,
) -> Path:
    candidates: list[Path] = []
    if override is not None:
        candidates.append(override)
    if saved_value:
        candidates.append(Path(str(saved_value)))
    candidates.append(fallback)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"{description} not found. Checked: {rendered}")


def _strip_module_prefix(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if state and all(key.startswith("module.") for key in state):
        return {key[len("module.") :]: value for key, value in state.items()}
    return dict(state)


def load_model(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[ChangeMambaGuidedCMDD, dict[str, Any]]:
    checkpoint = torch_load_checkpoint(args.checkpoint)
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise RuntimeError(
            "Expected a full grayscale training checkpoint containing 'model'."
        )

    if not checkpoint.get("args"):
        raise RuntimeError(
            "The checkpoint has no saved architecture arguments. Use a full checkpoint "
            "written by train.py."
        )
    saved_args = dict(checkpoint["args"])
    required_architecture_args = ("fpn_width", "guide_channels", "residual_blocks")
    missing_architecture_args = [
        name for name in required_architecture_args if name not in saved_args
    ]
    if missing_architecture_args:
        raise RuntimeError(
            "Checkpoint is missing architecture arguments: "
            + ", ".join(missing_architecture_args)
        )
    changemamba_root = _existing_path(
        args.changemamba_root,
        saved_args.get("changemamba_root"),
        DEFAULT_CHANGEMAMBA_ROOT,
        "ChangeMamba repository",
    )
    mamba_cfg = _existing_path(
        args.mamba_cfg,
        saved_args.get("mamba_cfg"),
        DEFAULT_MAMBA_CONFIG,
        "VMamba config",
    )

    api = import_changemamba(changemamba_root)
    config_args = SimpleNamespace(
        cfg=str(mamba_cfg),
        opts=None,
        use_checkpoint=False,
    )
    config = api["get_config"](config_args)
    assert_selective_scan_runtime(config)
    backbone_kwargs = api["get_vssm_kwargs"](config)
    backbone = api["Backbone_VSSM"](
        out_indices=(0, 1, 2, 3),
        pretrained=None,
        **backbone_kwargs,
    )

    architecture = {
        "fpn_width": int(saved_args.get("fpn_width", 96)),
        "guide_channels": int(saved_args.get("guide_channels", 8)),
        "residual_blocks": int(saved_args.get("residual_blocks", 9)),
    }
    model = ChangeMambaGuidedCMDD(
        encoder=backbone,
        **architecture,
    )
    model_state = _strip_module_prefix(checkpoint["model"])
    try:
        model.load_state_dict(model_state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint/model architecture mismatch. Use the VMamba config and "
            "architecture arguments stored with this checkpoint."
        ) from exc

    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "epoch": int(checkpoint.get("epoch", -1)),
        "global_step": int(checkpoint.get("global_step", -1)),
        "changemamba_root": str(changemamba_root),
        "mamba_cfg": str(mamba_cfg),
        **architecture,
    }

    del model_state
    del checkpoint
    gc.collect()

    model.to(device)
    model.eval()
    set_mamba_checkpointing(model.encoder, False)
    return model, metadata


def discover_images(input_path: Path, recursive: bool, output_dir: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported input extension: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise ValueError(f"Input must be an image or directory: {input_path}")

    iterator: Iterable[Path]
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    output_resolved = output_dir.resolve()
    images = []
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            path.resolve().relative_to(output_resolved)
        except ValueError:
            images.append(path)
    return sorted(images)


def load_grayscale(path: Path) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("L")
        image.load()
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).unsqueeze(0).unsqueeze(0)
    tensor = tensor * 2.0 - 1.0
    return image, tensor


def pad_to_tile(image: torch.Tensor, tile_size: int) -> tuple[torch.Tensor, int, int]:
    height, width = image.shape[-2:]
    pad_bottom = max(0, tile_size - height)
    pad_right = max(0, tile_size - width)
    if pad_bottom == 0 and pad_right == 0:
        return image, height, width

    can_reflect = (
        height > 1
        and width > 1
        and pad_bottom < height
        and pad_right < width
    )
    mode = "reflect" if can_reflect else "replicate"
    padded = F.pad(image, (0, pad_right, 0, pad_bottom), mode=mode)
    return padded, height, width


def tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def blending_window(tile_size: int) -> torch.Tensor:
    axis = torch.hann_window(tile_size, periodic=False, dtype=torch.float32)
    axis = axis.clamp_min(0.05)
    return torch.outer(axis, axis).unsqueeze(0)


@torch.inference_mode()
def tiled_prediction(
    model: ChangeMambaGuidedCMDD,
    post: torch.Tensor,
    device: torch.device,
    tile_size: int,
    overlap: int,
    tile_batch_size: int,
    amp_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded, original_height, original_width = pad_to_tile(post, tile_size)
    padded_height, padded_width = padded.shape[-2:]
    stride = tile_size - overlap
    coordinates = [
        (top, left)
        for top in tile_starts(padded_height, tile_size, stride)
        for left in tile_starts(padded_width, tile_size, stride)
    ]

    mask_sum = torch.zeros((1, padded_height, padded_width), dtype=torch.float32)
    masked_raw_sum = torch.zeros_like(mask_sum)
    weight_sum = torch.zeros_like(mask_sum)
    window = blending_window(tile_size)

    total = len(coordinates)
    for batch_start in range(0, total, tile_batch_size):
        batch_coordinates = coordinates[batch_start : batch_start + tile_batch_size]
        tiles = torch.cat(
            [
                padded[
                    :,
                    :,
                    top : top + tile_size,
                    left : left + tile_size,
                ]
                for top, left in batch_coordinates
            ],
            dim=0,
        ).to(device, non_blocking=True)

        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else nullcontext()
        )
        with autocast_context:
            output = model(tiles, target_mask=None, teacher_ratio=0.0)

        predicted_masks = output["predicted_mask"].float().cpu()
        raw_restorations = output["raw_restoration"].float().cpu()
        for index, (top, left) in enumerate(batch_coordinates):
            mask_sum[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += predicted_masks[index] * window
            masked_raw_sum[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += (
                raw_restorations[index]
                * predicted_masks[index]
                * window
            )
            weight_sum[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += window

        completed = min(batch_start + len(batch_coordinates), total)
        print(f"\r  tiles: {completed}/{total}", end="", flush=True)
    print()

    denominator = weight_sum.clamp_min(1e-6)
    mask = (mask_sum / denominator).clamp(0.0, 1.0)
    padded_post = padded.squeeze(0)
    raw = torch.where(
        mask_sum > 1e-6,
        masked_raw_sum / mask_sum.clamp_min(1e-6),
        padded_post,
    ).clamp(-1.0, 1.0)
    return (
        mask[:, :original_height, :original_width],
        raw[:, :original_height, :original_width],
    )


def normalized_tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        ((tensor.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="L")


def probability_to_pil(probability: torch.Tensor) -> Image.Image:
    array = (
        (probability.squeeze(0).clamp(0.0, 1.0) * 255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="L")


def output_base(
    image_path: Path,
    input_path: Path,
    output_dir: Path,
) -> Path:
    if input_path.is_file():
        relative_parent = Path()
    else:
        relative_parent = image_path.parent.relative_to(input_path)
    destination = output_dir / relative_parent
    destination.mkdir(parents=True, exist_ok=True)
    return destination / image_path.stem


def save_outputs(
    base: Path,
    original: Image.Image,
    restored: torch.Tensor,
    probability: torch.Tensor,
    binary: torch.Tensor,
    raw: torch.Tensor,
    save_raw: bool,
    save_preview: bool,
) -> dict[str, str]:
    restored_image = normalized_tensor_to_pil(restored)
    probability_image = probability_to_pil(probability)
    binary_image = probability_to_pil(binary)

    paths = {
        "restored": str(base.with_name(base.name + "_restored.png")),
        "mask_probability": str(base.with_name(base.name + "_mask.png")),
        "mask_binary": str(base.with_name(base.name + "_mask_binary.png")),
    }
    restored_image.save(paths["restored"])
    probability_image.save(paths["mask_probability"])
    binary_image.save(paths["mask_binary"])

    if save_raw:
        raw_path = str(base.with_name(base.name + "_raw.png"))
        normalized_tensor_to_pil(raw).save(raw_path)
        paths["raw"] = raw_path

    if save_preview:
        preview = Image.new("L", (original.width * 3, original.height))
        preview.paste(original, (0, 0))
        preview.paste(probability_image, (original.width, 0))
        preview.paste(restored_image, (original.width * 2, 0))
        preview_path = str(base.with_name(base.name + "_preview.png"))
        preview.save(preview_path)
        paths["preview"] = preview_path
    return paths


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    images = discover_images(args.input, args.recursive, args.output_dir)
    if not images:
        raise RuntimeError(f"No supported images found under {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {args.checkpoint}")
    model, metadata = load_model(args, device)
    print(
        f"Loaded epoch {metadata['epoch']} | device={device} | AMP={amp_enabled} | "
        f"images={len(images)}"
    )

    manifest: dict[str, Any] = {
        "model": metadata,
        "threshold": args.threshold,
        "binary_composite": args.binary_composite,
        "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap,
        "images": [],
    }

    for index, image_path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] {image_path}")
        original, post = load_grayscale(image_path)
        probability, raw = tiled_prediction(
            model=model,
            post=post,
            device=device,
            tile_size=args.tile_size,
            overlap=args.tile_overlap,
            tile_batch_size=args.tile_batch_size,
            amp_enabled=amp_enabled,
        )
        binary = (probability >= args.threshold).to(probability.dtype)
        composite_mask = binary if args.binary_composite else probability
        restored = (
            post.squeeze(0) * (1.0 - composite_mask)
            + raw * composite_mask
        ).clamp(-1.0, 1.0)

        base = output_base(image_path, args.input, args.output_dir)
        paths = save_outputs(
            base=base,
            original=original,
            restored=restored,
            probability=probability,
            binary=binary,
            raw=raw,
            save_raw=args.save_raw,
            save_preview=args.save_preview,
        )
        manifest["images"].append(
            {
                "input": str(image_path.resolve()),
                "width": original.width,
                "height": original.height,
                **paths,
            }
        )

    manifest_path = args.output_dir / "inference_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"Inference finished. Outputs: {args.output_dir}")


if __name__ == "__main__":
    run(parse_args())
