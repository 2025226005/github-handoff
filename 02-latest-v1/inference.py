"""Combined grayscale restoration and feature-guided color inference.

Pipeline
--------
1. Convert each post-disaster RGB tile to grayscale.
2. Run the frozen ChangeMamba-CMDD checkpoint to restore building structure,
   predict the building mask, and extract four Mamba feature scales.
3. Run the trained feature-guided colorizer to predict Cb/Cr chroma.
4. Blend overlapping tiles in linear luma/chroma space and convert to RGB once.

The global blend accumulates ``mask * delta`` terms. This applies the soft
building mask exactly once and avoids both tile seams and an accidental M^2
attenuation of the grayscale restoration.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image, ImageOps

if __package__:  # Support ``python -m CMDD.inference``.
    from .old.infer_changemamba_guided import (
        blending_window,
        discover_images,
        load_model as load_gray_model,
        output_base,
        pad_to_tile,
        probability_to_pil,
        resolve_device,
        tile_starts,
    )
    from .color_train import (
        DEFAULT_GRAY_CHECKPOINT,
        MambaFeatureColorizer,
        PACKAGED_GRAY_CHECKPOINT,
        luma_chroma_to_normalized_rgb,
        normalized_rgb_to_chroma,
        normalized_rgb_to_luma,
    )
    from .train import (
        set_requires_grad,
        torch_load_checkpoint,
    )
else:  # Support ``python inference.py``.
    from old.infer_changemamba_guided import (
        blending_window,
        discover_images,
        load_model as load_gray_model,
        output_base,
        pad_to_tile,
        probability_to_pil,
        resolve_device,
        tile_starts,
    )
    from color_train import (
        DEFAULT_GRAY_CHECKPOINT,
        MambaFeatureColorizer,
        PACKAGED_GRAY_CHECKPOINT,
        luma_chroma_to_normalized_rgb,
        normalized_rgb_to_chroma,
        normalized_rgb_to_luma,
    )
    from train import (
        set_requires_grad,
        torch_load_checkpoint,
    )


SCRIPT_DIR = Path(__file__).resolve().parent
LEGACY_COLOR_CHECKPOINT = (
    SCRIPT_DIR
    / "runs_newcolor_changemamba"
    / "checkpoints"
    / "best.pth"
)
DEFAULT_COLOR_CHECKPOINT = (
    LEGACY_COLOR_CHECKPOINT
    if LEGACY_COLOR_CHECKPOINT.is_file()
    else SCRIPT_DIR / "ckpoint" / "runs_newcolor_changemamba" / "best.pth"
)
PACKAGED_GRAY_SHA256 = "2bbc46a6226c27fe45a6b6be761c17b48574c6cec9010c613164bf1ff2b8d721"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Restore grayscale building structure and add ChangeMamba-guided color."
        )
    )
    parser.add_argument(
        "--color-checkpoint",
        type=Path,
        default=DEFAULT_COLOR_CHECKPOINT,
    )
    parser.add_argument(
        "--gray-checkpoint",
        type=Path,
        default=None,
        help="Override the grayscale teacher recorded in the color checkpoint.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "inference_newcolor_changemamba",
    )
    parser.add_argument("--changemamba-root", type=Path, default=None)
    parser.add_argument("--mamba-cfg", type=Path, default=None)
    parser.add_argument(
        "--allow-gray-mismatch",
        action="store_true",
        help="Allow a grayscale checkpoint epoch different from color training.",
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
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=1024,
        help="Must be a multiple of 256 for the eight-level color U-Net.",
    )
    parser.add_argument("--tile-overlap", type=int, default=128)
    parser.add_argument("--tile-batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--binary-composite",
        action="store_true",
        help="Use the thresholded building mask for both structure and color.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--save-preview",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.color_checkpoint.is_file():
        raise FileNotFoundError(
            f"Color checkpoint not found: {args.color_checkpoint}"
        )
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")
    if args.gray_checkpoint is not None and not args.gray_checkpoint.is_file():
        raise FileNotFoundError(
            f"Grayscale checkpoint not found: {args.gray_checkpoint}"
        )
    if (
        args.input.is_dir()
        and args.input.resolve() == args.output_dir.resolve()
    ):
        raise ValueError(
            "--output-dir must be different from the input directory."
        )
    if args.tile_size < 256 or args.tile_size % 256 != 0:
        raise ValueError("--tile-size must be a multiple of 256 and at least 256.")
    if not 0 <= args.tile_overlap < args.tile_size:
        raise ValueError("--tile-overlap must satisfy 0 <= overlap < tile size.")
    if args.tile_batch_size < 1:
        raise ValueError("--tile-batch-size must be positive.")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")


def _strip_module_prefix(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if state and all(key.startswith("module.") for key in state):
        return {key[len("module.") :]: value for key, value in state.items()}
    return dict(state)


def _first_existing(candidates: list[Path | None], description: str) -> Path:
    checked: list[Path] = []
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate)
        alternatives = [path]
        if not path.is_absolute():
            alternatives.append(SCRIPT_DIR / path)
        for alternative in alternatives:
            checked.append(alternative)
            if alternative.is_file():
                return alternative.resolve()
    rendered = ", ".join(str(path) for path in checked)
    raise FileNotFoundError(f"{description} not found. Checked: {rendered}")


def _existing_candidate(candidate: Path | None) -> Path | None:
    if candidate is None:
        return None
    path = Path(candidate)
    alternatives = [path]
    if not path.is_absolute():
        alternatives.append(SCRIPT_DIR / path)
    for alternative in alternatives:
        if alternative.is_file():
            return alternative.resolve()
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_checkpoint_content(first: Path, second: Path) -> bool:
    try:
        if first.samefile(second):
            return True
    except OSError:
        pass
    if first.stat().st_size != second.stat().st_size:
        return False
    print("Verifying grayscale checkpoint copy by SHA-256...")
    return _file_sha256(first) == _file_sha256(second)


def load_pipeline(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, MambaFeatureColorizer, dict[str, Any]]:
    color_checkpoint = torch_load_checkpoint(args.color_checkpoint)
    if (
        not isinstance(color_checkpoint, Mapping)
        or "colorizer" not in color_checkpoint
    ):
        raise RuntimeError(
            "Expected a full color training checkpoint containing 'colorizer'."
        )
    saved_args = dict(color_checkpoint.get("args") or {})
    saved_gray_metadata = dict(color_checkpoint.get("gray_model") or {})
    saved_gray_argument = saved_args.get("gray_checkpoint")
    saved_gray_metadata_path = saved_gray_metadata.get("checkpoint")
    recorded_gray_path = (
        Path(saved_gray_metadata_path)
        if saved_gray_metadata_path
        else None
    )
    recorded_gray_checkpoint = _existing_candidate(recorded_gray_path)
    if (
        recorded_gray_checkpoint is None
        and recorded_gray_path is not None
        and recorded_gray_path.parts[-3:] == (
            "runs_changemamba_guided_v2", "checkpoints", "best.pth"
        )
    ):
        # Verify the packaged v2 file before treating it as the relocated teacher.
        for candidate in dict.fromkeys(
            (args.gray_checkpoint, DEFAULT_GRAY_CHECKPOINT, PACKAGED_GRAY_CHECKPOINT)
        ):
            relocated = _existing_candidate(candidate)
            if relocated is not None and _file_sha256(relocated) == PACKAGED_GRAY_SHA256:
                recorded_gray_checkpoint = relocated
                break

    if args.gray_checkpoint is not None:
        gray_checkpoint = args.gray_checkpoint.resolve()
        if (
            recorded_gray_checkpoint is not None
            and not args.allow_gray_mismatch
            and not _same_checkpoint_content(
                recorded_gray_checkpoint,
                gray_checkpoint,
            )
        ):
            raise RuntimeError(
                "--gray-checkpoint is not the teacher recorded by color "
                "training. Pass the matching file or use "
                "--allow-gray-mismatch intentionally."
            )
        if (
            recorded_gray_path is not None
            and recorded_gray_checkpoint is None
            and not args.allow_gray_mismatch
        ):
            raise RuntimeError(
                "The grayscale teacher recorded by color training is no "
                "longer available, so the override cannot be verified. "
                "Restore the recorded file or use --allow-gray-mismatch "
                "intentionally."
            )
    elif recorded_gray_checkpoint is not None:
        gray_checkpoint = recorded_gray_checkpoint
    else:
        gray_checkpoint = _first_existing(
            [
                Path(saved_gray_argument) if saved_gray_argument else None,
                DEFAULT_GRAY_CHECKPOINT,
            ],
            "Grayscale checkpoint",
        )
        if recorded_gray_path is not None and not args.allow_gray_mismatch:
            raise RuntimeError(
                "The grayscale teacher recorded by color training is no "
                f"longer available: {recorded_gray_path}. Pass its new path "
                "with --gray-checkpoint and --allow-gray-mismatch after "
                "confirming that it is the same checkpoint."
            )

    color_state = _strip_module_prefix(color_checkpoint["colorizer"])
    color_metadata = {
        "checkpoint": str(args.color_checkpoint.resolve()),
        "epoch": int(color_checkpoint.get("epoch", -1)),
        "global_step": int(color_checkpoint.get("global_step", -1)),
        "best_chroma": float(color_checkpoint.get("best_chroma", float("nan"))),
    }
    expected_gray_identity = {
        name: saved_gray_metadata.get(name)
        for name in (
            "epoch",
            "global_step",
            "fpn_width",
            "guide_channels",
            "residual_blocks",
        )
        if saved_gray_metadata.get(name) is not None
    }
    del color_checkpoint
    gc.collect()

    gray_loader_args = SimpleNamespace(
        checkpoint=gray_checkpoint,
        changemamba_root=args.changemamba_root,
        mamba_cfg=args.mamba_cfg,
    )
    gray_model, gray_metadata = load_gray_model(gray_loader_args, device)
    identity_mismatches = [
        (
            name,
            expected,
            gray_metadata.get(name),
        )
        for name, expected in expected_gray_identity.items()
        if int(expected) != int(gray_metadata.get(name, -1))
    ]
    if identity_mismatches and not args.allow_gray_mismatch:
        rendered_mismatches = ", ".join(
            f"{name}: trained={expected}, selected={actual}"
            for name, expected, actual in identity_mismatches
        )
        raise RuntimeError(
            "The selected grayscale checkpoint is not the teacher used for "
            f"color training ({rendered_mismatches}). Pass the matching "
            "checkpoint or use --allow-gray-mismatch intentionally."
        )

    encoder_dims = tuple(int(value) for value in gray_model.encoder.dims)
    colorizer = MambaFeatureColorizer(encoder_dims)
    try:
        colorizer.load_state_dict(color_state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Color checkpoint architecture does not match the grayscale "
            f"feature dimensions {encoder_dims}."
        ) from exc
    del color_state
    gc.collect()

    colorizer.to(device).eval()
    gray_model.eval()
    set_requires_grad(gray_model, False)
    set_requires_grad(colorizer, False)
    metadata = {
        "color_model": color_metadata,
        "gray_model": gray_metadata,
        "encoder_dims": list(encoder_dims),
    }
    return gray_model, colorizer, metadata


def load_rgb(path: Path) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.load()
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)
    return image, tensor * 2.0 - 1.0


def normalized_luma_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        ((tensor.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="L")


def normalized_rgb_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        ((tensor.clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


@torch.inference_mode()
def tiled_color_prediction(
    gray_model: torch.nn.Module,
    colorizer: MambaFeatureColorizer,
    post: torch.Tensor,
    device: torch.device,
    tile_size: int,
    overlap: int,
    tile_batch_size: int,
    amp_enabled: bool,
    threshold: float,
    binary_composite: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    padded, original_height, original_width = pad_to_tile(post, tile_size)
    padded_height, padded_width = padded.shape[-2:]
    stride = tile_size - overlap
    coordinates = [
        (top, left)
        for top in tile_starts(padded_height, tile_size, stride)
        for left in tile_starts(padded_width, tile_size, stride)
    ]

    mask_numerator = torch.zeros(
        (1, padded_height, padded_width),
        dtype=torch.float32,
    )
    gray_delta_numerator = torch.zeros_like(mask_numerator)
    chroma_delta_numerator = torch.zeros(
        (2, padded_height, padded_width),
        dtype=torch.float32,
    )
    weight_sum = torch.zeros_like(mask_numerator)
    window = blending_window(tile_size)

    total = len(coordinates)
    for batch_start in range(0, total, tile_batch_size):
        batch_coordinates = coordinates[
            batch_start : batch_start + tile_batch_size
        ]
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
            post_luma = normalized_rgb_to_luma(tiles)
            post_chroma = normalized_rgb_to_chroma(tiles)
            gray_output = gray_model(
                post_luma,
                target_mask=None,
                teacher_ratio=0.0,
            )
            predicted_mask = gray_output["predicted_mask"]
            raw_gray = gray_output["raw_restoration"]
            restored_luma = gray_output["restored"]
            predicted_chroma = colorizer(
                restored_luma,
                post_chroma,
                predicted_mask,
                gray_output["encoder_features"],
            )

        masks_cpu = predicted_mask.float().cpu()
        gray_deltas_cpu = (raw_gray - post_luma).float().cpu()
        chroma_deltas_cpu = (predicted_chroma - post_chroma).float().cpu()
        for index, (top, left) in enumerate(batch_coordinates):
            weighted_mask = masks_cpu[index] * window
            mask_numerator[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += weighted_mask
            gray_delta_numerator[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += gray_deltas_cpu[index] * weighted_mask
            chroma_delta_numerator[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += chroma_deltas_cpu[index] * weighted_mask
            weight_sum[
                :,
                top : top + tile_size,
                left : left + tile_size,
            ] += window

        completed = min(batch_start + len(batch_coordinates), total)
        print(f"\r  tiles: {completed}/{total}", end="", flush=True)
        del (
            tiles,
            post_luma,
            post_chroma,
            gray_output,
            predicted_mask,
            raw_gray,
            restored_luma,
            predicted_chroma,
            masks_cpu,
            gray_deltas_cpu,
            chroma_deltas_cpu,
        )
    print()

    weight_denominator = weight_sum.clamp_min(1e-6)
    probability = (mask_numerator / weight_denominator).clamp(0.0, 1.0)
    binary = (probability >= threshold).to(probability.dtype)
    composite_mask = binary if binary_composite else probability

    conditional_gray_delta = torch.where(
        mask_numerator > 1e-6,
        gray_delta_numerator / mask_numerator.clamp_min(1e-6),
        torch.zeros_like(gray_delta_numerator),
    )
    conditional_chroma_delta = torch.where(
        mask_numerator.expand_as(chroma_delta_numerator) > 1e-6,
        chroma_delta_numerator
        / mask_numerator.expand_as(chroma_delta_numerator).clamp_min(1e-6),
        torch.zeros_like(chroma_delta_numerator),
    )

    post_luma_full = normalized_rgb_to_luma(padded).squeeze(0)
    post_chroma_full = normalized_rgb_to_chroma(padded).squeeze(0)
    restored_luma = (
        post_luma_full + composite_mask * conditional_gray_delta
    ).clamp(-1.0, 1.0)
    restored_chroma = (
        post_chroma_full + composite_mask * conditional_chroma_delta
    ).clamp(-1.0, 1.0)
    restored_rgb = luma_chroma_to_normalized_rgb(
        restored_luma.unsqueeze(0),
        restored_chroma.unsqueeze(0),
    ).squeeze(0)

    crop = (
        slice(None),
        slice(0, original_height),
        slice(0, original_width),
    )
    return (
        restored_rgb[crop],
        restored_luma[crop],
        probability[crop],
        binary[crop],
    )


def save_outputs(
    base: Path,
    original: Image.Image,
    restored_rgb: torch.Tensor,
    restored_luma: torch.Tensor,
    probability: torch.Tensor,
    binary: torch.Tensor,
    save_preview: bool,
) -> dict[str, str]:
    color_image = normalized_rgb_to_pil(restored_rgb)
    gray_image = normalized_luma_to_pil(restored_luma)
    probability_image = probability_to_pil(probability)
    binary_image = probability_to_pil(binary)

    paths = {
        "color_restored": str(base.with_name(base.name + "_restored_color.png")),
        "gray_restored": str(base.with_name(base.name + "_restored_gray.png")),
        "mask_probability": str(base.with_name(base.name + "_mask.png")),
        "mask_binary": str(base.with_name(base.name + "_mask_binary.png")),
    }
    color_image.save(paths["color_restored"])
    gray_image.save(paths["gray_restored"])
    probability_image.save(paths["mask_probability"])
    binary_image.save(paths["mask_binary"])

    if save_preview:
        preview = Image.new("RGB", (original.width * 4, original.height))
        preview.paste(original, (0, 0))
        preview.paste(gray_image.convert("RGB"), (original.width, 0))
        preview.paste(probability_image.convert("RGB"), (original.width * 2, 0))
        preview.paste(color_image, (original.width * 3, 0))
        preview_path = str(base.with_name(base.name + "_preview.png"))
        preview.save(preview_path)
        paths["preview"] = preview_path
    return paths


def plan_output_bases(
    images: list[Path],
    input_path: Path,
    output_dir: Path,
) -> list[Path]:
    """Resolve every destination first so no input can overwrite another."""
    bases = [
        output_base(image_path, input_path, output_dir)
        for image_path in images
    ]
    owners: dict[str, Path] = {}
    for image_path, base in zip(images, bases):
        key = str(base.resolve()).casefold()
        previous = owners.get(key)
        if previous is not None:
            raise RuntimeError(
                "Two inputs would create the same output files: "
                f"{previous} and {image_path}. Rename one input or process "
                "them into separate output directories."
            )
        owners[key] = image_path
    return bases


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
    output_bases = plan_output_bases(
        images,
        args.input,
        args.output_dir,
    )

    print(f"Loading color checkpoint: {args.color_checkpoint}")
    gray_model, colorizer, metadata = load_pipeline(args, device)
    print(
        f"Loaded color epoch {metadata['color_model']['epoch']} and "
        f"gray epoch {metadata['gray_model']['epoch']} | "
        f"device={device} AMP={amp_enabled} images={len(images)}"
    )

    manifest: dict[str, Any] = {
        "models": metadata,
        "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap,
        "threshold": args.threshold,
        "binary_composite": args.binary_composite,
        "images": [],
    }
    for index, (image_path, base) in enumerate(
        zip(images, output_bases),
        start=1,
    ):
        print(f"[{index}/{len(images)}] {image_path}")
        original, post = load_rgb(image_path)
        restored_rgb, restored_luma, probability, binary = (
            tiled_color_prediction(
                gray_model=gray_model,
                colorizer=colorizer,
                post=post,
                device=device,
                tile_size=args.tile_size,
                overlap=args.tile_overlap,
                tile_batch_size=args.tile_batch_size,
                amp_enabled=amp_enabled,
                threshold=args.threshold,
                binary_composite=args.binary_composite,
            )
        )
        paths = save_outputs(
            base=base,
            original=original,
            restored_rgb=restored_rgb,
            restored_luma=restored_luma,
            probability=probability,
            binary=binary,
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
    print(f"Color inference finished. Outputs: {args.output_dir}")


if __name__ == "__main__":
    run(parse_args())
