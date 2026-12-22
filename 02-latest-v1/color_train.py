"""Train a ChangeMamba-feature-guided colorizer for CMDD outputs.

Unlike the historical ``colortrain.py``, this script does not feed grayscale
made from the ground-truth pre-disaster image directly to the colorizer.
Instead, a frozen, fully trained ChangeMamba-CMDD checkpoint produces:

* the restored grayscale image used at real inference time,
* its predicted building mask, and
* four ChangeMamba feature scales.

The trainable U-Net predicts only two chroma channels. Luminance always comes
from the frozen grayscale restoration, so the color stage cannot erase or
reshape the buildings reconstructed by CMDD.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

if __package__:  # Support ``python -m CMDD.color_train``.
    from .old.infer_changemamba_guided import load_model as load_gray_model
    from .train import (
        DeepDiscriminator,
        atomic_torch_save,
        feature_matching_loss,
        hinge_discriminator_loss,
        masked_l1,
        seed_everything,
        set_requires_grad,
        torch_load_checkpoint,
    )
else:  # Support ``python color_train.py``.
    from old.infer_changemamba_guided import load_model as load_gray_model
    from train import (
        DeepDiscriminator,
        atomic_torch_save,
        feature_matching_loss,
        hinge_discriminator_loss,
        masked_l1,
        seed_everything,
        set_requires_grad,
        torch_load_checkpoint,
    )


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT_CANDIDATES = (
    Path("/mnt/c/000/dataset/DATA/train3"),
    Path("C:/000/dataset/DATA/train3"),
    SCRIPT_DIR / "DATA" / "train3",
)
DEFAULT_DATA_ROOT = next(
    (candidate for candidate in DATA_ROOT_CANDIDATES if candidate.is_dir()),
    DATA_ROOT_CANDIDATES[-1],
)
LEGACY_GRAY_CHECKPOINT = (
    SCRIPT_DIR
    / "runs_changemamba_guided_v2"
    / "checkpoints"
    / "best.pth"
)
PACKAGED_GRAY_CHECKPOINT = (
    SCRIPT_DIR / "ckpoint" / "runs_changemamba_guided" / "v2" / "best.pth"
)
DEFAULT_GRAY_CHECKPOINT = (
    LEGACY_GRAY_CHECKPOINT
    if LEGACY_GRAY_CHECKPOINT.is_file()
    else PACKAGED_GRAY_CHECKPOINT
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train colorization from frozen ChangeMamba-CMDD restoration and "
            "multi-scale building features."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--gray-checkpoint",
        type=Path,
        default=DEFAULT_GRAY_CHECKPOINT,
        help="Full v2 grayscale checkpoint containing the trained building guide.",
    )
    parser.add_argument("--changemamba-root", type=Path, default=None)
    parser.add_argument("--mamba-cfg", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "runs_newcolor_changemamba",
    )
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument(
        "--building-crop-prob",
        type=float,
        default=0.8,
        help="Probability of choosing a crop around a labelled building pixel.",
    )

    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-chroma", type=float, default=100.0)
    parser.add_argument("--lambda-identity", type=float, default=10.0)
    parser.add_argument("--lambda-rgb", type=float, default=10.0)
    parser.add_argument("--lambda-gan", type=float, default=0.2)
    parser.add_argument("--lambda-fm", type=float, default=5.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--amp-init-scale",
        type=float,
        default=256.0,
        help="Initial GradScaler value. A conservative value avoids skipped first steps.",
    )
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.data_root}")
    if not args.gray_checkpoint.is_file():
        raise FileNotFoundError(
            f"Grayscale ChangeMamba checkpoint not found: {args.gray_checkpoint}"
        )
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid epochs, batch size, or worker count.")
    if args.crop_size < 256 or args.crop_size % 256 != 0:
        raise ValueError("--crop-size must be a multiple of 256 and at least 256.")
    if not 0.0 <= args.building_crop_prob <= 1.0:
        raise ValueError("--building-crop-prob must be between 0 and 1.")
    if args.lr <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if args.amp_init_scale <= 0.0:
        raise ValueError("--amp-init-scale must be positive.")
    loss_names = (
        "lambda_chroma",
        "lambda_identity",
        "lambda_rgb",
        "lambda_gan",
        "lambda_fm",
    )
    if any(getattr(args, name) < 0.0 for name in loss_names):
        raise ValueError("Loss weights must be non-negative.")
    if args.log_every < 1 or args.save_every < 1:
        raise ValueError("--log-every and --save-every must be positive.")


def normalized_rgb_to_luma(rgb: torch.Tensor) -> torch.Tensor:
    """BT.601 luma in the same [-1, 1] range as the input."""
    rgb_01 = (rgb + 1.0) * 0.5
    luma_01 = (
        0.299 * rgb_01[:, 0:1]
        + 0.587 * rgb_01[:, 1:2]
        + 0.114 * rgb_01[:, 2:3]
    )
    return luma_01 * 2.0 - 1.0


def normalized_rgb_to_chroma(rgb: torch.Tensor) -> torch.Tensor:
    """Return centered BT.601 Cb/Cr scaled approximately to [-1, 1]."""
    rgb_01 = (rgb + 1.0) * 0.5
    red, green, blue = rgb_01[:, 0:1], rgb_01[:, 1:2], rgb_01[:, 2:3]
    cb = -0.337472 * red - 0.662528 * green + blue
    cr = red - 0.836688 * green - 0.163312 * blue
    return torch.cat([cb, cr], dim=1).clamp(-1.0, 1.0)


def luma_chroma_to_normalized_rgb(
    luma: torch.Tensor,
    chroma: torch.Tensor,
) -> torch.Tensor:
    """Combine normalized luma and centered Cb/Cr into normalized RGB."""
    luma_01 = (luma + 1.0) * 0.5
    cb, cr = chroma[:, 0:1], chroma[:, 1:2]
    red = luma_01 + 0.701 * cr
    green = luma_01 - 0.172068 * cb - 0.357068 * cr
    blue = luma_01 + 0.886 * cb
    rgb_01 = torch.cat([red, green, blue], dim=1).clamp(0.0, 1.0)
    return rgb_01 * 2.0 - 1.0


def mask_dice_score(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = probability >= 0.5
    truth = target >= 0.5
    intersection = (prediction & truth).sum(dim=(1, 2, 3)).float()
    denominator = prediction.sum(dim=(1, 2, 3)) + truth.sum(dim=(1, 2, 3))
    return ((2.0 * intersection + 1.0) / (denominator.float() + 1.0)).mean()


class RGBBuildingDataset(Dataset):
    """Aligned RGB post/pre pairs plus JSON building masks."""

    def __init__(
        self,
        root: Path,
        crop_size: int,
        building_crop_probability: float,
    ):
        self.root = root
        self.post_dir = root / "post"
        self.pre_dir = root / "pre"
        self.label_dir = root / "label"
        for directory in (self.post_dir, self.pre_dir, self.label_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Required dataset directory missing: {directory}")
        self.crop_size = crop_size
        self.building_crop_probability = building_crop_probability
        self.samples = self._scan()

    @staticmethod
    def _key(path: Path) -> str:
        return path.stem.replace("destroyed_", "").replace("_destroyed", "")

    def _scan(self) -> list[dict[str, Path]]:
        posts = {
            self._key(path): path
            for path in self.post_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        pres = {
            self._key(path): path
            for path in self.pre_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        labels = {
            self._key(path): path
            for path in self.label_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".json"
        }
        keys = sorted(set(posts) & set(pres) & set(labels))
        print(f"Color dataset matched: {len(keys)} RGB post/pre/label triples")
        return [
            {
                "key": key,
                "post": posts[key],
                "pre": pres[key],
                "label": labels[key],
            }
            for key in keys
        ]

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _open_rgb(path: Path) -> Image.Image:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
        return image

    @staticmethod
    def _masks_from_json(
        path: Path,
        size: tuple[int, int],
    ) -> tuple[Image.Image, Image.Image]:
        with path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)
        house = Image.new("L", size, 0)
        greenhouse = Image.new("L", size, 0)
        house_draw = ImageDraw.Draw(house)
        greenhouse_draw = ImageDraw.Draw(greenhouse)
        for shape in annotation.get("shapes", []):
            points = [
                (float(point[0]), float(point[1]))
                for point in shape.get("points", [])
                if len(point) >= 2
            ]
            if len(points) < 3:
                continue
            label = str(shape.get("label", "")).lower()
            draw = greenhouse_draw if "greenhouse" in label else house_draw
            draw.polygon(points, fill=255)
        return house, greenhouse

    @staticmethod
    def _pad_to_crop(
        images: Sequence[Image.Image],
        crop_size: int,
    ) -> list[Image.Image]:
        width, height = images[0].size
        right = max(0, crop_size - width)
        bottom = max(0, crop_size - height)
        if right == 0 and bottom == 0:
            return list(images)
        return [
            ImageOps.expand(image, border=(0, 0, right, bottom), fill=0)
            for image in images
        ]

    def _crop_origin(
        self,
        union_mask: Image.Image,
    ) -> tuple[int, int]:
        width, height = union_mask.size
        max_left = max(0, width - self.crop_size)
        max_top = max(0, height - self.crop_size)
        if (
            random.random() < self.building_crop_probability
            and union_mask.getbbox() is not None
        ):
            mask_array = np.asarray(union_mask, dtype=np.uint8)
            coordinates = np.argwhere(mask_array > 0)
            if len(coordinates):
                y, x = coordinates[random.randrange(len(coordinates))]
                jitter_x = random.randint(-self.crop_size // 4, self.crop_size // 4)
                jitter_y = random.randint(-self.crop_size // 4, self.crop_size // 4)
                left = min(max(0, int(x) - self.crop_size // 2 + jitter_x), max_left)
                top = min(max(0, int(y) - self.crop_size // 2 + jitter_y), max_top)
                return left, top
        return (
            random.randint(0, max_left) if max_left else 0,
            random.randint(0, max_top) if max_top else 0,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        post = self._open_rgb(sample["post"])
        pre = self._open_rgb(sample["pre"])
        if pre.size != post.size:
            pre = pre.resize(post.size, Image.Resampling.BILINEAR)
        house, greenhouse = self._masks_from_json(sample["label"], post.size)
        post, pre, house, greenhouse = self._pad_to_crop(
            (post, pre, house, greenhouse),
            self.crop_size,
        )
        union = Image.fromarray(
            np.maximum(
                np.asarray(house, dtype=np.uint8),
                np.asarray(greenhouse, dtype=np.uint8),
            ),
            mode="L",
        )
        left, top = self._crop_origin(union)
        crop_box = (
            left,
            top,
            left + self.crop_size,
            top + self.crop_size,
        )
        post = post.crop(crop_box)
        pre = pre.crop(crop_box)
        house = house.crop(crop_box)
        greenhouse = greenhouse.crop(crop_box)
        if random.random() < 0.5:
            post = ImageOps.mirror(post)
            pre = ImageOps.mirror(pre)
            house = ImageOps.mirror(house)
            greenhouse = ImageOps.mirror(greenhouse)

        post_tensor = TF.to_tensor(post) * 2.0 - 1.0
        pre_tensor = TF.to_tensor(pre) * 2.0 - 1.0
        house_tensor = (TF.to_tensor(house) > 0.5).float()
        greenhouse_tensor = (TF.to_tensor(greenhouse) > 0.5).float()
        return {
            "post": post_tensor,
            "pre": pre_tensor,
            "mask_h": house_tensor,
            "mask_g": greenhouse_tensor,
            "name": str(sample["key"]),
        }


class DownBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        normalize: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(input_channels, output_channels, 4, 2, 1, bias=False)
        ]
        if normalize:
            layers.append(nn.InstanceNorm2d(output_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class UpBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(input_channels, output_channels, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(output_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(
        self,
        tensor: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([self.block(tensor), skip], dim=1)


class FeatureFusion(nn.Module):
    def __init__(self, feature_channels: int, decoder_channels: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(feature_channels, decoder_channels, 1, bias=False),
            nn.InstanceNorm2d(decoder_channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        decoder: torch.Tensor,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        projected = self.projection(feature)
        if projected.shape[-2:] != decoder.shape[-2:]:
            projected = F.interpolate(
                projected,
                size=decoder.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return F.leaky_relu(decoder + projected, negative_slope=0.2)


class MambaFeatureColorizer(nn.Module):
    """U-Net chroma decoder with four direct ChangeMamba feature injections."""

    def __init__(self, encoder_dims: Sequence[int]):
        super().__init__()
        if len(encoder_dims) != 4:
            raise ValueError(f"Expected four ChangeMamba feature dims, got {encoder_dims}")

        # Input: restored luma (1), post Cb/Cr (2), predicted mask (1).
        self.down1 = DownBlock(4, 64, normalize=False)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.down4 = DownBlock(256, 512, dropout=0.5)
        self.down5 = DownBlock(512, 512, dropout=0.5)
        self.down6 = DownBlock(512, 512, dropout=0.5)
        self.down7 = DownBlock(512, 512, dropout=0.5)
        self.down8 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.fuse0 = FeatureFusion(int(encoder_dims[0]), 128)
        self.fuse1 = FeatureFusion(int(encoder_dims[1]), 256)
        self.fuse2 = FeatureFusion(int(encoder_dims[2]), 512)
        self.fuse3 = FeatureFusion(int(encoder_dims[3]), 512)

        self.up1 = UpBlock(512, 512, dropout=0.5)
        self.up2 = UpBlock(1024, 512, dropout=0.5)
        self.up3 = UpBlock(1024, 512, dropout=0.5)
        self.up4 = UpBlock(1024, 512, dropout=0.5)
        self.up5 = UpBlock(1024, 256)
        self.up6 = UpBlock(512, 128)
        self.up7 = UpBlock(256, 64)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 2, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        restored_luma: torch.Tensor,
        post_chroma: torch.Tensor,
        predicted_mask: torch.Tensor,
        mamba_features: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        condition = torch.cat(
            [restored_luma, post_chroma, predicted_mask],
            dim=1,
        )
        down1 = self.down1(condition)
        down2 = self.fuse0(self.down2(down1), mamba_features[0])
        down3 = self.fuse1(self.down3(down2), mamba_features[1])
        down4 = self.fuse2(self.down4(down3), mamba_features[2])
        down5 = self.fuse3(self.down5(down4), mamba_features[3])
        down6 = self.down6(down5)
        down7 = self.down7(down6)
        down8 = self.down8(down7)

        up1 = self.up1(down8, down7)
        up2 = self.up2(up1, down6)
        up3 = self.up3(up2, down5)
        up4 = self.up4(up3, down4)
        up5 = self.up5(up4, down3)
        up6 = self.up6(up5, down2)
        up7 = self.up7(up6, down1)
        return self.final(up7)


def build_gray_teacher(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    loader_args = SimpleNamespace(
        checkpoint=args.gray_checkpoint,
        changemamba_root=args.changemamba_root,
        mamba_cfg=args.mamba_cfg,
    )
    model, metadata = load_gray_model(loader_args, device)
    model.eval()
    set_requires_grad(model, False)
    return model, metadata


def save_training_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    best_chroma: float,
    colorizer: MambaFeatureColorizer,
    discriminator: DeepDiscriminator | None,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    scheduler_g: torch.optim.lr_scheduler.LRScheduler,
    scheduler_d: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    args: argparse.Namespace,
    gray_metadata: Mapping[str, Any],
) -> None:
    atomic_torch_save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "best_chroma": best_chroma,
            "colorizer": colorizer.state_dict(),
            "discriminator": (
                None if discriminator is None else discriminator.state_dict()
            ),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": (
                None if optimizer_d is None else optimizer_d.state_dict()
            ),
            "scheduler_g": scheduler_g.state_dict(),
            "scheduler_d": (
                None if scheduler_d is None else scheduler_d.state_dict()
            ),
            "scaler": scaler.state_dict(),
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "gray_model": dict(gray_metadata),
        },
        path,
    )


def load_resume_checkpoint(
    path: Path,
    colorizer: MambaFeatureColorizer,
    discriminator: DeepDiscriminator | None,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    scheduler_g: torch.optim.lr_scheduler.LRScheduler,
    scheduler_d: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
) -> tuple[int, int, float]:
    checkpoint = torch_load_checkpoint(path)
    colorizer.load_state_dict(checkpoint["colorizer"], strict=True)
    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    scheduler_g.load_state_dict(checkpoint["scheduler_g"])
    if discriminator is not None and checkpoint.get("discriminator") is not None:
        discriminator.load_state_dict(checkpoint["discriminator"], strict=True)
    if optimizer_d is not None and checkpoint.get("optimizer_d") is not None:
        optimizer_d.load_state_dict(checkpoint["optimizer_d"])
    if scheduler_d is not None and checkpoint.get("scheduler_d") is not None:
        scheduler_d.load_state_dict(checkpoint["scheduler_d"])
    if checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    return (
        int(checkpoint.get("epoch", -1)) + 1,
        int(checkpoint.get("global_step", 0)),
        float(checkpoint.get("best_chroma", math.inf)),
    )


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")


def make_preview(
    restored_luma: torch.Tensor,
    predicted_mask: torch.Tensor,
    post: torch.Tensor,
    fake_composite: torch.Tensor,
    real_composite: torch.Tensor,
    pre: torch.Tensor,
) -> torch.Tensor:
    luma_rgb = restored_luma[:1].repeat(1, 3, 1, 1)
    mask_rgb = predicted_mask[:1].repeat(1, 3, 1, 1) * 2.0 - 1.0
    return torch.cat(
        [
            luma_rgb,
            mask_rgb,
            post[:1],
            fake_composite[:1],
            real_composite[:1],
            pre[:1],
        ],
        dim=3,
    )


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "ChangeMamba color training requires a CUDA-enabled Linux/WSL environment."
        )
    device = torch.device("cuda")
    amp_enabled = bool(args.amp)
    torch.backends.cudnn.benchmark = True

    checkpoint_dir = args.output_dir / "checkpoints"
    sample_dir = args.output_dir / "samples"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading frozen grayscale teacher: {args.gray_checkpoint}")
    gray_model, gray_metadata = build_gray_teacher(args, device)
    encoder_dims = tuple(int(value) for value in gray_model.encoder.dims)
    colorizer = MambaFeatureColorizer(encoder_dims).to(device)

    use_adversarial = args.lambda_gan > 0.0 or args.lambda_fm > 0.0
    # D condition: restored luma (1) + post chroma (2) + predicted mask (1);
    # target RGB contributes another 3 channels.
    discriminator = (
        DeepDiscriminator(in_channels=7).to(device)
        if use_adversarial
        else None
    )

    optimizer_g = torch.optim.AdamW(
        colorizer.parameters(),
        lr=args.lr,
        betas=(0.5, 0.999),
        weight_decay=args.weight_decay,
    )
    optimizer_d = (
        torch.optim.Adam(
            discriminator.parameters(),
            lr=args.lr,
            betas=(0.5, 0.999),
        )
        if discriminator is not None
        else None
    )
    scheduler_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_g,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )
    scheduler_d = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_d,
            T_max=args.epochs,
            eta_min=args.lr * 0.01,
        )
        if optimizer_d is not None
        else None
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
        init_scale=args.amp_init_scale,
    )

    dataset = RGBBuildingDataset(
        root=args.data_root,
        crop_size=args.crop_size,
        building_crop_probability=args.building_crop_prob,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No RGB post/pre/label triples found under {args.data_root}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )

    start_epoch = 0
    global_step = 0
    best_chroma = math.inf
    if args.resume is not None:
        start_epoch, global_step, best_chroma = load_resume_checkpoint(
            args.resume,
            colorizer,
            discriminator,
            optimizer_g,
            optimizer_d,
            scheduler_g,
            scheduler_d,
            scaler,
        )
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    config_dump = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config_dump["encoder_dims"] = list(encoder_dims)
    config_dump["gray_model"] = gray_metadata
    with (args.output_dir / "training_config.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(config_dump, handle, ensure_ascii=False, indent=2)

    print(
        "New color training: frozen ChangeMamba-CMDD -> "
        "multi-scale feature U-Net -> Cb/Cr"
    )
    print(
        f"device={device} AMP={amp_enabled} samples={len(dataset)} "
        f"crop={args.crop_size} batch={args.batch_size}"
    )
    print(f"frozen Mamba dims: {encoder_dims}")
    print(
        "loss scope: GT building composite; discriminator cannot use "
        "immutable pre/post background or luminance differences"
    )

    metrics_path = args.output_dir / "metrics.jsonl"
    stop_training = False
    for epoch in range(start_epoch, args.epochs):
        colorizer.train()
        gray_model.eval()
        if discriminator is not None:
            discriminator.train()

        totals = {
            "g": 0.0,
            "d": 0.0,
            "chroma": 0.0,
            "identity": 0.0,
            "rgb": 0.0,
            "gan": 0.0,
            "fm": 0.0,
            "mask_dice": 0.0,
        }
        seen = 0
        last_preview: torch.Tensor | None = None

        for batch_index, batch in enumerate(loader):
            post = batch["post"].to(device, non_blocking=True).float()
            pre = batch["pre"].to(device, non_blocking=True).float()
            mask_h = batch["mask_h"].to(device, non_blocking=True).float()
            mask_g = batch["mask_g"].to(device, non_blocking=True).float()
            target_mask = torch.clamp(mask_h + mask_g, 0.0, 1.0)
            post_luma = normalized_rgb_to_luma(post)

            gray_autocast = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with torch.no_grad(), gray_autocast:
                gray_output = gray_model(
                    post_luma,
                    target_mask=None,
                    teacher_ratio=0.0,
                )
                restored_luma = gray_output["restored"].detach()
                predicted_mask = gray_output["predicted_mask"].detach()
                mamba_features = [
                    feature.detach()
                    for feature in gray_output["encoder_features"]
                ]
            del gray_output

            post_chroma = normalized_rgb_to_chroma(post)
            target_chroma = normalized_rgb_to_chroma(pre)
            discriminator_condition = torch.cat(
                [restored_luma, post_chroma, predicted_mask],
                dim=1,
            )

            optimizer_g.zero_grad(set_to_none=True)
            color_autocast = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with color_autocast:
                predicted_chroma = colorizer(
                    restored_luma,
                    post_chroma,
                    predicted_mask,
                    mamba_features,
                )
                generated_rgb = luma_chroma_to_normalized_rgb(
                    restored_luma,
                    predicted_chroma,
                )
                # The real GAN target uses the same frozen CMDD luminance as fake.
                # Therefore D can judge color only, not an error colorizer cannot fix.
                target_rgb_same_luma = luma_chroma_to_normalized_rgb(
                    restored_luma,
                    target_chroma,
                )
                fake_composite = (
                    post * (1.0 - target_mask)
                    + generated_rgb * target_mask
                )
                real_composite = (
                    post * (1.0 - target_mask)
                    + target_rgb_same_luma * target_mask
                )

            loss_d = post.new_zeros(())
            if discriminator is not None and optimizer_d is not None:
                set_requires_grad(discriminator, True)
                optimizer_d.zero_grad(set_to_none=True)
                with (
                    torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                    )
                    if amp_enabled
                    else nullcontext()
                ):
                    real_logits, _ = discriminator(
                        discriminator_condition.detach(),
                        real_composite,
                    )
                    fake_logits, _ = discriminator(
                        discriminator_condition.detach(),
                        fake_composite.detach(),
                    )
                    loss_d = hinge_discriminator_loss(real_logits, fake_logits)
                scaler.scale(loss_d).backward()
                scaler.step(optimizer_d)
                set_requires_grad(discriminator, False)

            with (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            ):
                raw_chroma = masked_l1(
                    predicted_chroma,
                    target_chroma,
                    target_mask,
                )
                raw_identity = masked_l1(
                    predicted_chroma,
                    post_chroma,
                    1.0 - target_mask,
                )
                raw_rgb = masked_l1(
                    generated_rgb,
                    target_rgb_same_luma,
                    target_mask,
                )

                raw_gan = post.new_zeros(())
                raw_fm = post.new_zeros(())
                if discriminator is not None:
                    fake_logits_g, fake_features = discriminator(
                        discriminator_condition,
                        fake_composite,
                    )
                    raw_gan = -fake_logits_g.mean()
                    if args.lambda_fm > 0.0:
                        with torch.no_grad():
                            _, real_features = discriminator(
                                discriminator_condition,
                                real_composite,
                            )
                        raw_fm = feature_matching_loss(
                            real_features,
                            fake_features,
                        )

                loss_g = (
                    args.lambda_chroma * raw_chroma
                    + args.lambda_identity * raw_identity
                    + args.lambda_rgb * raw_rgb
                    + args.lambda_gan * raw_gan
                    + args.lambda_fm * raw_fm
                )

            if not torch.isfinite(loss_g):
                raise FloatingPointError(
                    f"Non-finite colorizer loss at epoch {epoch}, batch {batch_index}"
                )
            scaler.scale(loss_g).backward()
            if args.grad_clip > 0.0:
                scaler.unscale_(optimizer_g)
                torch.nn.utils.clip_grad_norm_(
                    colorizer.parameters(),
                    args.grad_clip,
                )
            scaler.step(optimizer_g)
            scaler.update()

            dice = mask_dice_score(predicted_mask, target_mask)
            values = {
                "g": loss_g,
                "d": loss_d,
                "chroma": raw_chroma,
                "identity": raw_identity,
                "rgb": raw_rgb,
                "gan": raw_gan,
                "fm": raw_fm,
                "mask_dice": dice,
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            seen += 1
            global_step += 1
            last_preview = make_preview(
                restored_luma.detach(),
                predicted_mask.detach(),
                post.detach(),
                fake_composite.detach(),
                real_composite.detach(),
                pre.detach(),
            )

            if batch_index % args.log_every == 0:
                print(
                    f"[Epoch {epoch:03d} | {batch_index:04d}/{len(loader):04d} "
                    f"| step {global_step}] "
                    f"G={loss_g.item():.4f} D={loss_d.item():.4f} "
                    f"chroma={raw_chroma.item():.4f} "
                    f"maskDice={dice.item():.4f} "
                    f"ampScale={scaler.get_scale():.0f}"
                )
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break

        if seen == 0:
            raise RuntimeError("The color DataLoader produced no batches.")
        averages = {name: value / seen for name, value in totals.items()}
        generator_updated = bool(optimizer_g.state)
        discriminator_updated = (
            optimizer_d is not None and bool(optimizer_d.state)
        )
        if generator_updated:
            scheduler_g.step()
        if scheduler_d is not None and discriminator_updated:
            scheduler_d.step()
        append_jsonl(
            metrics_path,
            {
                "epoch": epoch,
                "global_step": global_step,
                "generator_updated": generator_updated,
                "discriminator_updated": discriminator_updated,
                "amp_scale": scaler.get_scale(),
                **averages,
            },
        )
        print(
            f"[Epoch {epoch:03d} complete] "
            f"G={averages['g']:.4f} D={averages['d']:.4f} "
            f"chroma={averages['chroma']:.4f} "
            f"identity={averages['identity']:.4f} "
            f"maskDice={averages['mask_dice']:.4f} "
            f"Gstep={generator_updated} Dstep={discriminator_updated} "
            f"ampScale={scaler.get_scale():.0f}"
        )

        if last_preview is not None:
            save_image(
                last_preview,
                sample_dir / f"epoch_{epoch:03d}.png",
                normalize=True,
                value_range=(-1.0, 1.0),
            )

        if averages["chroma"] < best_chroma:
            best_chroma = averages["chroma"]
            save_training_checkpoint(
                checkpoint_dir / "best.pth",
                epoch,
                global_step,
                best_chroma,
                colorizer,
                discriminator,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                scaler,
                args,
                gray_metadata,
            )
        save_periodic = (
            epoch % args.save_every == 0
            or epoch == args.epochs - 1
            or stop_training
        )
        if save_periodic:
            save_training_checkpoint(
                checkpoint_dir / "latest.pth",
                epoch,
                global_step,
                best_chroma,
                colorizer,
                discriminator,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                scaler,
                args,
                gray_metadata,
            )
            save_training_checkpoint(
                checkpoint_dir / f"epoch_{epoch:03d}.pth",
                epoch,
                global_step,
                best_chroma,
                colorizer,
                discriminator,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                scaler,
                args,
                gray_metadata,
            )
        if stop_training:
            break

    print(f"New color training finished. Outputs: {args.output_dir}")


if __name__ == "__main__":
    train(parse_args())
