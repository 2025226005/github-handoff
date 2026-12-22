"""Train CMDD restoration with a ChangeMamba building/feature guide.

The generator imported from ``CMDD/model.py`` is intentionally kept as-is.  In
spite of its historical ``UNetGenerator`` name, it is a CycleGAN-style ResNet
generator (two downsampling stages, residual blocks, and two upsampling stages).

Pipeline
--------
1. Encode the original post-disaster gray image with ChangeMamba.
2. Fuse its four feature scales with a light FPN.
3. Predict a building mask from the post image only.
4. Feed the predicted/teacher-forced mask and Mamba guide features to the CMDD
   ResNet generator.
5. Reconstruct only the building region and preserve pixels outside the mask.

The script supports either an encoder-only VMamba checkpoint or a full
ChangeMamba-BDA checkpoint.  A checkpoint is required by default so that a
failed load cannot silently turn the experiment into random-feature training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import VGG19_Weights, vgg19
from torchvision.utils import save_image

if __package__:  # Support `python -m CMDD.train`.
    from .src.dataset import DisasterDataset
    from .src.model import UNetGenerator as CMDDResNetGenerator
else:  # Support `python train.py`.
    from src.dataset import DisasterDataset
    from src.model import UNetGenerator as CMDDResNetGenerator


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHANGEMAMBA_ROOT = SCRIPT_DIR.parents[1] / "CDmamba" / "ChangeMamba"
_DATA_ROOT_CANDIDATES = (
    Path("/mnt/c/000/dataset/DATA/train3"),
    Path("C:/000/dataset/DATA/train3"),
    SCRIPT_DIR / "DATA" / "train3",
)
DEFAULT_DATA_ROOT = next(
    (candidate for candidate in _DATA_ROOT_CANDIDATES if candidate.is_dir()),
    _DATA_ROOT_CANDIDATES[-1],
)
DEFAULT_MAMBA_CONFIG = (
    DEFAULT_CHANGEMAMBA_ROOT
    / "changedetection"
    / "configs"
    / "vssm1"
    / "vssm_tiny_224_0229flex.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the CMDD ResNet generator with ChangeMamba building features."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--changemamba-root",
        type=Path,
        default=DEFAULT_CHANGEMAMBA_ROOT,
        help="ChangeMamba repository root (the directory containing changedetection/).",
    )
    parser.add_argument(
        "--mamba-cfg",
        type=Path,
        default=DEFAULT_MAMBA_CONFIG,
        help="VMamba YAML config. It must match the supplied pretrained checkpoint.",
    )
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument(
        "--encoder-pretrained",
        type=Path,
        default=None,
        help="Encoder-only VMamba/ImageNet checkpoint.",
    )
    weight_group.add_argument(
        "--bda-checkpoint",
        type=Path,
        default=None,
        help="Full ChangeMamba-BDA checkpoint; encoder.* weights are extracted.",
    )
    parser.add_argument(
        "--allow-random-backbone",
        action="store_true",
        help="Explicitly allow training without pretrained ChangeMamba weights.",
    )
    parser.add_argument(
        "--min-backbone-load-ratio",
        type=float,
        default=0.80,
        help="Fail when fewer than this fraction of backbone state entries are loaded.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "runs_changemamba_guided",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=20)
    parser.add_argument(
        "--mask-teacher-epochs",
        type=int,
        default=50,
        help="Linearly replace the GT mask condition with the predicted mask over N epochs.",
    )
    parser.add_argument("--guide-channels", type=int, default=8)
    parser.add_argument("--fpn-width", type=int, default=96)
    parser.add_argument("--residual-blocks", type=int, default=9)
    parser.add_argument(
        "--mamba-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use activation checkpointing inside trainable Mamba blocks.",
    )

    parser.add_argument("--lambda-l1", type=float, default=50.0)
    parser.add_argument("--lambda-mask-l1", type=float, default=100.0)
    parser.add_argument("--lambda-seg-bce", type=float, default=5.0)
    parser.add_argument("--lambda-seg-dice", type=float, default=5.0)
    parser.add_argument("--lambda-edge", type=float, default=5.0)
    parser.add_argument("--lambda-gan", type=float, default=1.0)
    parser.add_argument("--lambda-fm", type=float, default=10.0)
    parser.add_argument(
        "--lambda-perceptual",
        type=float,
        default=0.0,
        help="VGG loss is off by default to fit 512px training on an 8GB GPU.",
    )
    parser.add_argument(
        "--lambda-mamba-feature",
        type=float,
        default=0.0,
        help="Optional frozen-encoder feature loss; costs two extra Mamba forwards.",
    )
    parser.add_argument("--building-pos-weight", type=float, default=4.0)
    parser.add_argument(
        "--vgg-pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.changemamba_root.is_dir():
        raise FileNotFoundError(f"ChangeMamba root not found: {args.changemamba_root}")
    if not (args.changemamba_root / "changedetection").is_dir():
        raise FileNotFoundError(
            f"No changedetection package under: {args.changemamba_root}"
        )
    if not args.mamba_cfg.is_file():
        raise FileNotFoundError(f"Mamba config not found: {args.mamba_cfg}")
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.data_root}")
    for checkpoint in (args.encoder_pretrained, args.bda_checkpoint, args.resume):
        if checkpoint is not None and not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if (
        args.encoder_pretrained is None
        and args.bda_checkpoint is None
        and not args.allow_random_backbone
        and args.resume is None
    ):
        raise ValueError(
            "A ChangeMamba checkpoint is required. Pass --encoder-pretrained or "
            "--bda-checkpoint. Use --allow-random-backbone only for an intentional "
            "from-scratch ablation."
        )
    if not 0.0 <= args.min_backbone_load_ratio <= 1.0:
        raise ValueError("--min-backbone-load-ratio must be between 0 and 1.")
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if args.log_every < 1 or args.save_every < 1:
        raise ValueError("--log-every and --save-every must be positive.")
    if args.building_pos_weight <= 0.0:
        raise ValueError("--building-pos-weight must be positive.")
    if args.guide_channels < 1 or args.fpn_width < 8:
        raise ValueError("--guide-channels must be >= 1 and --fpn-width must be >= 8.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_changemamba(root: Path) -> dict[str, Any]:
    root = root.resolve()
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    try:
        from changedetection.checkpoints import (
            extract_model_state_dict,
            format_checkpoint_load_report,
            load_encoder_pretrained_weights,
        )
        from changedetection.configs.config import get_config
        from changedetection.models.Mamba_backbone import Backbone_VSSM
        from changedetection.script.script_utils import get_vssm_kwargs
    except Exception as exc:
        raise RuntimeError(
            "Failed to import ChangeMamba. Use its Linux/WSL environment and install "
            "the repository dependencies plus kernels/selective_scan. Original error: "
            f"{exc}"
        ) from exc

    return {
        "Backbone_VSSM": Backbone_VSSM,
        "extract_model_state_dict": extract_model_state_dict,
        "format_checkpoint_load_report": format_checkpoint_load_report,
        "get_config": get_config,
        "get_vssm_kwargs": get_vssm_kwargs,
        "load_encoder_pretrained_weights": load_encoder_pretrained_weights,
    }


def load_mamba_config(api: Mapping[str, Any], args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    config_args = SimpleNamespace(
        cfg=str(args.mamba_cfg),
        opts=None,
        use_checkpoint=args.mamba_checkpointing,
    )
    config = api["get_config"](config_args)
    kwargs = api["get_vssm_kwargs"](config)
    return config, kwargs


def assert_selective_scan_runtime(config: Any) -> None:
    """Fail early with a useful message instead of failing in the first batch."""
    from changedetection.models import vmamba

    forward_type = str(config.MODEL.VSSM.SSM_FORWARDTYPE).lower()
    if forward_type.startswith("v3") or forward_type.startswith("v1"):
        required_module = "selective_scan_cuda_oflex"
    elif forward_type.startswith("v2"):
        required_module = "selective_scan_cuda_core"
    elif forward_type.startswith("v0"):
        required_module = "selective_scan_cuda"
    else:
        return

    if not hasattr(vmamba, required_module):
        raise RuntimeError(
            f"The config uses forward type '{forward_type}', but {required_module} "
            "is not installed. Build ChangeMamba/kernels/selective_scan inside the "
            "Linux/WSL environment before training."
        )


def _load_compatible_state(module: nn.Module, state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    model_state = module.state_dict()
    matched: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    mismatched: list[dict[str, Any]] = []
    for key, value in state.items():
        if key not in model_state:
            unexpected.append(key)
            continue
        if tuple(model_state[key].shape) != tuple(value.shape):
            mismatched.append(
                {
                    "key": key,
                    "checkpoint_shape": tuple(value.shape),
                    "model_shape": tuple(model_state[key].shape),
                }
            )
            continue
        matched[key] = value

    merged = dict(model_state)
    merged.update(matched)
    module.load_state_dict(merged)
    return {
        "loaded_keys": len(matched),
        "missing_keys": sorted(set(model_state) - set(matched)),
        "unexpected_keys": unexpected,
        "mismatched_keys": mismatched,
        "remapped_legacy_keys": [],
    }


def _extract_bda_encoder_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = ("encoder.", "module.encoder.", "model.encoder.")
    extracted: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                extracted[key[len(prefix) :]] = value
                break
    if not extracted:
        raise RuntimeError(
            "The BDA checkpoint contains no encoder.* weights. Check that this is a "
            "full ChangeMamba-BDA checkpoint."
        )
    return extracted


def torch_load_checkpoint(path: Path) -> Any:
    """Load a trusted local training checkpoint across PyTorch 2.x defaults."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions predating the weights_only argument.
        return torch.load(path, map_location="cpu")


def build_backbone(api: Mapping[str, Any], config: Any, kwargs: dict[str, Any], args: argparse.Namespace) -> nn.Module:
    backbone = api["Backbone_VSSM"](
        out_indices=(0, 1, 2, 3),
        pretrained=None,
        **kwargs,
    )

    load_info: dict[str, Any] | None = None
    checkpoint_path: Path | None = None
    if args.encoder_pretrained is not None:
        checkpoint_path = args.encoder_pretrained
        load_info = api["load_encoder_pretrained_weights"](
            backbone, str(checkpoint_path)
        )
    elif args.bda_checkpoint is not None:
        checkpoint_path = args.bda_checkpoint
        checkpoint = torch_load_checkpoint(checkpoint_path)
        full_state = api["extract_model_state_dict"](checkpoint)
        encoder_state = _extract_bda_encoder_state(full_state)
        load_info = _load_compatible_state(backbone, encoder_state)
        load_info["path"] = str(checkpoint_path)

    if load_info is not None:
        total_entries = len(backbone.state_dict())
        load_ratio = load_info["loaded_keys"] / max(1, total_entries)
        print(api["format_checkpoint_load_report"](load_info, title="BACKBONE Load"))
        print(f"Backbone load ratio: {load_ratio:.2%}")
        if load_ratio < args.min_backbone_load_ratio:
            raise RuntimeError(
                f"Only {load_ratio:.2%} of ChangeMamba backbone entries loaded; "
                f"required {args.min_backbone_load_ratio:.2%}. The YAML config and "
                "checkpoint architecture probably do not match."
            )
    elif args.resume is None:
        warnings.warn(
            "Training ChangeMamba from random initialization. This is an ablation, "
            "not pretrained feature transfer.",
            stacklevel=2,
        )

    return backbone


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(32, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            group_norm(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            group_norm(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class MambaBuildingGuide(nn.Module):
    """Turn four ChangeMamba feature scales into a mask and guide tensor."""

    def __init__(
        self,
        encoder: nn.Module,
        encoder_dims: Sequence[int],
        fpn_width: int,
        guide_channels: int,
    ):
        super().__init__()
        if len(encoder_dims) != 4:
            raise ValueError(f"Expected four encoder stages, got {encoder_dims}")
        self.encoder = encoder
        self.laterals = nn.ModuleList(
            nn.Conv2d(int(channels), fpn_width, 1) for channels in encoder_dims
        )
        self.refine = nn.ModuleList(
            ResidualConvBlock(fpn_width) for _ in encoder_dims
        )
        head_width = max(16, fpn_width // 2)
        self.mask_head = nn.Sequential(
            ConvNormAct(fpn_width, head_width),
            nn.Conv2d(head_width, 1, 1),
        )
        self.guide_head = nn.Sequential(
            ConvNormAct(fpn_width, head_width),
            nn.Conv2d(head_width, guide_channels, 1),
            nn.Tanh(),
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
        )

    def normalize_for_mamba(self, gray: torch.Tensor) -> torch.Tensor:
        image_01 = (gray.clamp(-1.0, 1.0) + 1.0) * 0.5
        rgb = image_01.repeat(1, 3, 1, 1)
        return (rgb - self.imagenet_mean) / self.imagenet_std

    def extract_features(self, gray: torch.Tensor) -> list[torch.Tensor]:
        features = self.encoder(self.normalize_for_mamba(gray))
        if len(features) != 4:
            raise RuntimeError(f"ChangeMamba returned {len(features)} feature maps, expected 4.")
        return list(features)

    def forward(
        self, gray: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        features = self.extract_features(gray)
        pyramid: torch.Tensor | None = None
        for index in range(3, -1, -1):
            lateral = self.laterals[index](features[index])
            if pyramid is not None:
                pyramid = F.interpolate(
                    pyramid,
                    size=lateral.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                lateral = lateral + pyramid
            pyramid = self.refine[index](lateral)

        assert pyramid is not None
        mask_logits = self.mask_head(pyramid)
        guide = self.guide_head(pyramid)
        mask_logits = F.interpolate(
            mask_logits, size=gray.shape[-2:], mode="bilinear", align_corners=False
        )
        guide = F.interpolate(
            guide, size=gray.shape[-2:], mode="bilinear", align_corners=False
        )
        return mask_logits, guide, features


class ChangeMambaGuidedCMDD(nn.Module):
    """ChangeMamba guide plus the existing non-U-Net CMDD ResNet generator."""

    def __init__(
        self,
        encoder: nn.Module,
        fpn_width: int,
        guide_channels: int,
        residual_blocks: int,
    ):
        super().__init__()
        self.guide = MambaBuildingGuide(
            encoder=encoder,
            encoder_dims=encoder.dims,
            fpn_width=fpn_width,
            guide_channels=guide_channels,
        )
        self.restorer = CMDDResNetGenerator(
            input_nc=2 + guide_channels,
            output_nc=1,
            n_residual_blocks=residual_blocks,
        )

    @property
    def encoder(self) -> nn.Module:
        return self.guide.encoder

    def forward(
        self,
        post: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        teacher_ratio: float = 0.0,
    ) -> dict[str, Any]:
        mask_logits, guide_features, encoder_features = self.guide(post)
        predicted_mask = torch.sigmoid(mask_logits)
        if target_mask is None:
            reconstruction_mask = predicted_mask
        else:
            teacher_ratio = float(min(1.0, max(0.0, teacher_ratio)))
            reconstruction_mask = (
                teacher_ratio * target_mask
                + (1.0 - teacher_ratio) * predicted_mask.detach()
            )

        masked_post = post * (1.0 - reconstruction_mask)
        condition = torch.cat(
            [masked_post, reconstruction_mask, guide_features], dim=1
        )
        raw_restoration = self.restorer(condition)
        restored = (
            post * (1.0 - reconstruction_mask)
            + raw_restoration * reconstruction_mask
        )
        return {
            "restored": restored,
            "raw_restoration": raw_restoration,
            "mask_logits": mask_logits,
            "predicted_mask": predicted_mask,
            "reconstruction_mask": reconstruction_mask,
            "condition": torch.cat([masked_post, reconstruction_mask], dim=1),
            "encoder_features": encoder_features,
        }


class DeepDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, 64, 4, 2, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(64, 128, 4, 2, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(128, 256, 4, 2, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(256, 512, 4, 2, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
            ]
        )
        self.final = nn.Conv2d(512, 1, 4, 1, 1)

    def forward(
        self, condition: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = torch.cat([condition, target], dim=1)
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return self.final(x), features


class VGGPerceptualLoss(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg19(weights=weights).features
        boundaries = (2, 7, 16, 25, 34)
        blocks = []
        start = 0
        for end in boundaries:
            blocks.append(nn.Sequential(*list(features.children())[start:end]))
            start = end
        self.blocks = nn.ModuleList(blocks)
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        )

    def _normalize(self, gray: torch.Tensor) -> torch.Tensor:
        rgb = ((gray + 1.0) * 0.5).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
        return (rgb - self.mean) / self.std

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        fake_feature = self._normalize(fake)
        real_feature = self._normalize(real)
        loss = fake.new_zeros(())
        for block in self.blocks:
            fake_feature = block(fake_feature)
            with torch.no_grad():
                real_feature = block(real_feature)
            loss = loss + F.l1_loss(fake_feature, real_feature)
        return loss / len(self.blocks)


def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def masked_l1(fake: torch.Tensor, real: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    difference = torch.abs(fake - real) * mask
    channels = fake.shape[1]
    denominator = mask.sum().clamp_min(1.0) * channels
    return difference.sum() / denominator


def weighted_l1(
    fake: torch.Tensor, real: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """L1 normalized over supervised pixels instead of the whole image."""
    difference = torch.abs(fake - real) * weight
    channels = fake.shape[1]
    denominator = weight.sum().clamp_min(1.0) * channels
    return difference.sum() / denominator


def edge_loss(fake: torch.Tensor, real: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    fake_dx = fake[:, :, :, 1:] - fake[:, :, :, :-1]
    real_dx = real[:, :, :, 1:] - real[:, :, :, :-1]
    fake_dy = fake[:, :, 1:, :] - fake[:, :, :-1, :]
    real_dy = real[:, :, 1:, :] - real[:, :, :-1, :]
    mask_x = torch.maximum(mask[:, :, :, 1:], mask[:, :, :, :-1])
    mask_y = torch.maximum(mask[:, :, 1:, :], mask[:, :, :-1, :])
    return masked_l1(fake_dx, real_dx, mask_x) + masked_l1(
        fake_dy, real_dy, mask_y
    )


def hinge_discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def feature_matching_loss(
    real_features: Iterable[torch.Tensor], fake_features: Iterable[torch.Tensor]
) -> torch.Tensor:
    pairs = list(zip(real_features, fake_features))
    if not pairs:
        raise ValueError("No discriminator features were supplied.")
    return sum(F.l1_loss(fake, real.detach()) for real, fake in pairs) / len(pairs)


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = enabled


def set_mamba_checkpointing(module: nn.Module, enabled: bool) -> None:
    """Avoid checkpointing frozen blocks, which have no gradient graph to save."""
    for child in module.modules():
        if hasattr(child, "use_checkpoint"):
            child.use_checkpoint = enabled


@contextmanager
def frozen_encoder_metric(model: ChangeMambaGuidedCMDD):
    """Freeze encoder weights but preserve gradients with respect to fake pixels."""
    encoder = model.encoder
    training = encoder.training
    states = [parameter.requires_grad for parameter in encoder.parameters()]
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    try:
        yield
    finally:
        encoder.train(training)
        for parameter, state in zip(encoder.parameters(), states):
            parameter.requires_grad = state


def mamba_feature_loss(
    model: ChangeMambaGuidedCMDD,
    fake: torch.Tensor,
    real: torch.Tensor,
) -> torch.Tensor:
    with frozen_encoder_metric(model):
        fake_features = model.guide.extract_features(fake)
        with torch.no_grad():
            real_features = model.guide.extract_features(real)
    losses = [
        F.l1_loss(fake_feature, real_feature)
        for fake_feature, real_feature in zip(fake_features, real_features)
    ]
    return sum(losses) / len(losses)


def mask_teacher_ratio(epoch: int, teacher_epochs: int) -> float:
    if teacher_epochs <= 0:
        return 0.0
    return max(0.0, 1.0 - epoch / float(teacher_epochs))


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    best_reconstruction: float,
    model: ChangeMambaGuidedCMDD,
    discriminator: DeepDiscriminator | None,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    scheduler_g: torch.optim.lr_scheduler.LRScheduler,
    scheduler_d: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    args: argparse.Namespace,
) -> None:
    atomic_torch_save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "best_reconstruction": best_reconstruction,
            "model": model.state_dict(),
            "discriminator": None if discriminator is None else discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": None if optimizer_d is None else optimizer_d.state_dict(),
            "scheduler_g": scheduler_g.state_dict(),
            "scheduler_d": None if scheduler_d is None else scheduler_d.state_dict(),
            "scaler": scaler.state_dict(),
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        },
        path,
    )


def load_training_checkpoint(
    path: Path,
    model: ChangeMambaGuidedCMDD,
    discriminator: DeepDiscriminator | None,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    scheduler_g: torch.optim.lr_scheduler.LRScheduler,
    scheduler_d: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
) -> tuple[int, int, float]:
    checkpoint = torch_load_checkpoint(path)
    model.load_state_dict(checkpoint["model"])
    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    scheduler_g.load_state_dict(checkpoint["scheduler_g"])
    if discriminator is not None and checkpoint.get("discriminator") is not None:
        discriminator.load_state_dict(checkpoint["discriminator"])
    if optimizer_d is not None and checkpoint.get("optimizer_d") is not None:
        optimizer_d.load_state_dict(checkpoint["optimizer_d"])
    if scheduler_d is not None and checkpoint.get("scheduler_d") is not None:
        scheduler_d.load_state_dict(checkpoint["scheduler_d"])
    if checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    return (
        int(checkpoint.get("epoch", -1)) + 1,
        int(checkpoint.get("global_step", 0)),
        float(checkpoint.get("best_reconstruction", math.inf)),
    )


def make_optimizer(
    model: ChangeMambaGuidedCMDD, args: argparse.Namespace
) -> torch.optim.Optimizer:
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    task_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in encoder_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.encoder_lr},
            {"params": task_parameters, "lr": args.lr},
        ],
        betas=(0.5, 0.999),
        weight_decay=args.weight_decay,
    )


def set_encoder_training_state(
    model: ChangeMambaGuidedCMDD, trainable: bool
) -> None:
    set_requires_grad(model.encoder, trainable)
    if trainable:
        model.encoder.train()
    else:
        model.encoder.eval()


def append_jsonl(path: Path, values: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(values), ensure_ascii=False) + "\n")


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "samples"
    checkpoint_dir = args.output_dir / "checkpoints"
    sample_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError(
            "This ChangeMamba implementation needs its custom CUDA selective-scan "
            "extension. Run the script in the configured Linux/WSL CUDA environment."
        )
    torch.backends.cudnn.benchmark = True
    amp_enabled = bool(args.amp and device.type == "cuda")

    api = import_changemamba(args.changemamba_root)
    config, mamba_kwargs = load_mamba_config(api, args)
    assert_selective_scan_runtime(config)
    backbone = build_backbone(api, config, mamba_kwargs, args)

    model = ChangeMambaGuidedCMDD(
        encoder=backbone,
        fpn_width=args.fpn_width,
        guide_channels=args.guide_channels,
        residual_blocks=args.residual_blocks,
    ).to(device)

    use_adversarial = args.lambda_gan > 0.0 or args.lambda_fm > 0.0
    discriminator = DeepDiscriminator(in_channels=3).to(device) if use_adversarial else None
    optimizer_g = make_optimizer(model, args)
    optimizer_d = (
        torch.optim.Adam(
            discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999)
        )
        if discriminator is not None
        else None
    )
    scheduler_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_g, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    scheduler_d = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_d, T_max=args.epochs, eta_min=args.lr * 0.01
        )
        if optimizer_d is not None
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    perceptual = (
        VGGPerceptualLoss(pretrained=args.vgg_pretrained).to(device).eval()
        if args.lambda_perceptual > 0.0
        else None
    )

    dataset = DisasterDataset(str(args.data_root))
    if len(dataset) == 0:
        raise RuntimeError(f"No post/pre/label triples found under {args.data_root}")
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
    best_reconstruction = math.inf
    if args.resume is not None:
        start_epoch, global_step, best_reconstruction = load_training_checkpoint(
            args.resume,
            model,
            discriminator,
            optimizer_g,
            optimizer_d,
            scheduler_g,
            scheduler_d,
            scaler,
        )
        print(f"Resumed from {args.resume} at epoch {start_epoch}.")

    config_dump = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    with (args.output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dump, handle, ensure_ascii=False, indent=2)

    if args.allow_random_backbone and args.encoder_pretrained is None and args.bda_checkpoint is None:
        effective_freeze_epochs = 0
    else:
        effective_freeze_epochs = args.freeze_encoder_epochs

    print(f"Device: {device} | AMP: {amp_enabled} | samples: {len(dataset)}")
    print(
        "Generator: ChangeMamba FPN guide + CMDD ResNet "
        f"({args.residual_blocks} residual blocks)"
    )
    print("Loss scope: labelled-building composite (background pre/post shift excluded)")
    print(
        f"Encoder frozen for {effective_freeze_epochs} epochs | "
        f"mask teacher decay: {args.mask_teacher_epochs} epochs"
    )

    metrics_path = args.output_dir / "metrics.jsonl"
    stop_training = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        if discriminator is not None:
            discriminator.train()
        encoder_trainable = epoch >= effective_freeze_epochs
        set_encoder_training_state(model, encoder_trainable)
        set_mamba_checkpointing(
            model.encoder, bool(args.mamba_checkpointing and encoder_trainable)
        )
        teacher_ratio = mask_teacher_ratio(epoch, args.mask_teacher_epochs)

        totals = {
            "g": 0.0,
            "d": 0.0,
            "l1": 0.0,
            "mask_l1": 0.0,
            "seg_bce": 0.0,
            "seg_dice": 0.0,
            "edge": 0.0,
            "gan": 0.0,
            "fm": 0.0,
            "perceptual": 0.0,
            "mamba_feature": 0.0,
        }
        seen_batches = 0
        last_visual: tuple[torch.Tensor, ...] | None = None

        for batch_index, batch in enumerate(loader):
            post = batch["post"].to(device, non_blocking=True).float()
            pre = batch["pre"].to(device, non_blocking=True).float()
            mask_h = batch["mask_h"].to(device, non_blocking=True).float()
            mask_g = batch["mask_g"].to(device, non_blocking=True).float()
            target_mask = torch.clamp(mask_h + mask_g, 0.0, 1.0)

            optimizer_g.zero_grad(set_to_none=True)
            autocast_context = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with autocast_context:
                output = model(
                    post,
                    target_mask=target_mask,
                    teacher_ratio=teacher_ratio,
                )
                fake_pre = output["restored"]
                raw_restoration = output["raw_restoration"]

                # Only the labelled building area differs between the real and
                # fake GAN targets.  Full pre/post frames can differ because of
                # season, lighting, or registration; exposing those immutable
                # background differences lets the discriminator win trivially.
                supervised_condition = torch.cat(
                    [post * (1.0 - target_mask), target_mask], dim=1
                )
                real_composite = (
                    post * (1.0 - target_mask) + pre * target_mask
                )
                fake_composite = (
                    post * (1.0 - target_mask)
                    + raw_restoration * target_mask
                )

            loss_d = post.new_zeros(())
            if discriminator is not None and optimizer_d is not None:
                set_requires_grad(discriminator, True)
                optimizer_d.zero_grad(set_to_none=True)
                with (
                    torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                    if amp_enabled
                    else nullcontext()
                ):
                    real_logits, _ = discriminator(
                        supervised_condition.detach(), real_composite
                    )
                    fake_logits, _ = discriminator(
                        supervised_condition.detach(), fake_composite.detach()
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
                pixel_weight = target_mask * (1.0 + 2.0 * mask_h + 4.0 * mask_g)
                raw_l1 = weighted_l1(
                    fake_composite, real_composite, pixel_weight
                )
                raw_mask_l1 = masked_l1(
                    raw_restoration, pre, target_mask
                )
                raw_seg_bce = F.binary_cross_entropy_with_logits(
                    output["mask_logits"],
                    target_mask,
                    pos_weight=post.new_tensor(args.building_pos_weight),
                )
                raw_seg_dice = dice_loss_from_logits(
                    output["mask_logits"], target_mask
                )
                raw_edge = edge_loss(
                    fake_composite, real_composite, target_mask
                )

                raw_gan = post.new_zeros(())
                raw_fm = post.new_zeros(())
                if discriminator is not None:
                    fake_logits_g, fake_d_features = discriminator(
                        supervised_condition, fake_composite
                    )
                    raw_gan = -fake_logits_g.mean()
                    if args.lambda_fm > 0.0:
                        with torch.no_grad():
                            _, real_d_features = discriminator(
                                supervised_condition, real_composite
                            )
                        raw_fm = feature_matching_loss(
                            real_d_features, fake_d_features
                        )

                raw_perceptual = (
                    perceptual(fake_composite, real_composite)
                    if perceptual is not None
                    else post.new_zeros(())
                )

                loss_g = (
                    args.lambda_l1 * raw_l1
                    + args.lambda_mask_l1 * raw_mask_l1
                    + args.lambda_seg_bce * raw_seg_bce
                    + args.lambda_seg_dice * raw_seg_dice
                    + args.lambda_edge * raw_edge
                    + args.lambda_gan * raw_gan
                    + args.lambda_fm * raw_fm
                    + args.lambda_perceptual * raw_perceptual
                )

            raw_mamba_feature = post.new_zeros(())
            if args.lambda_mamba_feature > 0.0:
                # Run in full precision: custom selective scan and half precision
                # feature metrics can be numerically fragile.
                raw_mamba_feature = mamba_feature_loss(
                    model, fake_composite.float(), real_composite.float()
                )
                loss_g = loss_g + args.lambda_mamba_feature * raw_mamba_feature

            if not torch.isfinite(loss_g):
                raise FloatingPointError(
                    f"Non-finite generator loss at epoch {epoch}, batch {batch_index}."
                )
            scaler.scale(loss_g).backward()
            if args.grad_clip > 0.0:
                scaler.unscale_(optimizer_g)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer_g)
            scaler.update()

            global_step += 1
            seen_batches += 1
            values = {
                "g": loss_g,
                "d": loss_d,
                "l1": raw_l1,
                "mask_l1": raw_mask_l1,
                "seg_bce": raw_seg_bce,
                "seg_dice": raw_seg_dice,
                "edge": raw_edge,
                "gan": raw_gan,
                "fm": raw_fm,
                "perceptual": raw_perceptual,
                "mamba_feature": raw_mamba_feature,
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())

            last_visual = (
                post.detach(),
                target_mask.detach(),
                output["predicted_mask"].detach(),
                fake_pre.detach(),
                pre.detach(),
            )
            if batch_index % args.log_every == 0:
                print(
                    f"[Epoch {epoch:03d} | {batch_index:04d}/{len(loader):04d} | "
                    f"step {global_step}] G={loss_g.item():.4f} D={loss_d.item():.4f} "
                    f"maskL1={raw_mask_l1.item():.4f} "
                    f"dice={1.0 - raw_seg_dice.item():.4f} "
                    f"teacher={teacher_ratio:.3f}"
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break

        if seen_batches == 0:
            raise RuntimeError("The data loader yielded no batches.")
        averages = {name: value / seen_batches for name, value in totals.items()}
        scheduler_g.step()
        if scheduler_d is not None:
            scheduler_d.step()

        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "teacher_ratio": teacher_ratio,
            "encoder_trainable": encoder_trainable,
            **averages,
        }
        append_jsonl(metrics_path, epoch_metrics)
        print(
            f"[Epoch {epoch:03d} complete] G={averages['g']:.4f} "
            f"L1={averages['l1']:.4f} maskL1={averages['mask_l1']:.4f} "
            f"buildingDice={1.0 - averages['seg_dice']:.4f}"
        )

        if last_visual is not None:
            vis_post, vis_gt_mask, vis_pred_mask, vis_fake, vis_pre = last_visual
            visual = torch.cat(
                [
                    vis_post[:1],
                    vis_gt_mask[:1] * 2.0 - 1.0,
                    vis_pred_mask[:1] * 2.0 - 1.0,
                    vis_fake[:1],
                    vis_pre[:1],
                ],
                dim=3,
            )
            save_image(
                visual,
                sample_dir / f"epoch_{epoch:03d}.png",
                normalize=True,
                value_range=(-1.0, 1.0),
            )

        if averages["mask_l1"] < best_reconstruction:
            best_reconstruction = averages["mask_l1"]
            save_checkpoint(
                checkpoint_dir / "best.pth",
                epoch,
                global_step,
                best_reconstruction,
                model,
                discriminator,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                scaler,
                args,
            )
        if epoch % args.save_every == 0 or stop_training:
            save_checkpoint(
                checkpoint_dir / f"epoch_{epoch:03d}.pth",
                epoch,
                global_step,
                best_reconstruction,
                model,
                discriminator,
                optimizer_g,
                optimizer_d,
                scheduler_g,
                scheduler_d,
                scaler,
                args,
            )
        if stop_training:
            break

    print(f"Training finished. Outputs: {args.output_dir}")


if __name__ == "__main__":
    train(parse_args())
