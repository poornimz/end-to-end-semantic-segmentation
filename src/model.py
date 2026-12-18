"""
PyTorch U-Net architecture, combined Dice + Weighted Cross-Entropy loss,
and shared segmentation metric utilities for Martian terrain analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES: Dict[int, str] = {
    0: "Safe Flat Terrain",
    1: "Crater / Depression Hazard",
    2: "Rough / Rocky / High-Slope Hazard",
}


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder downsampling stage: MaxPool2d(2) followed by DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Decoder upsampling stage with transposed convolution and skip concatenation."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dimensions differ by 1 pixel on arbitrary input sizes
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class MartianUNet(nn.Module):
    """
    4-stage U-Net for panchromatic MRO-CTX Martian terrain semantic segmentation.

    Preserves high-frequency crater rim and rocky ridge boundaries via
    encoder-decoder skip connections while capturing regional orbital context.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_channels: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        c = base_channels
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.dropout_rate = dropout

        self.inc = DoubleConv(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.down4 = DownBlock(c * 8, c * 16)
        self.bottleneck_drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        self.up1 = UpBlock(c * 16, c * 8)
        self.up2 = UpBlock(c * 8, c * 4)
        self.up3 = UpBlock(c * 4, c * 2)
        self.up4 = UpBlock(c * 2, c)
        self.outc = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck_drop(self.down4(x4))

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class DiceCELoss(nn.Module):
    """
    Combined Weighted Cross-Entropy + Multi-Class Soft Dice Loss.

    Mitigates class imbalance between expansive flat plains and smaller
    high-consequence crater/boulder hazards.
    """

    def __init__(
        self,
        num_classes: int = 3,
        class_weights: Optional[Sequence[float]] = None,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

        weight_tensor = (
            torch.tensor(class_weights, dtype=torch.float32)
            if class_weights is not None
            else None
        )
        self.register_buffer("class_weights", weight_tensor)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.class_weights)

        probs = F.softmax(logits, dim=1)
        targets_one_hot = (
            F.one_hot(targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce + self.dice_weight * dice_loss


def update_confusion_matrix(
    cm: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 3,
) -> np.ndarray:
    """Accumulate confusion matrix counts cleanly using flattened bincount."""
    preds_flat = preds.reshape(-1).astype(np.int64)
    targets_flat = targets.reshape(-1).astype(np.int64)
    valid = (targets_flat >= 0) & (targets_flat < num_classes)
    combined = targets_flat[valid] * num_classes + preds_flat[valid]
    counts = np.bincount(combined, minlength=num_classes * num_classes)
    cm += counts.reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion_matrix(cm: np.ndarray) -> Dict[str, object]:
    """Compute per-class and macro IoU, Dice (F1), Precision, Recall, and Pixel Accuracy."""
    cm_f = cm.astype(np.float64)
    tp = np.diag(cm_f)
    fp = cm_f.sum(axis=0) - tp
    fn = cm_f.sum(axis=1) - tp

    iou = tp / np.maximum(tp + fp + fn, 1e-8)
    dice = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-8)
    precision = tp / np.maximum(tp + fp, 1e-8)
    recall = tp / np.maximum(tp + fn, 1e-8)
    pixel_acc = tp.sum() / np.maximum(cm_f.sum(), 1e-8)

    per_class = {}
    for cls_id in range(cm.shape[0]):
        per_class[CLASS_NAMES.get(cls_id, f"Class {cls_id}")] = {
            "class_id": cls_id,
            "iou": round(float(iou[cls_id]), 4),
            "dice": round(float(dice[cls_id]), 4),
            "precision": round(float(precision[cls_id]), 4),
            "recall": round(float(recall[cls_id]), 4),
        }

    return {
        "mean_iou": round(float(iou.mean()), 4),
        "mean_dice": round(float(dice.mean()), 4),
        "pixel_accuracy": round(float(pixel_acc), 4),
        "per_class": per_class,
    }


def load_trained_model(
    checkpoint_path: Path | str,
    device: Optional[torch.device] = None,
) -> Tuple[MartianUNet, Dict[str, object], torch.device]:
    """Load a saved MartianUNet checkpoint and its metadata dictionary."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = MartianUNet(
        in_channels=int(cfg.get("in_channels", 1)),
        num_classes=int(cfg.get("num_classes", 3)),
        base_channels=int(cfg.get("base_channels", 32)),
        dropout=float(cfg.get("dropout", 0.15)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, device
