"""
Training pipeline for Martian terrain U-Net semantic segmentation.

Logs training/validation Dice+CE loss, Mean IoU, and Dice score per epoch,
saves the best checkpoint (`models/best_unet_mars.pth`), and plots training curves.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import (
    CLASS_NAMES,
    DiceCELoss,
    MartianUNet,
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from src.preprocessing import (
    NORM_MEAN,
    NORM_STD,
    MartianTerrainDataset,
    load_split_records,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: MartianUNet,
    loader: DataLoader,
    criterion: DiceCELoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    num_classes: int = 3,
    desc: str = "Train",
) -> Tuple[float, Dict[str, object]]:
    """Run one full training or validation epoch with exact confusion matrix metrics."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_samples = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, masks in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, masks)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            targets = masks.cpu().numpy()
            update_confusion_matrix(cm, preds, targets, num_classes=num_classes)

    avg_loss = total_loss / max(total_samples, 1)
    metrics = metrics_from_confusion_matrix(cm)
    return avg_loss, metrics


def plot_training_history(history: List[Dict[str, float]], out_path: Path) -> None:
    """Export training and validation Loss, Mean IoU, and Dice curves."""
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f1419")

    for ax in axes:
        ax.set_facecolor("#161d24")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.2, color="#475569")

    # Panel 1: Loss
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", color="#f97316", lw=2.2)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", color="#38bdf8", lw=2.2)
    axes[0].set_title("Dice + Weighted CE Loss", color="#f1f5f9", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Loss", color="#cbd5e1")
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9")

    # Panel 2: Metrics
    axes[1].plot(epochs, [h["train_miou"] for h in history], label="Train mIoU", color="#fb923c", lw=1.8, ls="--")
    axes[1].plot(epochs, [h["val_miou"] for h in history], label="Val mIoU", color="#22c55e", lw=2.4)
    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice", color="#a855f7", lw=2.2)
    axes[1].set_title("Segmentation Quality (mIoU & Dice)", color="#f1f5f9", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].set_ylabel("Score", color="#cbd5e1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_model(
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    base_channels: int = 32,
    dropout: float = 0.15,
    patience: int = 8,
    num_workers: int = 0,
    seed: int = 42,
) -> Dict[str, object]:
    """Train MartianUNet end-to-end and save the best checkpoint + training logs."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MartianUNet on device: {device}")

    manifest = load_split_records(processed_dir)
    patch_size = int(manifest["patch_size"])
    class_weights = manifest.get("recommended_class_weights", [1.0, 1.5, 1.3])

    train_ds = MartianTerrainDataset(manifest["splits"]["train"], split="train", patch_size=patch_size)
    val_ds = MartianTerrainDataset(manifest["splits"]["val"], split="val", patch_size=patch_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = MartianUNet(
        in_channels=1,
        num_classes=3,
        base_channels=base_channels,
        dropout=dropout,
    ).to(device)

    criterion = DiceCELoss(
        num_classes=3,
        class_weights=class_weights,
        ce_weight=0.5,
        dice_weight=0.5,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-5
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = models_dir / "best_unet_mars.pth"

    history: List[Dict[str, float]] = []
    best_val_miou = -1.0
    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, desc=f"Epoch {epoch}/{epochs} [Train]"
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, device, optimizer=None, desc=f"Epoch {epoch}/{epochs} [Val]"
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_miou": float(train_metrics["mean_iou"]),
            "val_miou": float(val_metrics["mean_iou"]),
            "train_dice": float(train_metrics["mean_dice"]),
            "val_dice": float(val_metrics["mean_dice"]),
            "val_pixel_acc": float(val_metrics["pixel_accuracy"]),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {row['train_loss']:.4f}, mIoU: {row['train_miou']:.4f} | "
            f"Val Loss: {row['val_loss']:.4f}, mIoU: {row['val_miou']:.4f}, Dice: {row['val_dice']:.4f}"
        )

        if row["val_miou"] > best_val_miou:
            best_val_miou = row["val_miou"]
            epochs_no_improve = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "in_channels": 1,
                    "num_classes": 3,
                    "base_channels": base_channels,
                    "dropout": dropout,
                    "patch_size": patch_size,
                },
                "epoch": epoch,
                "val_miou": best_val_miou,
                "val_dice": row["val_dice"],
                "val_loss": row["val_loss"],
                "class_names": CLASS_NAMES,
                "norm_mean": NORM_MEAN,
                "norm_std": NORM_STD,
                "pixel_scale_m": 6.0,
            }
            torch.save(checkpoint, best_ckpt_path)
            print(f"  -> Saved new best checkpoint ({best_ckpt_path}) | Val mIoU: {best_val_miou:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs (patience={patience}).")
                break

    elapsed = round(time.time() - start_time, 2)
    history_path = models_dir / "training_history.json"
    history_path.write_text(
        json.dumps(
            {
                "best_val_miou": best_val_miou,
                "elapsed_seconds": elapsed,
                "device": str(device),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_training_history(history, models_dir / "training_history.png")
    print(f"Training completed in {elapsed}s. Best Val mIoU: {best_val_miou:.4f}")
    return {"best_val_miou": best_val_miou, "checkpoint_path": str(best_ckpt_path), "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Martian terrain U-Net.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        dropout=args.dropout,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
    )
