"""
Evaluation, confusion matrix reporting, morphological safe-landing-zone scoring,
and 4-panel visual inspection grids for Martian terrain segmentation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src.model import (
    CLASS_NAMES,
    load_trained_model,
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from src.preprocessing import (
    MartianTerrainDataset,
    load_split_records,
    normalize_ctx_image,
)

# Color palette (RGB uint8) for segmentation classes:
# 0 = Safe Flat Terrain (Emerald), 1 = Crater Hazard (Crimson/Orange), 2 = Rough/Rocky (Amber)
CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (34, 197, 94),
    1: (239, 68, 68),
    2: (245, 158, 11),
}


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert an integer class mask (H, W) into an RGB uint8 visualization."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS_RGB.items():
        rgb[mask == cls_id] = color
    return rgb


def overlay_mask_on_gray(
    gray_img: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a color-coded class mask over a grayscale MRO-CTX image."""
    if gray_img.ndim == 2:
        base_rgb = np.stack([gray_img, gray_img, gray_img], axis=-1)
    else:
        base_rgb = gray_img.copy()
    mask_rgb = mask_to_rgb(mask)
    blended = (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * mask_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_safe_landing_zones(
    pred_mask: np.ndarray,
    prob_map: np.ndarray,
    footprint_radius_px: int = 12,
    confidence_threshold: float = 0.60,
    top_k: int = 3,
    pixel_scale_m: float = 6.0,
) -> Dict[str, object]:
    """
    Certify autonomous landing zones via morphological disk erosion & distance transform.

    Args:
        pred_mask: (H, W) predicted class IDs {0, 1, 2}.
        prob_map: (3, H, W) softmax probabilities.
        footprint_radius_px: Minimum hazard-free lander safety radius in pixels.
        confidence_threshold: Minimum Class-0 softmax confidence for candidate safe pixels.
        top_k: Number of spatially separated landing sites to rank.
        pixel_scale_m: MRO-CTX ground sample distance (~6.0 m/pixel).

    Returns:
        Dictionary with eroded safe mask, distance transform, safety score map,
        top-K ranked touchdown sites, and telemetry percentages.
    """
    safe_prob = prob_map[0]
    candidate_safe = ((pred_mask == 0) & (safe_prob >= confidence_threshold)).astype(np.uint8)

    # Morphological erosion guarantees a hazard-free circular lander footprint
    r = max(int(footprint_radius_px), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    eroded_safe = cv2.erode(candidate_safe, kernel)

    # Euclidean distance from each safe pixel to nearest hazard pixel
    dist_map = cv2.distanceTransform(candidate_safe, cv2.DIST_L2, 5)
    dist_norm = np.clip(dist_map / max(3.0 * r, 1.0), 0.0, 1.0)
    score_map = (0.60 * dist_norm + 0.40 * safe_prob) * 100.0
    score_map = score_map * (eroded_safe > 0).astype(np.float32)

    # Greedy non-maximum suppression to extract top-K separated touchdown targets
    work_score = score_map.copy()
    min_sep = max(2 * r, 16)
    h, w = pred_mask.shape
    yy, xx = np.ogrid[:h, :w]
    top_sites: List[Dict[str, float]] = []

    for rank in range(1, top_k + 1):
        max_idx = int(np.argmax(work_score))
        best_y, best_x = divmod(max_idx, w)
        best_score = float(work_score[best_y, best_x])
        if best_score <= 0.0:
            break

        clearance_px = float(dist_map[best_y, best_x])
        top_sites.append(
            {
                "rank": rank,
                "x": int(best_x),
                "y": int(best_y),
                "safety_score": round(best_score, 2),
                "clearance_px": round(clearance_px, 1),
                "clearance_m": round(clearance_px * pixel_scale_m, 1),
                "safe_confidence": round(float(safe_prob[best_y, best_x]) * 100.0, 1),
            }
        )
        suppression_disk = ((xx - best_x) ** 2 + (yy - best_y) ** 2) <= (min_sep ** 2)
        work_score[suppression_disk] = 0.0

    total_px = float(pred_mask.size)
    telemetry = {
        "safe_terrain_pct": round(float((pred_mask == 0).sum() / total_px * 100.0), 2),
        "crater_hazard_pct": round(float((pred_mask == 1).sum() / total_px * 100.0), 2),
        "rough_hazard_pct": round(float((pred_mask == 2).sum() / total_px * 100.0), 2),
        "certified_landing_pct": round(float((eroded_safe > 0).sum() / total_px * 100.0), 2),
    }

    return {
        "candidate_safe_mask": candidate_safe,
        "eroded_safe_mask": eroded_safe,
        "dist_map": dist_map,
        "score_map": score_map,
        "top_sites": top_sites,
        "telemetry": telemetry,
    }


def render_safe_landing_overlay(
    gray_img: np.ndarray,
    pred_mask: np.ndarray,
    safety_result: Dict[str, object],
    footprint_radius_px: int = 12,
) -> np.ndarray:
    """
    Create an annotated RGB overlay highlighting certified landing zones,
    hazards (dimmed red/amber), and Top-K touchdown target reticles.
    """
    base = np.stack([gray_img, gray_img, gray_img], axis=-1).astype(np.float32)

    # Tint hazards subtly and certified safe landing zones bright cyan-emerald
    hazard_crater = pred_mask == 1
    hazard_rough = pred_mask == 2
    certified = safety_result["eroded_safe_mask"] > 0

    overlay = base.copy()
    overlay[hazard_crater] = 0.65 * base[hazard_crater] + 0.35 * np.array([239, 68, 68])
    overlay[hazard_rough] = 0.70 * base[hazard_rough] + 0.30 * np.array([245, 158, 11])
    overlay[certified] = 0.55 * base[certified] + 0.45 * np.array([16, 185, 129])

    out = np.clip(overlay, 0, 255).astype(np.uint8)

    # Draw crisp landing footprint circles & crosshairs for Top-K sites
    for site in safety_result["top_sites"]:
        cx, cy = int(site["x"]), int(site["y"])
        rank = int(site["rank"])
        color = (56, 189, 248) if rank == 1 else (250, 204, 21)
        cv2.circle(out, (cx, cy), max(footprint_radius_px, 4), color, 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(
            out,
            (cx, cy),
            color,
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"L{rank}",
            (min(cx + 6, out.shape[1] - 28), max(cy - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def predict_patch_or_tile(
    model: torch.nn.Module,
    gray_uint8: np.ndarray,
    device: torch.device,
    patch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run U-Net inference on an arbitrary-sized grayscale MRO-CTX image.
    Uses sliding-window inference with overlap averaging if larger than patch_size,
    or resizes cleanly if smaller.
    """
    h, w = gray_uint8.shape
    if h == patch_size and w == patch_size:
        norm = normalize_ctx_image(gray_uint8)
        tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
        return np.argmax(probs, axis=0).astype(np.uint8), probs

    if h < patch_size or w < patch_size:
        resized = cv2.resize(gray_uint8, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
        norm = normalize_ctx_image(resized)
        tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs_p = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
        probs = np.stack(
            [cv2.resize(probs_p[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(probs_p.shape[0])],
            axis=0,
        )
        probs /= np.maximum(probs.sum(axis=0, keepdims=True), 1e-6)
        return np.argmax(probs, axis=0).astype(np.uint8), probs

    # Sliding-window inference for large orbital tiles
    stride = patch_size // 2
    prob_acc = np.zeros((3, h, w), dtype=np.float32)
    weight_acc = np.zeros((1, h, w), dtype=np.float32)

    ys = list(range(0, max(h - patch_size, 0) + 1, stride))
    if ys[-1] != h - patch_size:
        ys.append(h - patch_size)
    xs = list(range(0, max(w - patch_size, 0) + 1, stride))
    if xs[-1] != w - patch_size:
        xs.append(w - patch_size)

    with torch.no_grad():
        for y in ys:
            for x in xs:
                crop = gray_uint8[y : y + patch_size, x : x + patch_size]
                norm = normalize_ctx_image(crop)
                tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
                probs = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
                prob_acc[:, y : y + patch_size, x : x + patch_size] += probs
                weight_acc[:, y : y + patch_size, x : x + patch_size] += 1.0

    prob_acc /= np.maximum(weight_acc, 1e-6)
    pred_mask = np.argmax(prob_acc, axis=0).astype(np.uint8)
    return pred_mask, prob_acc


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Save row-normalized confusion matrix heatmap."""
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    labels = ["Safe Flat", "Crater", "Rough/Rocky"]

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f1419")
    ax.set_facecolor("#161d24")
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="mako",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix (Row-Normalized)", color="#f1f5f9", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Class", color="#cbd5e1")
    ax.set_ylabel("Ground Truth Class", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def save_comparison_grid(
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Save 4-column visual comparison grid across test patches."""
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#0f1419")

    col_titles = [
        "Original MRO-CTX Tile",
        "Ground Truth Mask",
        "Predicted Segmentation",
        "Safe Landing Zone Overlay",
    ]

    for r_idx, (raw_img, gt_mask, pred_mask, safe_overlay) in enumerate(samples):
        panels = [raw_img, mask_to_rgb(gt_mask), mask_to_rgb(pred_mask), safe_overlay]
        for c_idx, panel in enumerate(panels):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(panel, cmap="gray")
            else:
                ax.imshow(panel)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_model(
    checkpoint_path: Path = Path("models/best_unet_mars.pth"),
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
    footprint_radius_px: int = 12,
    conf_threshold: float = 0.60,
    num_visual_samples: int = 4,
) -> Dict[str, object]:
    """Run quantitative test-set evaluation and export visual comparison grids."""
    model, ckpt, device = load_trained_model(checkpoint_path)
    manifest = load_split_records(processed_dir)
    patch_size = int(manifest["patch_size"])
    pixel_scale_m = float(ckpt.get("pixel_scale_m", 6.0))

    test_records = manifest["splits"]["test"]
    test_ds = MartianTerrainDataset(test_records, split="test", patch_size=patch_size)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    cm = np.zeros((3, 3), dtype=np.int64)
    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            update_confusion_matrix(cm, preds, masks.numpy(), num_classes=3)

    metrics = metrics_from_confusion_matrix(cm)
    print("\n=== Test Set Quantitative Evaluation ===")
    print(f"Mean IoU:       {metrics['mean_iou']:.4f}")
    print(f"Mean Dice:      {metrics['mean_dice']:.4f}")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    for cls_name, cls_stats in metrics["per_class"].items():
        print(
            f"  {cls_name:<35} | IoU: {cls_stats['iou']:.4f} | "
            f"Dice: {cls_stats['dice']:.4f} | P: {cls_stats['precision']:.4f} | R: {cls_stats['recall']:.4f}"
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_plot(cm, models_dir / "confusion_matrix.png")

    # Visual comparison grids on evenly spaced test patches
    step = max(len(test_records) // max(num_visual_samples, 1), 1)
    chosen = test_records[::step][:num_visual_samples]
    visual_samples = []
    landing_summaries = []

    for rec in chosen:
        raw_img = np.array(Image.open(rec["image_path"]).convert("L"), dtype=np.uint8)
        gt_mask = np.array(Image.open(rec["mask_path"]).convert("L"), dtype=np.uint8)
        pred_mask, probs = predict_patch_or_tile(model, raw_img, device, patch_size=patch_size)
        safety = compute_safe_landing_zones(
            pred_mask=pred_mask,
            prob_map=probs,
            footprint_radius_px=footprint_radius_px,
            confidence_threshold=conf_threshold,
            top_k=3,
            pixel_scale_m=pixel_scale_m,
        )
        overlay = render_safe_landing_overlay(
            raw_img, pred_mask, safety, footprint_radius_px=footprint_radius_px
        )
        visual_samples.append((raw_img, gt_mask, pred_mask, overlay))
        landing_summaries.append(
            {
                "patch_id": rec["patch_id"],
                "telemetry": safety["telemetry"],
                "top_sites": safety["top_sites"],
            }
        )

    save_comparison_grid(visual_samples, models_dir / "eval_comparison.png")

    report = {
        "checkpoint": str(checkpoint_path.as_posix()),
        "test_patches": len(test_records),
        "footprint_radius_px": footprint_radius_px,
        "confidence_threshold": conf_threshold,
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "sample_landing_analyses": landing_summaries,
    }
    (models_dir / "eval_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation artifacts to {models_dir}/ (eval_metrics.json, confusion_matrix.png, eval_comparison.png)")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Martian U-Net and score safe landing sites.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_unet_mars.pth"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--footprint-radius", type=int, default=12)
    parser.add_argument("--conf-threshold", type=float, default=0.60)
    parser.add_argument("--num-samples", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        checkpoint_path=args.checkpoint,
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        footprint_radius_px=args.footprint_radius,
        conf_threshold=args.conf_threshold,
        num_visual_samples=args.num_samples,
    )
