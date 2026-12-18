"""
Preprocessing, leakage-free tile splitting, 256x256 patch extraction,
and domain-specific orbital data augmentation for MRO-CTX segmentation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

PATCH_SIZE_DEFAULT = 256
NORM_MEAN = 0.5
NORM_STD = 0.25


def get_orbital_transforms(split: str, patch_size: int = PATCH_SIZE_DEFAULT) -> A.Compose:
    """
    Build physically valid nadir orbital augmentations using Albumentations.

    Spacecraft orbital ground-tracks have arbitrary azimuth (no fixed "up"),
    making 90/180/270 deg rotations and flips physically invariant. Solar
    incidence and atmospheric dust opacity justify brightness/contrast/gamma
    jitter without distorting circular crater geometry.
    """
    if split == "train":
        return A.Compose(
            [
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(
                    rotate=(-180, 180),
                    scale=(0.92, 1.08),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.18,
                    contrast_limit=0.18,
                    p=0.6,
                ),
                A.RandomGamma(gamma_limit=(82, 118), p=0.4),
                A.Resize(patch_size, patch_size),
            ]
        )
    return A.Compose([A.Resize(patch_size, patch_size)])


def normalize_ctx_image(image: np.ndarray) -> np.ndarray:
    """Normalize a uint8 or float32 2D grayscale MRO-CTX image to standardized float32."""
    img_f = image.astype(np.float32)
    if img_f.max() > 1.0:
        img_f = img_f / 255.0
    return (img_f - NORM_MEAN) / NORM_STD


class MartianTerrainDataset(Dataset):
    """PyTorch Dataset yielding normalized (1, H, W) MRO-CTX patches and (H, W) masks."""

    def __init__(
        self,
        patch_records: List[Dict[str, str]],
        split: str = "train",
        patch_size: int = PATCH_SIZE_DEFAULT,
    ) -> None:
        self.records = patch_records
        self.split = split
        self.transforms = get_orbital_transforms(split=split, patch_size=patch_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        image = np.array(Image.open(rec["image_path"]).convert("L"), dtype=np.uint8)
        mask = np.array(Image.open(rec["mask_path"]).convert("L"), dtype=np.uint8)

        augmented = self.transforms(image=image, mask=mask)
        aug_img = normalize_ctx_image(augmented["image"])
        aug_mask = augmented["mask"].astype(np.int64)

        img_tensor = torch.from_numpy(aug_img).unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.from_numpy(aug_mask)  # (H, W)
        return img_tensor, mask_tensor


def _split_tiles(
    tile_ids: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split tile IDs at the tile level first to prevent spatial patch leakage."""
    if len(tile_ids) < 3:
        raise ValueError("Need at least 3 tiles to create train/val/test splits.")

    train_ids, temp_ids = train_test_split(
        tile_ids, train_size=train_ratio, random_state=seed, shuffle=True
    )
    val_share = val_ratio / max(1.0 - train_ratio, 1e-6)
    val_ids, test_ids = train_test_split(
        temp_ids, train_size=val_share, random_state=seed, shuffle=True
    )
    return {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)}


def prepare_processed_dataset(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    patch_size: int = 256,
    stride: int = 256,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Slice raw orbital tiles into 256x256 patches after tile-level splitting
    and write split manifests + class distribution statistics.
    """
    manifest_path = raw_dir / "raw_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python src/dataset_downloader.py` first."
        )

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tile_map = {t["tile_id"]: t for t in raw_manifest["tiles"]}
    splits = _split_tiles(list(tile_map.keys()), seed=seed)

    split_records: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
    class_counts: Dict[str, List[int]] = {
        "train": [0, 0, 0],
        "val": [0, 0, 0],
        "test": [0, 0, 0],
    }

    for split_name, tile_ids in splits.items():
        img_out_dir = processed_dir / split_name / "images"
        msk_out_dir = processed_dir / split_name / "masks"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        msk_out_dir.mkdir(parents=True, exist_ok=True)

        # Clean existing patches in directory to avoid stale leftovers on re-runs
        for old_file in list(img_out_dir.glob("*.png")) + list(msk_out_dir.glob("*.png")):
            old_file.unlink()

        step = stride if split_name == "train" else patch_size

        for tile_id in tile_ids:
            rec = tile_map[tile_id]
            tile_img = np.array(Image.open(rec["image_path"]).convert("L"), dtype=np.uint8)
            tile_msk = np.array(Image.open(rec["mask_path"]).convert("L"), dtype=np.uint8)
            h, w = tile_img.shape

            patch_idx = 0
            for y in range(0, h - patch_size + 1, step):
                for x in range(0, w - patch_size + 1, step):
                    p_img = tile_img[y : y + patch_size, x : x + patch_size]
                    p_msk = tile_msk[y : y + patch_size, x : x + patch_size]

                    patch_name = f"{tile_id}_p{patch_idx:03d}.png"
                    p_img_path = img_out_dir / patch_name
                    p_msk_path = msk_out_dir / patch_name

                    Image.fromarray(p_img, mode="L").save(p_img_path)
                    Image.fromarray(p_msk, mode="L").save(p_msk_path)

                    for cls_id in (0, 1, 2):
                        class_counts[split_name][cls_id] += int((p_msk == cls_id).sum())

                    split_records[split_name].append(
                        {
                            "patch_id": patch_name.replace(".png", ""),
                            "tile_id": tile_id,
                            "image_path": str(p_img_path.as_posix()),
                            "mask_path": str(p_msk_path.as_posix()),
                        }
                    )
                    patch_idx += 1

    # Compute inverse-frequency capped class weights from training pixels for Dice+CE loss
    train_counts = np.array(class_counts["train"], dtype=np.float64)
    train_freq = train_counts / max(train_counts.sum(), 1.0)
    raw_weights = 1.0 / np.clip(train_freq, 0.03, 1.0)
    norm_weights = (raw_weights / raw_weights.mean()).tolist()

    output_manifest = {
        "patch_size": patch_size,
        "stride": stride,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "tile_splits": splits,
        "counts": {k: len(v) for k, v in split_records.items()},
        "class_pixel_counts": class_counts,
        "recommended_class_weights": [round(w, 4) for w in norm_weights],
        "splits": split_records,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = processed_dir / "split_manifest.json"
    manifest_out.write_text(json.dumps(output_manifest, indent=2), encoding="utf-8")

    print(
        f"Processed patches saved to {processed_dir}: "
        f"Train={len(split_records['train'])}, "
        f"Val={len(split_records['val'])}, "
        f"Test={len(split_records['test'])}"
    )
    print(f"Recommended class weights (Safe, Crater, Rough): {output_manifest['recommended_class_weights']}")
    return output_manifest


def load_split_records(processed_dir: Path = Path("data/processed")) -> Dict[str, object]:
    """Load the processed split_manifest.json dictionary."""
    manifest_path = processed_dir / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python src/preprocessing.py` first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tile and split MRO-CTX imagery into 256x256 patches.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_processed_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        seed=args.seed,
    )
