"""
Dataset acquisition for NASA MRO-CTX Martian terrain semantic segmentation.

Supports two complementary modes:
1. Automated fetching of public NASA / USGS MRO-CTX sample panchromatic browse
   imagery into `data/raw/real_ctx/` for real-world visual inference testing.
2. Physically grounded procedural MRO-CTX DEM + photometric terrain generator
   producing 1024x1024 orbital tiles and pixel-accurate 3-class hazard masks in
   `data/raw/tiles/` and `data/raw/masks/` for guaranteed offline training.

Classes:
    0: Safe Flat Terrain (Landing Candidate)
    1: Crater / Depression Hazard
    2: Rough / Rocky / High-Slope Hazard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import requests
from PIL import Image

CLASS_NAMES: Dict[int, str] = {
    0: "Safe Flat Terrain",
    1: "Crater / Depression Hazard",
    2: "Rough / Rocky / High-Slope Hazard",
}

# NASA Open Data Images API query for real MRO-CTX browse imagery.
NASA_IMAGES_API = "https://images-api.nasa.gov/search"
PUBLIC_CTX_FALLBACK_URLS: List[Tuple[str, str]] = [
    (
        "ctx_PIA24264.jpg",
        "https://images-assets.nasa.gov/image/PIA24264/PIA24264~medium.jpg",
    ),
    (
        "ctx_PIA16058.jpg",
        "https://images-assets.nasa.gov/image/PIA16058/PIA16058~medium.jpg",
    ),
    (
        "ctx_PIA22229.jpg",
        "https://images-assets.nasa.gov/image/PIA22229/PIA22229~medium.jpg",
    ),
]


def _fbm_noise(
    shape: Tuple[int, int],
    octaves: int = 5,
    persistence: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate smooth multi-octave 2D fractional Brownian motion noise in [0, 1]."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = shape
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    base_grid = 8

    for octave in range(octaves):
        freq = base_grid * (2 ** octave)
        gh = max(2, min(h, freq))
        gw = max(2, min(w, freq))
        coarse = rng.random((gh, gw), dtype=np.float32)
        upsampled = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += amp * upsampled
        total_amp += amp
        amp *= persistence

    acc /= max(total_amp, 1e-6)
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)
    return acc


def _generate_single_ctx_tile(
    tile_size: int,
    seed: int,
    terrain_profile: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Synthesize a physically realistic MRO-CTX orbital tile and 3-class hazard mask.

    Constructs a continuous Martian Digital Elevation Model (DEM) with regional
    plains, fractured bedrock/boulder roughness, and multi-scale impact craters,
    then renders panchromatic reflectance via directional solar hillshading.
    """
    rng = np.random.default_rng(seed)

    # 1. Base regional elevation (gentle undulating regolith plains)
    base_dem = _fbm_noise((tile_size, tile_size), octaves=4, persistence=0.48, rng=rng) * 14.0

    # 2. Rough / bedrock / ridge elevation component depending on terrain profile
    rough_macro = _fbm_noise((tile_size, tile_size), octaves=5, persistence=0.58, rng=rng)
    rough_micro = _fbm_noise((tile_size, tile_size), octaves=6, persistence=0.62, rng=rng)

    # Ridged noise creates realistic Martian tectonic scarps & fractured bedrock outcrops
    ridged = 1.0 - np.abs(2.0 * rough_macro - 1.0)
    ridged = np.power(np.clip(ridged, 0.0, 1.0), 2.4)

    if terrain_profile == "plains":
        rough_thresh = 0.72
        num_craters = int(rng.integers(14, 24))
        ridge_gain = 18.0
    elif terrain_profile == "rugged":
        rough_thresh = 0.50
        num_craters = int(rng.integers(20, 34))
        ridge_gain = 32.0
    else:  # "mixed"
        rough_thresh = 0.61
        num_craters = int(rng.integers(18, 30))
        ridge_gain = 25.0

    rough_field = 0.65 * ridged + 0.35 * rough_micro
    # Smooth slightly so rocky zones form coherent geological units rather than isolated pixels
    rough_field_smooth = cv2.GaussianBlur(rough_field, (15, 15), sigmaX=4.0)
    rocky_zone = rough_field_smooth > rough_thresh

    # Add high-frequency boulder & outcrop relief inside rocky zones
    boulder_noise = rng.normal(0.0, 1.0, (tile_size, tile_size)).astype(np.float32)
    boulder_relief = cv2.GaussianBlur(boulder_noise, (5, 5), sigmaX=1.1) * 5.5
    dem = base_dem + ridged * ridge_gain + rocky_zone.astype(np.float32) * (boulder_relief + 4.0)

    # 3. Multi-scale impact craters (parabolic bowls + raised rims + ejecta apron)
    crater_mask = np.zeros((tile_size, tile_size), dtype=bool)
    yy, xx = np.ogrid[:tile_size, :tile_size]

    # Power-law-inspired crater radii distribution (many small, fewer large craters)
    radii = rng.pareto(a=2.1, size=num_craters) * 14.0 + 10.0
    radii = np.clip(radii, 10.0, tile_size * 0.11)
    radii = np.sort(radii)[::-1]

    for r in radii:
        margin = int(r * 0.5)
        cx = float(rng.integers(margin, tile_size - margin))
        cy = float(rng.integers(margin, tile_size - margin))

        x0 = max(0, int(cx - 1.6 * r))
        x1 = min(tile_size, int(cx + 1.6 * r) + 1)
        y0 = max(0, int(cy - 1.6 * r))
        y1 = min(tile_size, int(cy + 1.6 * r) + 1)

        sub_y = yy[y0:y1, :] - cy
        sub_x = xx[:, x0:x1] - cx
        dist = np.sqrt(sub_x ** 2 + sub_y ** 2).astype(np.float32)
        norm_r = dist / max(r, 1e-4)

        # Depth scales sublinearly with diameter
        depth = 0.36 * r + rng.uniform(2.0, 5.0)
        rim_height = 0.18 * depth

        delta_z = np.zeros_like(norm_r, dtype=np.float32)
        bowl = norm_r < 1.0
        rim = (norm_r >= 1.0) & (norm_r < 1.45)

        delta_z[bowl] = -depth * (1.0 - norm_r[bowl] ** 2) + rim_height * (norm_r[bowl] ** 3)
        delta_z[rim] = rim_height * np.exp(-((norm_r[rim] - 1.0) / 0.22) ** 2)

        dem[y0:y1, x0:x1] += delta_z
        # Mark bowl + steep rim crest (up to 1.18 * R) as Crater / Depression Hazard
        crater_mask[y0:y1, x0:x1] |= norm_r <= 1.18

    # 4. Derive ground-truth slope hazard from DEM gradients (excluding craters which are Class 1)
    dz_dy, dz_dx = np.gradient(dem)
    slope_mag = np.sqrt(dz_dx ** 2 + dz_dy ** 2)
    steep_slope = slope_mag > np.percentile(slope_mag, 83)

    # Clean tiny morphological speckles in mask so labels represent coherent landing hazards
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rough_hazard = (rocky_zone | steep_slope).astype(np.uint8)
    rough_hazard = cv2.morphologyEx(rough_hazard, cv2.MORPH_CLOSE, kernel_close).astype(bool)

    mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
    mask[rough_hazard] = 2
    mask[crater_mask] = 1  # Craters take precedence over general roughness

    # 5. Photometric MRO-CTX Panchromatic Rendering (Lambertian + Lommel-Seeliger shading)
    azimuth_rad = np.deg2rad(rng.uniform(0.0, 360.0))
    incidence_rad = np.deg2rad(rng.uniform(35.0, 62.0))  # Realistic Mars CTX solar elevation
    sun_x = np.sin(incidence_rad) * np.cos(azimuth_rad)
    sun_y = np.sin(incidence_rad) * np.sin(azimuth_rad)
    sun_z = np.cos(incidence_rad)

    # Surface normal from DEM
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(dem, dtype=np.float32) * 1.4
    norm_len = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + 1e-6
    nx /= norm_len
    ny /= norm_len
    nz /= norm_len

    cos_i = np.clip(nx * sun_x + ny * sun_y + nz * sun_z, 0.04, 1.0)
    # Lommel-Seeliger / Lambert blend characteristic of dusty planetary regolith
    shade = 0.55 * cos_i + 0.45 * (cos_i / (cos_i + sun_z + 1e-5)) * (1.0 + sun_z) * 0.5

    # Regional albedo variation (bright aeolian dust vs darker basaltic bedrock)
    albedo = 0.56 + 0.16 * _fbm_noise((tile_size, tile_size), octaves=3, persistence=0.5, rng=rng)
    albedo[mask == 2] -= 0.08  # Exposed basaltic rock / boulder fields tend slightly darker
    albedo[mask == 0] += 0.04  # Dust-mantled smooth plains slightly brighter

    # Subtle wind-streak texture on smooth plains
    wind_angle = rng.uniform(0, np.pi)
    grid_y, grid_x = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
    wind_coord = grid_x * np.cos(wind_angle) + grid_y * np.sin(wind_angle)
    aeolian = 0.018 * np.sin(wind_coord * 0.08 + rough_micro * 3.0)

    reflectance = albedo * (0.45 + 0.78 * shade) + aeolian

    # Add realistic MRO-CTX CCD read noise & micro-speckle inside rocky zones
    read_noise = rng.normal(0.0, 0.022, (tile_size, tile_size)).astype(np.float32)
    rock_speckle = rocky_zone.astype(np.float32) * rng.normal(0.0, 0.045, (tile_size, tile_size)).astype(np.float32)
    img_float = np.clip(reflectance + read_noise + rock_speckle, 0.0, 1.0)

    # Stretch contrast to full 8-bit dynamic range cleanly
    p1, p99 = np.percentile(img_float, (0.5, 99.5))
    img_norm = np.clip((img_float - p1) / max(p99 - p1, 1e-4), 0.0, 1.0)
    img_uint8 = (img_norm * 255.0).astype(np.uint8)

    total_px = float(tile_size * tile_size)
    stats = {
        "safe_pct": float((mask == 0).sum() / total_px * 100.0),
        "crater_pct": float((mask == 1).sum() / total_px * 100.0),
        "rough_pct": float((mask == 2).sum() / total_px * 100.0),
    }
    return img_uint8, mask, stats


def _discover_nasa_ctx_urls(timeout: int = 8, max_items: int = 3) -> List[Tuple[str, str]]:
    """Query NASA Images Open API for authentic MRO-CTX browse URLs."""
    try:
        resp = requests.get(
            NASA_IMAGES_API,
            params={"q": "MRO Context Camera Mars", "media_type": "image"},
            headers={"User-Agent": "MartianLandingSegPipeline/1.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        items = resp.json().get("collection", {}).get("items", [])
        discovered: List[Tuple[str, str]] = []
        for item in items:
            data = item.get("data", [{}])[0]
            nasa_id = data.get("nasa_id", "ctx_sample")
            links = item.get("links", [])
            href = next((lnk.get("href") for lnk in links if lnk.get("href")), None)
            if href:
                safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in nasa_id)
                discovered.append((f"nasa_{safe_id}.jpg", href))
            if len(discovered) >= max_items:
                break
        return discovered if discovered else PUBLIC_CTX_FALLBACK_URLS
    except Exception:
        return PUBLIC_CTX_FALLBACK_URLS


def fetch_real_ctx_samples(output_dir: Path, timeout: int = 8) -> List[str]:
    """
    Attempt to download public NASA/JPL MRO-CTX browse imagery into `output_dir`.
    Fails gracefully without halting the pipeline if offline or rate-limited.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []
    headers = {"User-Agent": "MartianLandingSegPipeline/1.0 (Academic/Research)"}
    candidate_urls = _discover_nasa_ctx_urls(timeout=timeout, max_items=3)

    for filename, url in candidate_urls:
        target_path = output_dir / filename
        png_path = target_path.with_suffix(".png")
        if png_path.exists() and png_path.stat().st_size > 10_000:
            downloaded.append(str(png_path))
            continue
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            target_path.write_bytes(resp.content)
            # Validate image readability and convert to panchromatic grayscale PNG
            with Image.open(target_path) as im:
                gray = im.convert("L")
                gray.save(png_path)
            if png_path != target_path and target_path.exists():
                target_path.unlink()
            downloaded.append(str(png_path))
            print(f"[NASA MRO-CTX] Downloaded sample: {png_path.name}")
        except Exception as exc:
            if target_path.exists():
                target_path.unlink()
            print(f"[NASA MRO-CTX] Skipped {url} ({exc.__class__.__name__}: {exc})")

    return downloaded


def build_dataset(
    raw_dir: Path,
    num_tiles: int = 24,
    tile_size: int = 1024,
    seed: int = 42,
    skip_download: bool = False,
) -> Dict[str, object]:
    """Create raw dataset directory with optional NASA MRO-CTX samples + procedural tiles."""
    tiles_dir = raw_dir / "tiles"
    masks_dir = raw_dir / "masks"
    real_ctx_dir = raw_dir / "real_ctx"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    real_samples: List[str] = []
    if not skip_download:
        print("Attempting to fetch public NASA/JPL MRO-CTX browse samples...")
        real_samples = fetch_real_ctx_samples(real_ctx_dir)

    profiles = ["plains", "mixed", "rugged"]
    tile_records = []
    print(f"Generating {num_tiles} physically grounded MRO-CTX tiles ({tile_size}x{tile_size})...")

    for idx in range(num_tiles):
        profile = profiles[idx % len(profiles)]
        tile_id = f"ctx_tile_{idx:03d}"
        img, mask, stats = _generate_single_ctx_tile(
            tile_size=tile_size,
            seed=seed + idx * 17,
            terrain_profile=profile,
        )
        tile_path = tiles_dir / f"{tile_id}.png"
        mask_path = masks_dir / f"{tile_id}_mask.png"

        Image.fromarray(img, mode="L").save(tile_path)
        Image.fromarray(mask, mode="L").save(mask_path)

        tile_records.append(
            {
                "tile_id": tile_id,
                "profile": profile,
                "image_path": str(tile_path.as_posix()),
                "mask_path": str(mask_path.as_posix()),
                **stats,
            }
        )

    manifest = {
        "tile_size": tile_size,
        "num_tiles": num_tiles,
        "pixel_scale_m": 6.0,
        "classes": CLASS_NAMES,
        "real_ctx_samples": real_samples,
        "tiles": tile_records,
    }
    manifest_path = raw_dir / "raw_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    mean_safe = np.mean([r["safe_pct"] for r in tile_records])
    mean_crater = np.mean([r["crater_pct"] for r in tile_records])
    mean_rough = np.mean([r["rough_pct"] for r in tile_records])
    print(
        f"Dataset ready in {raw_dir}: {num_tiles} tiles | "
        f"Avg class balance -> Safe: {mean_safe:.1f}%, Crater: {mean_crater:.1f}%, Rough: {mean_rough:.1f}%"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Acquire MRO-CTX dataset & terrain masks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--num-tiles", type=int, default=24)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-download", action="store_true", help="Skip external HTTP requests.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(
        raw_dir=args.raw_dir,
        num_tiles=args.num_tiles,
        tile_size=args.tile_size,
        seed=args.seed,
        skip_download=args.skip_download,
    )
