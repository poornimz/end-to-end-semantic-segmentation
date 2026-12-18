# Dataset Preparation, Multi-Class Masking & Preprocessing Guide

This guide explains how Martian orbital imagery is acquired, labeled at the pixel level, split without spatial leakage, patched, augmented, and normalized before entering the `MartianUNet` model.

---

## 1. Is This Multi-Class Masking?

**Yes.** This project performs **3-class pixel-level semantic segmentation** (multi-class classification at *every pixel* `(y, x)` rather than a single label per image or bounding boxes).

Each ground-truth mask in `data/raw/masks/` and `data/processed/*/masks/` is a single-channel 8-bit grayscale PNG (`H x W`) whose integer pixel values encode terrain classes directly:

| Pixel Value | Class Name | Terrain Meaning |
| :---: | :--- | :--- |
| **`0`** | **Safe Flat Terrain** | Smooth aeolian dust plains & flat regolith (touchdown candidate) |
| **`1`** | **Crater / Depression Hazard** | Impact crater bowls, steep inner walls, and raised crater rims |
| **`2`** | **Rough / Rocky / High-Slope Hazard** | Fractured bedrock outcrops, boulder relief, and steep topographic slopes |

When loaded by [`MartianTerrainDataset`](../src/preprocessing.py), the mask is cast to a `torch.int64` tensor of shape `(256, 256)` containing values `{0, 1, 2}`. The U-Net outputs raw logits of shape `(B, 3, 256, 256)`—one probability score channel per terrain class at every pixel—supervised by combined Weighted Cross-Entropy + Multi-Class Soft Dice loss (`DiceCELoss`).

---

## 2. Step 1 — Data Acquisition & Mask Synthesis (`src/dataset_downloader.py`)

### A. Real NASA MRO-CTX Browse Imagery
`fetch_real_ctx_samples()` queries the **NASA Images Open API** (`https://images-api.nasa.gov/search?q=MRO+Context+Camera+Mars&media_type=image`) with fallback JPL/NASA browse URLs, converts downloaded images to panchromatic grayscale (`L`), and stores them in `data/raw/real_ctx/` (e.g., `nasa_PIA21488.png`, `nasa_PIA25587.png`, `nasa_PIA17703.png`).
- **Role:** Used for real-imagery visual inference testing and interactive inspection in `app.py`.
- **Why not used directly for supervised training?** Public NASA browse images do not include pixel-accurate 3-class segmentation masks.

### B. Physically Grounded DEM & Photometric Tile Generation
For supervised training, validation, and testing, `_generate_single_ctx_tile()` synthesizes **24 orbital tiles (`1024x1024`, ~6.0 m/px)** across three terrain profiles (`plains`, `mixed`, `rugged`) in `data/raw/tiles/` and `data/raw/masks/`:

```mermaid
flowchart TD
    A["1. Build Continuous 2D DEM<br/>(FBM Plains + Ridged Bedrock + Boulders + Parabolic Craters)"] --> B["2. Compute Surface Gradients<br/>(dz/dx, dz/dy) & Slope Magnitude"]
    B --> C["3a. Photometric Hillshade<br/>Lambertian + Lommel-Seeliger + Albedo + CCD Noise<br/>-> Grayscale MRO-CTX Tile"]
    B --> D["3b. Exact Geometric Masking<br/>0: Safe | 2: Rocky/Steep Slope | 1: Crater (<= 1.18 R)<br/>-> Pixel-Aligned 3-Class Mask"]
```

**Masking Precedence Rules (inside `_generate_single_ctx_tile`):**
1. **Base (`0` — Safe Flat Terrain):** All pixels start as smooth undulating plains.
2. **Rough / Rocky / High-Slope (`2`):** Pixels where smoothed multi-octave ridged bedrock noise exceeds the terrain profile threshold (`rocky_zone`) **or** DEM slope magnitude exceeds the 83rd percentile (`steep_slope`), cleaned with a `5x5` elliptical morphological closing (`cv2.MORPH_CLOSE`) to form coherent geological hazard units.
3. **Craters (`1`):** Multi-scale impact craters (Pareto-distributed radii, minimum `10 px`, max `11%` of tile size) are carved into the DEM with parabolic bowls and Gaussian raised rims. Pixels within `1.18 * radius` are labeled Class `1`, taking precedence over general roughness so crater rims and bowls remain cleanly classified as craters.

Because the panchromatic MRO-CTX image is rendered directly from the same DEM gradients via solar azimuth (`0–360°`) and incidence angle (`35–62°`), sunlit crater walls, cast interior shadows, and rocky scarps align pixel-for-pixel with the ground-truth mask.

---

## 3. Step 2 — Leakage-Free Splitting & `256x256` Patching (`src/preprocessing.py`)

### Tile-Level Split Before Patching
If you slice a `1024x1024` tile into `256x256` patches *first* and then randomly split patches into Train/Val/Test, adjacent patches share the same solar angle, regional albedo, and crater ejecta—causing **spatial data leakage**.

`prepare_processed_dataset()` avoids this by calling `_split_tiles()` **at the full-tile level first**:
- **Train:** 16 tiles (`256` patches of `256x256`)
- **Validation:** 3 tiles (`48` patches of `256x256`)
- **Test:** 5 tiles (`80` patches of `256x256`)

All split metadata and paths are recorded in `data/processed/split_manifest.json`.

### Class Imbalance & Inverse-Frequency Weights
Across the 24 generated tiles, average surface coverage is **Safe Flat: `57.2%`**, **Crater: `6.5%`**, and **Rough/Rocky: `36.3%`**. From the training split pixel counts (`[9,320,725; 1,148,329; 6,308,162]`), `preprocessing.py` computes normalized inverse-frequency class weights (clamped at a `0.03` minimum frequency floor):
- **Safe Flat (`0`):** `0.2832`
- **Crater (`1`):** `2.2984`
- **Rough / Rocky (`2`):** `0.4184`

These weights are passed to `DiceCELoss` during training so minority crater hazards are not ignored.

---

## 4. Step 3 — Orbital Data Augmentation & Normalization (`src/preprocessing.py`)

During training (`split == "train"`), `get_orbital_transforms()` applies an **Albumentations** pipeline tailored for nadir-pointing satellite imagery:

| Transform | Parameters | Applied To | Physical Justification |
| :--- | :--- | :--- | :--- |
| `RandomRotate90` | `p=0.5` | Image + Mask | Spacecraft orbital headings cross Mars at arbitrary azimuths; there is no canonical "up" direction. |
| `HorizontalFlip` | `p=0.5` | Image + Mask | Nadir terrain hazard statistics are mirror-invariant. |
| `VerticalFlip` | `p=0.5` | Image + Mask | Same nadir mirror invariance along cross-track/along-track axes. |
| `Affine` | `rotate=(-180, 180)`, `scale=(0.92, 1.08)`, `border_mode=BORDER_REFLECT_101`, `p=0.5` | Image + Mask | Covers full 360° orbital orientation invariance and minor altitude/scale shifts. Reflection padding avoids artificial black edges that resemble crater shadows. |
| `RandomBrightnessContrast` | `brightness_limit=0.18`, `contrast_limit=0.18`, `p=0.6` | **Image only** | Simulates Martian solar incidence variation and atmospheric dust optical depth changes without altering ground-truth labels. |
| `RandomGamma` | `gamma_limit=(82, 118)`, `p=0.4` | **Image only** | Models non-linear sensor response and regolith photometric contrast differences. |
| `Resize` | `256 x 256` | Image + Mask | Guarantees uniform tensor dimensions. |

**Important Masking Safety Detail:** Albumentations automatically applies **bilinear/cubic interpolation** to the image and **nearest-neighbor (`INTER_NEAREST`)** to the mask during `Affine` and `Resize`, ensuring mask pixels strictly remain integers `{0, 1, 2}` rather than creating invalid fractional intermediate classes.

### Validation & Test Pipeline
For `val` and `test`, **zero random augmentations** are applied—only `A.Resize(256, 256)`.

### Tensor Standardization
Finally, `normalize_ctx_image()` converts the `uint8` grayscale image `[0, 255]` to `[0.0, 1.0]` and standardizes it:
$$x_{\text{norm}} = \frac{x / 255.0 - 0.5}{0.25}$$
producing:
- **Image tensor:** `torch.float32`, shape `(1, 256, 256)`
- **Mask tensor:** `torch.int64`, shape `(256, 256)` with class IDs `{0, 1, 2}`.
