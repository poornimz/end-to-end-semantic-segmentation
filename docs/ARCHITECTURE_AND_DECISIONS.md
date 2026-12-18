# Architecture & Engineering Decisions: Martian Terrain Semantic Segmentation for Autonomous Landing Site Detection

> **System Scope:** End-to-end U-Net semantic segmentation pipeline on NASA MRO-CTX (Mars Reconnaissance Orbiter Context Camera) panchromatic orbital imagery (~6 m/pixel), paired with morphological lander-footprint safety analysis and a mission-control Streamlit inference dashboard.

---

## System Architecture Overview

```mermaid
flowchart LR
    A["MRO-CTX Imagery<br/>(NASA PDS / Procedural Fallback)"] --> B["Tile-Level Split<br/>(70% Train / 15% Val / 15% Test)"]
    B --> C["256x256 Patch Extraction<br/>& Orbital Augmentations"]
    C --> D["PyTorch U-Net<br/>(Encoder-Decoder + Skip Connections)"]
    D --> E["Dice + Weighted CE Loss<br/>& mIoU / Dice Monitoring"]
    E --> F["Best Model Checkpoint<br/>(models/best_unet_mars.pth)"]
    F --> G["Morphological Erosion &<br/>Distance Transform Safety Map"]
    G --> H["Top-K Ranked Landing Sites<br/>& Streamlit Mission Control UI"]
```

---

## 1. Problem Framing: Semantic Segmentation vs. Object Detection

Autonomous Entry, Descent, and Landing (EDL) systems—such as Terrain Relative Navigation (TRN) and Hazard Detection and Avoidance (HDA)—cannot rely solely on axis-aligned bounding-box object detection for landing site certification.

| Criterion | Object Detection (e.g., YOLO / Faster R-CNN) | Pixel-Level Semantic Segmentation (U-Net) |
| :--- | :--- | :--- |
| **Spatial Precision** | Axis-aligned bounding boxes include safe regolith pixels inside irregular crater/ridge boxes and miss irregular rock margins. | Exact pixel-wise boundary delineation across irregular ejecta blankets, sinuous rilles, crater rims, and talus slopes. |
| **Safe-Zone Synthesis** | Does not directly output a contiguous hazard-free surface mask suitable for lander footprint clearance checks. | Directly produces a binary/multi-class traversability & hazard map enabling exact morphological disk erosion for lander footprint sizing. |
| **Continuous Terrain Classes** | Struggles with amorphous terrain regions (e.g., rough bedrock fields, sloping terrain, smooth dust plains) that lack discrete object boundaries. | Models continuous, amorphous geologic units (smooth plains vs. rough bedrock) naturally at every pixel. |
| **EDL Safety Guarantee** | Bounding box overlap heuristics cannot certify a minimum circular radius free of hazards. | Enables deterministic Euclidean Distance Transform (EDT) clearance scoring at 6 m/pixel precision. |

**Decision:** Formulate autonomous landing zone certification as **3-class pixel-level semantic segmentation**:
- **Class 0 — Safe Flat Terrain (`SAFE_FLAT`):** Smooth aeolian plains and flat regolith suitable as touchdown candidates.
- **Class 1 — Crater / Depression Hazard (`CRATER`):** Impact crater bowls, steep inner walls, raised rims, and proximal ejecta blankets.
- **Class 2 — Rough / Rocky / High-Slope Hazard (`ROUGH_ROCKY`):** Fractured bedrock outcrops, boulder fields, ridges, and high-slope escarpments.

---

## 2. Dataset Selection: Why NASA MRO-CTX (~6 m/pixel)

Choosing the right orbital sensor balances **spatial resolution** (ability to resolve lander-scale hazards) against **swath coverage** (ability to survey full landing ellipses, typically 10–20 km across):

| Instrument | Resolution | Swath Width | Strengths | Limitations for Regional EDL Site Selection |
| :--- | :--- | :--- | :--- | :--- |
| **MRO-HiRISE** | ~0.25–0.50 m/px | ~6 km (narrow) | Resolves sub-meter boulders and exact rover-scale hazards. | Narrow swath, huge data volume, incomplete global coverage; impractical as sole primary survey sensor for large landing ellipses. |
| **MRO-CTX** *(Selected)* | **~5–6 m/px** | **~30 km (wide)** | **Near-global Martian coverage (>99%), wide 30 km swath, sharp panchromatic contrast resolving >=12–18 m craters and major rock/slope units.** | Does not resolve sub-meter pebbles (handled downstream by terminal lidar/descent camera or HiRISE follow-up). |
| **MOLA (MGS)** | ~463 m/px gridded | Global altimetry | Direct regional elevation and macro-slope measurements. | Far too coarse (~463 m/px) to detect 15–100 m craters, boulder fields, or local landing hazards. |

**Decision:** Target **NASA MRO-CTX panchromatic (grayscale, 1-channel) imagery**. At ~6 m/pixel, a `256x256` patch covers `1.536 km x 1.536 km`, and a lander footprint safety buffer of radius `12 px` (`72 m` radius / `144 m` diameter) provides an authentic regional landing-ellipse hazard filter prior to HiRISE/TRN pinpoint targeting.

### Acquisition & Offline Reproducibility
Public NASA PDS / USGS Astrogeology MRO-CTX browse products provide real panchromatic orbital strips, yet they **do not ship with pixel-accurate multi-class terrain segmentation masks**. Therefore, `src/dataset_downloader.py` implements a dual-mode acquisition layer:
1. **Real NASA / USGS MRO-CTX Fetching:** Queries public NASA/USGS/Wikimedia MRO-CTX browse samples into `data/raw/real_ctx/` for real-imagery visual inference and geomorphological stress-testing.
2. **Physically Grounded Procedural MRO-CTX Generator (Guaranteed Fallback):** Synthesizes `1024x1024` orbital tiles with exact pixel-level ground truth masks (`data/raw/tiles/` and `data/raw/masks/`) modeling:
   - Directional Martian solar incidence gradients (sunlit rim vs. shadowed interior crater wall),
   - Multi-scale impact craters with parabolic bowls, raised rims, and ejecta aprons,
   - Anisotropic fractured bedrock ridges, boulder speckles, and steep talus slopes via multi-octave fractional noise + local gradient roughness,
   - Realistic panchromatic sensor noise and smooth regolith basins.

---

## 3. Model Architecture: U-Net with BatchNorm & Skip Connections

Planetary remote sensing datasets typically contain orders of magnitude fewer labeled pixels than terrestrial urban benchmarks (e.g., Cityscapes). We select a **4-stage Encoder-Decoder U-Net** (`src/model.py`):

- **Why U-Net over heavy ViT/Mask2Former backbones?**
  - **Inductive Bias for Small Datasets:** Convolutional weight sharing + symmetric skip connections converge reliably on limited planetary training tiles without overfitting.
  - **High-Frequency Boundary Preservation:** Fine crater rims, sharp shadow transitions, and narrow rocky ridges are lost in deep strided pooling; encoder-to-decoder feature concatenation restores exact spatial localization at full `256x256` resolution.
  - **Lightweight Onboard / Ground-Station Footprint:** With `base_channels=32` (`32 -> 64 -> 128 -> 256 -> 512`), the network requires ~7.7M parameters (~30 MB FP32 weights), enabling rapid CPU/GPU inference in mission-control tools and straightforward quantization/ONNX export for flight-like compute targets.
- **Architectural Details:**
  - Single-channel panchromatic input `(B, 1, 256, 256)`.
  - `DoubleConv` blocks (`Conv2d 3x3 -> BatchNorm2d -> ReLU` x2) stabilize gradient flow across high-contrast sunlit/shadowed Martian terrain.
  - Bottleneck `Dropout2d(p=0.15)` regularizes high-level contextual representations.
  - Transposed-convolution (`ConvTranspose2d 2x2`) upsampling paired with channel-wise skip concatenation and a `1x1` 3-class logit head.

---

## 4. Loss Function & Evaluation Metrics

### Why Combined Dice + Weighted Cross-Entropy Loss?
Martian terrain exhibits substantial **class imbalance**: safe smooth plains often account for 55–75% of surface area, whereas craters and steep rocky outcrops occupy smaller, high-consequence regions.
- **Standard Pixel Accuracy** is misleading: predicting 100% "Safe Flat Terrain" on a benign region still yields >70% accuracy while failing completely on mission-critical hazards (zero recall on craters/rocks).
- **Weighted Cross-Entropy (`CE`)** penalizes misclassifying minority hazard classes (`CRATER`, `ROUGH_ROCKY`) proportionally more than flat plains and maintains well-behaved pixel-wise gradients early in training.
- **Multi-Class Soft Dice Loss (`1 - Dice`)** directly optimizes region overlap (harmonic mean of precision and recall) per class, preventing small craters and thin rocky ridges from being overwhelmed by background pixels.

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{Weighted-CE}} + 0.5 \cdot \mathcal{L}_{\text{Soft-Dice}}$$

### Why Mean IoU & Dice Coefficient?
- **Mean IoU (Jaccard Index):** $\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}$ strictly penalizes both false hazard alarms (which waste viable landing zones) and missed hazards (which endanger spacecraft survival).
- **Per-Class Precision, Recall & Dice (F1):** Explicitly tracked on the held-out test set so mission engineers can audit **Hazard Recall** (missed hazards are catastrophic) separately from **Safe-Terrain Precision** (false-safe predictions are catastrophic).

---

## 5. Domain-Specific Data Augmentation & Leakage Prevention

### Tile-Level Split Before Patching
Slicing overlapping or adjacent `256x256` patches from a `1024x1024` tile *before* splitting into Train/Val/Test leaks spatial context and terrain texture across splits, artificially inflating validation metrics. `src/preprocessing.py` splits **entire orbital tiles first** (`70% Train / 15% Val / 15% Test`) and only then extracts `256x256` patches.

### Physically Valid Orbital Augmentations
Nadir-pointing orbital imagery from MRO-CTX obeys distinct physical invariances compared to terrestrial ground-level photos:
- **Valid Spatial Transforms:**
  - **90°/180°/270° Rotations & Horizontal/Vertical Flips:** Spacecraft orbital ground-tracks cross Mars at arbitrary headings relative to surface geology; there is no canonical "up" direction in nadir orbital imagery.
  - **Continuous In-Plane Rotations (`ShiftScaleRotate` with reflection padding):** Preserves terrain continuity without introducing artificial black borders that could mimic deep crater shadows.
- **Valid Radiometric Transforms:**
  - **Brightness/Contrast & Gamma Jitter:** Simulates varying Martian solar incidence angles ($L_s$), local time-of-day illumination, and atmospheric dust optical depth ($\tau$).
  - **Mild Gaussian Read Noise:** Models CTX CCD thermal/readout noise variability.
- **Excluded Unrealistic Transforms:**
  - **Elastic Deformations / Perspective Warps / Heavy Cutout:** Distort circular impact crater geometry and topographic continuity, violating nadir orbital geometry.
  - **Color Hue/Saturation Jitter:** MRO-CTX is strictly panchromatic grayscale.

---

## 6. Post-Processing: Morphological Lander Footprint Certification

A single "safe" pixel (`6 m x 6 m`) surrounded by boulders cannot safely accommodate a lander. `src/evaluate.py` converts raw semantic segmentation masks into **actionable Landing Safety Maps**:
1. **Confidence Gating:** Retain pixels predicted as Class 0 (`Safe Flat Terrain`) whose softmax probability $P(\text{Safe}) \ge \tau_{\text{conf}}$ (default `0.60`).
2. **Morphological Disk Erosion:** Erode the candidate safe binary mask using a circular structuring element of radius $R_{\text{lander}}$ (e.g., `12 px` $\approx 72\text{ m}$ safety radius at `6 m/px`). Any surviving pixel is guaranteed to have a full hazard-free circular footprint around it.
3. **Euclidean Distance Transform (EDT) & Safety Scoring:** Compute exact pixel distance $d(x, y)$ to the nearest hazard (`CRATER` or `ROUGH_ROCKY`), and score candidate centers via:
   $$\text{SafetyScore}(x, y) = 100 \times \left(0.6 \cdot \min\left(1, \frac{d(x, y)}{3 R_{\text{lander}}}\right) + 0.4 \cdot \bar{P}_{\text{Safe}}(x, y)\right)$$
4. **Non-Maximum Suppression (NMS):** Greedily extract the **Top-3 spatially separated landing coordinates `(x, y)`** separated by at least $2 R_{\text{lander}}$ to present diverse primary and backup touchdown targets in the Streamlit Mission Control UI.
