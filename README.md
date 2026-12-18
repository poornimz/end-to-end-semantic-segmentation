# Martian Terrain Semantic Segmentation for Autonomous Landing Site Detection

An end-to-end aerospace computer vision and MLOps pipeline using **PyTorch U-Net** semantic segmentation on **NASA MRO-CTX** (Mars Reconnaissance Orbiter Context Camera, ~6 m/pixel) orbital imagery to classify safe landing zones vs. terrain hazards and compute footprint-certified touchdown coordinates.

---

## Key Capabilities

- **Dual-Mode Dataset Acquisition (`src/dataset_downloader.py`):** Attempts automated retrieval of public NASA/USGS MRO-CTX imagery and includes a physically realistic procedural MRO-CTX terrain & ground-truth hazard generator (directional solar incidence, crater bowls/rims, fractured bedrock ridges, boulder fields, smooth regolith) for guaranteed offline reproducibility.
- **Leakage-Free Preprocessing (`src/preprocessing.py`):** Splits large orbital tiles (`70% Train / 15% Val / 15% Test`) *before* extracting `256x256` patches, with physically valid nadir orbital augmentations (rotations, flips, solar gamma/contrast jitter).
- **U-Net Segmentation Model (`src/model.py` & `src/train.py`):** 4-stage PyTorch U-Net (`BatchNorm2d`, `ReLU`, `ConvTranspose2d`, skip connections) trained with combined **Weighted Cross-Entropy + Soft Dice Loss**, tracking Mean IoU, Dice Score, and saving the best checkpoint to `models/best_unet_mars.pth`.
- **Quantitative Evaluation & Safe-Zone Scoring (`src/evaluate.py`):** Computes per-class IoU, Precision, Recall, Dice/F1, confusion matrix, and applies **morphological erosion + Euclidean Distance Transform** to certify lander footprints and rank Top-3 `(x, y)` touchdown coordinates.
- **Interactive Mission Control Dashboard (`app.py`):** Dark-themed Streamlit web application featuring a 4-panel visual inspection view, confidence & footprint radius controls, telemetry breakdown, and downloadable JSON mission reports.
- **End-to-End Notebook (`notebooks/01_end_to_end_pipeline.ipynb`):** Complete interactive walkthrough from dataset download and EDA to training, error analysis, and export.

---

## Terrain Classes

| Class ID | Label | Description |
| :---: | :--- | :--- |
| `0` | **Safe Flat Terrain** | Smooth dust-mantled plains and flat regolith (landing candidate) |
| `1` | **Crater / Depression Hazard** | Impact crater bowls, sunlit/shadowed rims, and proximal ejecta |
| `2` | **Rough / Rocky / High-Slope Hazard** | Fractured bedrock outcrops, boulder fields, and steep escarpments |

---

## Repository Structure

```text
martian-landing-segmentation/
├── data/
│   ├── raw/                  # Downloaded MRO-CTX samples, synthetic tiles & masks
│   └── processed/            # 256x256 tiled patches & train/val/test split manifests
├── notebooks/
│   └── 01_end_to_end_pipeline.ipynb  # Complete workflow from EDA to export
├── src/
│   ├── dataset_downloader.py # NASA MRO-CTX fetcher + procedural terrain fallback
│   ├── preprocessing.py      # Tile-level splitting, 256x256 patching & augmentations
│   ├── model.py              # PyTorch U-Net + DiceCE combined loss & metrics
│   ├── train.py              # Training loop, checkpointing & history plots
│   └── evaluate.py           # Test metrics, confusion matrix & morphological safe-zone scoring
├── models/
│   └── best_unet_mars.pth    # Saved PyTorch model weights & metadata
├── docs/
│   └── ARCHITECTURE_AND_DECISIONS.md # Comprehensive engineering design doc
├── app.py                    # Interactive Streamlit Mission Control dashboard
├── requirements.txt          # Pinned project dependencies
└── README.md                 # Project overview, setup, and usage guide
```

---

## Quickstart Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Acquire Dataset & Prepare 256x256 Patches
```bash
python src/dataset_downloader.py --num-tiles 24 --tile-size 1024
python src/preprocessing.py --patch-size 256 --stride 256
```

### 3. Train the U-Net Model
```bash
python src/train.py --epochs 25 --batch-size 8 --lr 1e-3
```
Checkpoints and training curves are saved to `models/best_unet_mars.pth` and `models/training_history.png`.

### 4. Evaluate & Generate Safe Landing Zone Grids
```bash
python src/evaluate.py --footprint-radius 12 --conf-threshold 0.60
```
Outputs per-class IoU/Dice metrics, `models/confusion_matrix.png`, `models/eval_comparison.png`, and `models/eval_metrics.json`.

### 5. Launch the Streamlit Mission Control App
```bash
streamlit run app.py
```

---

## Engineering Design Rationale

For detailed justifications of problem framing, MRO-CTX sensor selection, U-Net skip-connection design, Dice + Cross-Entropy loss formulation, and nadir orbital augmentations, see [ARCHITECTURE_AND_DECISIONS.md](docs/ARCHITECTURE_AND_DECISIONS.md).
