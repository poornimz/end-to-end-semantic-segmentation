"""
Interactive Mission-Control Streamlit Dashboard for Martian Landing Site Detection.

Loads the trained PyTorch U-Net (`models/best_unet_mars.pth`), performs real-time
semantic segmentation on MRO-CTX test tiles or user uploads, applies morphological
lander-footprint erosion, and ranks Top-3 touchdown coordinates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tifffile
from PIL import Image

# Ensure `src` is importable when launched via `streamlit run app.py`
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    compute_safe_landing_zones,
    mask_to_rgb,
    overlay_mask_on_gray,
    predict_patch_or_tile,
    render_safe_landing_overlay,
)
from src.model import load_trained_model

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "best_unet_mars.pth"
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "test" / "images"
REAL_CTX_DIR = PROJECT_ROOT / "data" / "raw" / "real_ctx"
PIXEL_SCALE_M = 6.0

st.set_page_config(
    page_title="MARS-SEG // Autonomous Landing Site Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark Aerospace Mission-Control Theme CSS
st.markdown(
    """
    <style>
    .stApp {
        background-color: #090d12;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f1620;
        border-right: 1px solid #1e293b;
    }
    .mission-header {
        background: linear-gradient(90deg, #0f172a 0%, #162235 60%, #1c1917 100%);
        border: 1px solid #263449;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 16px 22px;
        margin-bottom: 18px;
    }
    .mission-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #f8fafc;
        margin: 0;
    }
    .mission-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .status-pill-warn {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .legend-box {
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
        background: #111822;
        border: 1px solid #1f2937;
        border-radius: 6px;
        padding: 8px 14px;
        margin-bottom: 14px;
        font-size: 0.84rem;
    }
    .legend-dot {
        display: inline-block;
        width: 11px;
        height: 11px;
        border-radius: 2px;
        margin-right: 6px;
        vertical-align: middle;
    }
    div[data-testid="stMetric"] {
        background-color: #111822;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 12px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model(checkpoint_path_str: str):
    """Load and cache the U-Net checkpoint across Streamlit reruns."""
    return load_trained_model(checkpoint_path_str)


def list_sample_images() -> Dict[str, Path]:
    """Collect available test patches and real NASA MRO-CTX sample images."""
    samples: Dict[str, Path] = {}
    if REAL_CTX_DIR.exists():
        for p in sorted(REAL_CTX_DIR.glob("*.png")) + sorted(REAL_CTX_DIR.glob("*.jpg")):
            samples[f"[NASA MRO-CTX] {p.name}"] = p
    if TEST_IMAGES_DIR.exists():
        for p in sorted(TEST_IMAGES_DIR.glob("*.png"))[:24]:
            samples[f"[Test Patch] {p.name}"] = p
    return samples


def read_uploaded_grayscale(uploaded_file) -> Tuple[np.ndarray, str]:
    """Decode PNG, JPG, or GeoTIFF/TIFF uploads into a uint8 2D grayscale array."""
    name = uploaded_file.name
    if name.lower().endswith((".tif", ".tiff")):
        arr = tifffile.imread(uploaded_file)
        if arr.ndim == 3:
            arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
        arr_f = arr.astype(np.float32)
        if arr_f.max() > arr_f.min():
            arr_f = (arr_f - arr_f.min()) / (arr_f.max() - arr_f.min()) * 255.0
        gray = np.clip(arr_f, 0, 255).astype(np.uint8)
    else:
        img = Image.open(uploaded_file).convert("L")
        gray = np.array(img, dtype=np.uint8)

    # Cap ultra-large uploads at 1024px max side for snappy interactive UI responsiveness
    max_side = max(gray.shape)
    if max_side > 1024:
        scale = 1024.0 / max_side
        new_w = max(256, int(gray.shape[1] * scale))
        new_h = max(256, int(gray.shape[0] * scale))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return gray, name


def main() -> None:
    st.markdown(
        """
        <div class="mission-header">
            <div class="mission-title">🛰️ MRO-CTX AUTONOMOUS LANDING SITE CONTROL</div>
            <div class="mission-sub">
                U-Net Semantic Segmentation & Morphological Footprint Certification (~6.0 m/px Panchromatic Imagery)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.subheader("Model & Telemetry Status")
        if DEFAULT_CHECKPOINT.exists():
            model, ckpt, device = get_model(str(DEFAULT_CHECKPOINT))
            param_m = sum(p.numel() for p in model.parameters()) / 1e6
            st.markdown('<span class="status-pill">● MODEL ONLINE</span>', unsafe_allow_html=True)
            st.caption(
                f"Checkpoint: `{DEFAULT_CHECKPOINT.name}`  \n"
                f"Epoch: `{ckpt.get('epoch', '?')}` | Val mIoU: `{ckpt.get('val_miou', 0):.4f}` | "
                f"Val Dice: `{ckpt.get('val_dice', 0):.4f}`  \n"
                f"Compute: `{str(device).upper()}` | Params: `{param_m:.2f}M`"
            )
        else:
            st.markdown('<span class="status-pill-warn">● MODEL WEIGHTS MISSING</span>', unsafe_allow_html=True)
            st.error(
                "No trained weights found at `models/best_unet_mars.pth`. "
                "Run `python src/train.py` first."
            )
            st.stop()

        st.divider()
        st.subheader("Safety & Certification Controls")
        conf_threshold = st.slider(
            "Safe Terrain Confidence Threshold",
            min_value=0.35,
            max_value=0.95,
            value=0.60,
            step=0.05,
            help="Minimum softmax probability required to classify a pixel as Safe Flat Terrain.",
        )

        footprint_radius_px = st.slider(
            "Minimum Lander Footprint Radius (px)",
            min_value=4,
            max_value=32,
            value=12,
            step=1,
            help="Morphological erosion disk radius free of craters and rocky slopes.",
        )
        radius_m = footprint_radius_px * PIXEL_SCALE_M
        st.caption(
            f"Physical Clearance Circle: **{radius_m:.0f} m** radius (**{radius_m * 2:.0f} m** diameter at 6 m/px)"
        )

        overlay_alpha = st.slider(
            "Hazard Overlay Opacity",
            min_value=0.15,
            max_value=0.80,
            value=0.42,
            step=0.05,
        )

        st.divider()
        st.subheader("Orbital Imagery Input")
        uploaded = st.file_uploader(
            "Upload MRO-CTX Tile (.png, .jpg, .tif)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )

        sample_map = list_sample_images()
        selected_label = None
        if sample_map:
            selected_label = st.selectbox(
                "Or Select Sample Orbital Tile",
                options=list(sample_map.keys()),
                index=0,
            )

    # ---------------- Load Active Image ----------------
    if uploaded is not None:
        gray_img, source_name = read_uploaded_grayscale(uploaded)
    elif selected_label is not None:
        img_path = sample_map[selected_label]
        gray_img = np.array(Image.open(img_path).convert("L"), dtype=np.uint8)
        if max(gray_img.shape) > 768:
            scale = 768.0 / max(gray_img.shape)
            gray_img = cv2.resize(
                gray_img,
                (int(gray_img.shape[1] * scale), int(gray_img.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        source_name = selected_label
    else:
        st.warning("No sample images found in `data/` and no file uploaded. Run `src/dataset_downloader.py` and `src/preprocessing.py`.")
        st.stop()

    # ---------------- Inference & Safety Scoring ----------------
    patch_size = int(ckpt.get("model_config", {}).get("patch_size", 256))
    pred_mask, prob_map = predict_patch_or_tile(model, gray_img, device, patch_size=patch_size)
    safety = compute_safe_landing_zones(
        pred_mask=pred_mask,
        prob_map=prob_map,
        footprint_radius_px=footprint_radius_px,
        confidence_threshold=conf_threshold,
        top_k=3,
        pixel_scale_m=PIXEL_SCALE_M,
    )

    seg_rgb = mask_to_rgb(pred_mask)
    hazard_overlay = overlay_mask_on_gray(gray_img, pred_mask, alpha=overlay_alpha)
    landing_overlay = render_safe_landing_overlay(
        gray_img, pred_mask, safety, footprint_radius_px=footprint_radius_px
    )

    # ---------------- Legend & 4-Panel Inspection ----------------
    st.markdown(
        """
        <div class="legend-box">
            <span><span class="legend-dot" style="background:#22c55e;"></span><b>Class 0:</b> Safe Flat Terrain</span>
            <span><span class="legend-dot" style="background:#ef4444;"></span><b>Class 1:</b> Crater / Depression Hazard</span>
            <span><span class="legend-dot" style="background:#f59e0b;"></span><b>Class 2:</b> Rough / Rocky / High-Slope Hazard</span>
            <span><span class="legend-dot" style="background:#38bdf8;"></span><b>L1–L3:</b> Certified Footprint Landing Targets</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Active Target Frame: **{source_name}** — Resolution: `{gray_img.shape[1]}x{gray_img.shape[0]} px` (`~{gray_img.shape[1]*PIXEL_SCALE_M/1000:.2f} x {gray_img.shape[0]*PIXEL_SCALE_M/1000:.2f} km`)")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.image(gray_img, caption="1. Raw MRO-CTX Imagery", width="stretch", clamp=True)
    with col2:
        st.image(seg_rgb, caption="2. Predicted Segmentation Mask", width="stretch")
    with col3:
        st.image(hazard_overlay, caption="3. Terrain Hazard Overlay", width="stretch")
    with col4:
        st.image(landing_overlay, caption="4. Recommended Landing Zones", width="stretch")

    # ---------------- Telemetry & Metrics Panel ----------------
    st.divider()
    st.subheader("Telemetry & Landing Certification Report")
    telem = safety["telemetry"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Safe Flat Terrain", f"{telem['safe_terrain_pct']:.1f}%")
    m2.metric("Certified Landing Area", f"{telem['certified_landing_pct']:.1f}%", help="Pixels passing both confidence gating and morphological footprint erosion.")
    m3.metric("Crater Hazard Coverage", f"{telem['crater_hazard_pct']:.1f}%")
    m4.metric("Rough / Rocky Coverage", f"{telem['rough_hazard_pct']:.1f}%")

    left_panel, right_panel = st.columns([1.35, 1.0])
    with left_panel:
        st.markdown("#### Top-3 Ranked Autonomous Touchdown Coordinates")
        top_sites: List[Dict[str, float]] = safety["top_sites"]
        if top_sites:
            df_sites = pd.DataFrame(top_sites).rename(
                columns={
                    "rank": "Priority",
                    "x": "X (px)",
                    "y": "Y (px)",
                    "safety_score": "Safety Score (/100)",
                    "clearance_px": "Hazard Clearance (px)",
                    "clearance_m": "Hazard Clearance (m)",
                    "safe_confidence": "Safe Conf (%)",
                }
            )
            st.dataframe(df_sites, width="stretch", hide_index=True)
        else:
            st.warning(
                "No touchdown site satisfies the selected footprint radius and confidence threshold. "
                "Reduce the footprint radius or confidence threshold, or select a flatter orbital region."
            )

    with right_panel:
        st.markdown("#### Terrain Composition Breakdown")
        breakdown_df = pd.DataFrame(
            {
                "Terrain Class": ["Safe Flat", "Crater Hazard", "Rough / Rocky"],
                "Coverage (%)": [
                    telem["safe_terrain_pct"],
                    telem["crater_hazard_pct"],
                    telem["rough_hazard_pct"],
                ],
            }
        ).set_index("Terrain Class")
        st.bar_chart(breakdown_df, color="#38bdf8", height=210)

    # Downloadable JSON Report
    report_payload = {
        "source_image": source_name,
        "image_dimensions_px": {"width": int(gray_img.shape[1]), "height": int(gray_img.shape[0])},
        "pixel_scale_m": PIXEL_SCALE_M,
        "parameters": {
            "confidence_threshold": conf_threshold,
            "footprint_radius_px": footprint_radius_px,
            "footprint_radius_m": radius_m,
        },
        "telemetry": telem,
        "top_ranked_landing_sites": safety["top_sites"],
    }
    st.download_button(
        label="⬇️ Download Segmentation & Landing Telemetry Report (JSON)",
        data=json.dumps(report_payload, indent=2),
        file_name="martian_landing_telemetry_report.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
