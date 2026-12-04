
import csv
import io
import time
import pandas as pd
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from inference import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    CLASS_NAMES,
    BASE_PARAMS,
    SMALL_PARAMS,
    run_ensemble_inference,
    make_overlay,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="🔎",
    layout="wide",
)

st.write("DEBUG: Streamlit application started")
st.write("PyTorch:", __import__("torch").__version__)
st.write("Gallery exists:", Path("gallery_samples").exists())
st.write(
    "Manifest exists:",
    Path("gallery_samples/manifest.csv").exists()
)

st.title("🔎 SurfaceGuard AI")

st.caption(
    "Industrial Steel Surface Defect Segmentation | "
    "Ensemble of ConvNeXtV2-Base and ConvNeXt-Small"
)

st.divider()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_png_bytes(image):
    buffer = io.BytesIO()

    Image.fromarray(image).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def create_summary_csv(summary):
    buffer = io.StringIO()

    if not summary:
        return ""

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(summary[0].keys()),
    )

    writer.writeheader()
    writer.writerows(summary)

    return buffer.getvalue()


def calculate_summary(results):
    ensemble_mask = results["ensemble_mask"]

    base_probabilities = results["base_probabilities"]
    small_probabilities = results["small_probabilities"]

    total_pixels = INPUT_HEIGHT * INPUT_WIDTH

    summary = []

    for idx, class_name in enumerate(CLASS_NAMES):

        class_mask = ensemble_mask[idx]

        pixel_count = int(class_mask.sum())

        area_percentage = (
            pixel_count / total_pixels
        ) * 100

        base_max_probability = float(
            base_probabilities[idx].max()
        )

        small_max_probability = float(
            small_probabilities[idx].max()
        )

        base_threshold, base_min_area = BASE_PARAMS[idx]
        small_threshold, small_min_area = SMALL_PARAMS[idx]

        summary.append({
            "Defect Type": class_name,
            "Detected": "Yes" if pixel_count > 0 else "No",
            "Pixels": pixel_count,
            "Area (%)": round(area_percentage, 3),
            "Max Prob (Base)": round(base_max_probability, 4),
            "Max Prob (Small)": round(small_max_probability, 4),
            "Base Thr / Min Area": (
                f"{base_threshold} / {base_min_area}"
            ),
            "Small Thr / Min Area": (
                f"{small_threshold} / {small_min_area}"
            ),
        })

    return summary


# ============================================================
# IMAGE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload steel surface image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.asarray(image)

    except Exception as exc:
        st.error(f"Unable to read image: {exc}")
        st.stop()

    if image_np.shape[:2] != (
        INPUT_HEIGHT,
        INPUT_WIDTH,
    ):
        st.error(
            f"Expected image size: {INPUT_WIDTH} × {INPUT_HEIGHT}. "
            f"Received: {image_np.shape[1]} × {image_np.shape[0]}. "
            "Automatic resizing is disabled to preserve the "
            "competition inference pipeline."
        )
        st.stop()

    st.subheader("Input image")

    st.image(
        image_np,
        caption="Uploaded steel surface image",
        use_container_width=True,
    )

    # ========================================================
    # RUN INFERENCE
    # ========================================================

    if st.button(
        "Run defect detection",
        type="primary",
        use_container_width=True,
    ):

        progress = st.empty()
        start_time = time.perf_counter()

        try:
            progress.info(
                "Running ConvNeXtV2-Base and ConvNeXt-Small on CPU..."
            )

            results = run_ensemble_inference(image_np)

            inference_time = (
                time.perf_counter() - start_time
            )

            progress.empty()

            ensemble_mask = results["ensemble_mask"]

            # =================================================
            # SUMMARY CALCULATIONS
            # =================================================

            summary = calculate_summary(results)

            detected_classes = sum(
                row["Detected"] == "Yes"
                for row in summary
            )

            # Union across classes: avoids double-counting
            # overlapping defect pixels.
            defective_pixels = int(
                np.any(ensemble_mask, axis=0).sum()
            )

            total_pixels = INPUT_HEIGHT * INPUT_WIDTH

            defective_area = (
                defective_pixels / total_pixels
            ) * 100

            overlay = make_overlay(
                image_np,
                ensemble_mask,
            )

            # =================================================
            # SUCCESS
            # =================================================

            st.success(
                f"Inference completed in {inference_time:.2f} seconds."
            )

            st.divider()

            # =================================================
            # DASHBOARD METRICS
            # =================================================

            st.subheader("Inspection Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Defect Types",
                f"{detected_classes} / {len(CLASS_NAMES)}",
            )

            col2.metric(
                "Defective Area",
                f"{defective_area:.2f}%",
            )

            col3.metric(
                "Inference Time",
                f"{inference_time:.2f} s",
            )

            col4.metric(
                "Image Size",
                f"{INPUT_WIDTH} × {INPUT_HEIGHT}",
            )

            st.divider()

            # =================================================
            # PREDICTION TABS
            # =================================================

            tabs = st.tabs([
                "Final Ensemble",
                "ConvNeXtV2-Base",
                "ConvNeXt-Small",
                "Class Masks",
            ])

            # -------------------------------------------------
            # FINAL ENSEMBLE
            # -------------------------------------------------

            with tabs[0]:

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        image_np,
                        caption="Original Image",
                        use_container_width=True,
                    )

                with col2:
                    st.image(
                        overlay,
                        caption="Final Ensemble Overlay",
                        use_container_width=True,
                    )

                ensemble_union = (
                    np.any(ensemble_mask, axis=0)
                    .astype(np.uint8) * 255
                )

                st.image(
                    ensemble_union,
                    caption="Final Binary Mask",
                    use_container_width=True,
                )

            # -------------------------------------------------
            # BASE MODEL
            # -------------------------------------------------

            with tabs[1]:

                base_mask = results["base_mask"]

                base_union = (
                    np.any(base_mask, axis=0)
                    .astype(np.uint8) * 255
                )

                st.image(
                    make_overlay(image_np, base_mask),
                    caption="ConvNeXtV2-Base Overlay",
                    use_container_width=True,
                )

                st.image(
                    base_union,
                    caption="ConvNeXtV2-Base Binary Mask",
                    use_container_width=True,
                )

            # -------------------------------------------------
            # SMALL MODEL
            # -------------------------------------------------

            with tabs[2]:

                small_mask = results["small_mask"]

                small_union = (
                    np.any(small_mask, axis=0)
                    .astype(np.uint8) * 255
                )

                st.image(
                    make_overlay(image_np, small_mask),
                    caption="ConvNeXt-Small Overlay",
                    use_container_width=True,
                )

                st.image(
                    small_union,
                    caption="ConvNeXt-Small Binary Mask",
                    use_container_width=True,
                )

            # -------------------------------------------------
            # INDIVIDUAL CLASS MASKS
            # -------------------------------------------------

            with tabs[3]:

                for idx, class_name in enumerate(CLASS_NAMES):

                    class_mask = (
                        ensemble_mask[idx]
                        .astype(np.uint8) * 255
                    )

                    st.image(
                        class_mask,
                        caption=f"{class_name} - Final Ensemble",
                        use_container_width=True,
                    )

            st.divider()

            # =================================================
            # PER-CLASS SUMMARY
            # =================================================

            st.subheader("Per-Class Summary")

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Maximum probabilities are reported separately "
                "for each model. Thresholds and minimum areas are "
                "model-specific."
            )

            st.divider()

            # =================================================
            # DOWNLOADS
            # =================================================

            st.subheader("Export Results")

            col1, col2 = st.columns(2)

            with col1:
                st.download_button(
                    "Download Overlay (PNG)",
                    data=create_png_bytes(overlay),
                    file_name="surfaceguard_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with col2:
                st.download_button(
                    "Download Prediction Summary (CSV)",
                    data=create_summary_csv(summary),
                    file_name="surfaceguard_prediction_summary.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            # =================================================
            # MODEL METADATA
            # =================================================

            metadata = results.get("metadata", {})

            with st.expander("Model Information"):

                st.write("**ConvNeXtV2-Base**")
                st.write(
                    f"Checkpoint epoch: {metadata.get('base_epoch')}"
                )
                st.write(
                    f"Validation score: "
                    f"{metadata.get('base_validation_score')}"
                )

                st.divider()

                st.write("**ConvNeXt-Small**")
                st.write(
                    f"Checkpoint epoch: {metadata.get('small_epoch')}"
                )
                st.write(
                    f"Validation score: "
                    f"{metadata.get('small_validation_score')}"
                )

            # =================================================
            # INFERENCE DETAILS
            # =================================================

            with st.expander("Inference Configuration"):

                st.write(f"Input dimensions: {INPUT_WIDTH} × {INPUT_HEIGHT}")
                st.write("Preprocessing: RGB + ImageNet normalization")
                st.write("TTA: Original + Horizontal Flip + Vertical Flip")
                st.write("Post-processing: Class-specific thresholds and minimum areas")
                st.write("Ensemble: Logical OR")

        except Exception as exc:

            progress.empty()

            st.error(
                "Prediction or dashboard generation failed."
            )

            st.exception(exc)


# ============================================================
# SAMPLE GALLERY
# ============================================================

st.divider()
st.header("🖼️ Explore Sample Gallery")

st.caption(
    "Explore representative dataset images and compare "
    "ground-truth annotations with SurfaceGuard AI predictions."
)

# ------------------------------------------------------------
# Gallery paths and manifest
# ------------------------------------------------------------

GALLERY_DIR = Path("gallery_samples")
GALLERY_IMAGE_DIR = GALLERY_DIR / "images"
GALLERY_MASK_DIR = GALLERY_DIR / "masks"
MANIFEST_PATH = GALLERY_DIR / "manifest.csv"


@st.cache_data
def load_gallery_manifest():
    return pd.read_csv(MANIFEST_PATH)


if not MANIFEST_PATH.exists():
    st.error("Gallery manifest not found.")
else:
    gallery_df = load_gallery_manifest()

    # --------------------------------------------------------
    # Category filter
    # --------------------------------------------------------

    categories = ["All"] + sorted(
        gallery_df["category"].dropna().unique().tolist()
    )

    selected_category = st.selectbox(
        "Filter samples by category",
        categories,
        key="gallery_category"
    )

    filtered_df = gallery_df.copy()

    if selected_category != "All":
        filtered_df = filtered_df[
            filtered_df["category"] == selected_category
        ]

    if filtered_df.empty:
        st.warning("No samples available in this category.")

    else:
        # ----------------------------------------------------
        # Sample selection
        # ----------------------------------------------------

        sample_options = filtered_df["filename"].tolist()

        selected_filename = st.selectbox(
            "Choose a sample image",
            sample_options,
            format_func=lambda filename: (
                filtered_df.loc[
                    filtered_df["filename"] == filename,
                    "category"
                ].iloc[0]
                + f" ({filename})"
            ),
            key="gallery_sample"
        )

        sample = filtered_df[
            filtered_df["filename"] == selected_filename
        ].iloc[0]

        image_path = GALLERY_IMAGE_DIR / sample["filename"]
        mask_path = GALLERY_MASK_DIR / sample["mask_filename"]

        # ----------------------------------------------------
        # Load image and ground-truth mask
        # ----------------------------------------------------

        if not image_path.exists() or not mask_path.exists():
            st.error("Sample image or ground-truth mask is missing.")

        else:
            sample_image = np.asarray(
                Image.open(image_path).convert("RGB")
            )

            ground_truth = np.load(mask_path).astype(bool)

            if ground_truth.shape != (
                len(CLASS_NAMES),
                INPUT_HEIGHT,
                INPUT_WIDTH
            ):
                st.error(
                    f"Unexpected ground-truth mask shape: "
                    f"{ground_truth.shape}"
                )
                st.stop()

            if sample_image.shape[:2] != (
                INPUT_HEIGHT,
                INPUT_WIDTH
            ):
                st.error("Sample image has an unexpected size.")
                st.stop()

            st.markdown(f"**Selected sample:** {sample['category']}")

            st.image(
                sample_image,
                caption="Original Sample Image",
                use_container_width=True
            )

            # ------------------------------------------------
            # Run ensemble inference
            # ------------------------------------------------

            if st.button(
                "Run SurfaceGuard AI",
                type="primary",
                use_container_width=True,
                key="run_gallery_inference"
            ):

                with st.spinner(
                    "Running ConvNeXtV2-Base and ConvNeXt-Small..."
                ):
                    gallery_results = run_ensemble_inference(
                        sample_image
                    )

                predicted_mask = gallery_results["ensemble_mask"].astype(bool)

                # ------------------------------------------------
                # Ground truth and prediction overlays
                # ------------------------------------------------

                ground_truth_overlay = make_overlay(
                    sample_image,
                    ground_truth
                )

                prediction_overlay = make_overlay(
                    sample_image,
                    predicted_mask
                )

                # ------------------------------------------------
                # Comparison metrics
                # ------------------------------------------------

                comparison = []

                for idx, class_name in enumerate(CLASS_NAMES):

                    gt = ground_truth[idx]
                    pred = predicted_mask[idx]

                    intersection = np.logical_and(gt, pred).sum()
                    union = np.logical_or(gt, pred).sum()

                    dice = (
                        (2 * intersection) /
                        (gt.sum() + pred.sum())
                        if (gt.sum() + pred.sum()) > 0
                        else 1.0
                    )

                    iou = (
                        intersection / union
                        if union > 0
                        else 1.0
                    )

                    comparison.append({
                        "Defect Type": class_name,
                        "GT Pixels": int(gt.sum()),
                        "Predicted Pixels": int(pred.sum()),
                        "IoU": round(float(iou), 4),
                        "Dice": round(float(dice), 4)
                    })

                # ------------------------------------------------
                # Results
                # ------------------------------------------------

                st.success("Sample inference completed!")

                st.divider()
                st.subheader("Ground Truth vs Prediction")

                tab1, tab2, tab3 = st.tabs([
                    "Ground Truth",
                    "AI Prediction",
                    "Comparison"
                ])

                with tab1:
                    st.image(
                        ground_truth_overlay,
                        caption="Dataset Ground-Truth Overlay",
                        use_container_width=True
                    )

                with tab2:
                    st.image(
                        prediction_overlay,
                        caption="SurfaceGuard AI Ensemble Prediction",
                        use_container_width=True
                    )

                with tab3:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            ground_truth_overlay,
                            caption="Ground Truth",
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            prediction_overlay,
                            caption="Prediction",
                            use_container_width=True
                        )

                st.subheader("Per-Class Comparison")

                st.dataframe(
                    pd.DataFrame(comparison),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "IoU and Dice are calculated against dataset "
                    "annotations for demonstration samples. "
                    "They are not validation-set performance metrics."
                )



# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "SurfaceGuard AI | Research and demonstration application. "
    "Predictions should be reviewed by a qualified inspector "
    "before operational decisions."
)
