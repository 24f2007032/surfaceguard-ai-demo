import csv
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from inference import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    CLASS_NAMES,
    SMALL_PARAMS,
    SMALL_ENCODER,
    run_inference,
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

st.title("🔎 SurfaceGuard AI")
st.caption(
    "Industrial Steel Surface Defect Segmentation | "
    "U-Net with ConvNeXt-Small"
)
st.divider()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def create_summary_csv(summary: list[dict]) -> str:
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


def calculate_summary(results: dict) -> list[dict]:
    predicted_mask = results["prediction_mask"]
    probabilities = results["small_probabilities"]
    total_pixels = INPUT_HEIGHT * INPUT_WIDTH
    summary = []

    for idx, class_name in enumerate(CLASS_NAMES):
        class_mask = predicted_mask[idx]
        pixel_count = int(class_mask.sum())
        area_percentage = (pixel_count / total_pixels) * 100
        threshold, min_area = SMALL_PARAMS[idx]

        summary.append({
            "Defect Type": class_name,
            "Detected": "Yes" if pixel_count > 0 else "No",
            "Pixels": pixel_count,
            "Area (%)": round(area_percentage, 3),
            "Max Probability": round(
                float(probabilities[idx].max()), 4
            ),
            "Threshold": threshold,
            "Minimum Area": min_area,
        })

    return summary


def calculate_mask_comparison(
    ground_truth: np.ndarray,
    predicted_mask: np.ndarray,
) -> list[dict]:
    comparison = []

    for idx, class_name in enumerate(CLASS_NAMES):
        gt = ground_truth[idx]
        pred = predicted_mask[idx]
        intersection = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()
        gt_pixels = int(gt.sum())
        pred_pixels = int(pred.sum())
        dice_denominator = gt_pixels + pred_pixels

        dice = (
            (2 * intersection) / dice_denominator
            if dice_denominator > 0
            else 1.0
        )
        iou = intersection / union if union > 0 else 1.0

        comparison.append({
            "Defect Type": class_name,
            "GT Pixels": gt_pixels,
            "Predicted Pixels": pred_pixels,
            "IoU": round(float(iou), 4),
            "Dice": round(float(dice), 4),
        })

    return comparison


# ============================================================
# IMAGE UPLOAD AND INFERENCE
# ============================================================

st.header("🧪 Inspect a Steel Surface")

uploaded_file = st.file_uploader(
    "Upload steel surface image",
    type=["jpg", "jpeg", "png"],
    key="uploaded_image",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.asarray(image)
    except Exception as exc:
        st.error(f"Unable to read image: {exc}")
        st.stop()

    if image_np.shape[:2] != (INPUT_HEIGHT, INPUT_WIDTH):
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

    if st.button(
        "Run defect detection",
        type="primary",
        use_container_width=True,
        key="run_upload_inference",
    ):
        progress = st.empty()
        start_time = time.perf_counter()

        try:
            progress.info("Running ConvNeXt-Small on CPU...")
            results = run_inference(image_np)
            inference_time = time.perf_counter() - start_time
            progress.empty()

            predicted_mask = results["prediction_mask"]
            summary = calculate_summary(results)
            overlay = make_overlay(image_np, predicted_mask)

            st.session_state["upload_prediction"] = {
                "image": image_np,
                "results": results,
                "summary": summary,
                "overlay": overlay,
                "inference_time": inference_time,
            }

            st.success(
                f"Inference completed in {inference_time:.2f} seconds."
            )

        except Exception as exc:
            progress.empty()
            st.error("Prediction failed.")
            st.exception(exc)

    saved_prediction = st.session_state.get("upload_prediction")

    if (
        saved_prediction is not None
        and np.array_equal(saved_prediction["image"], image_np)
    ):
        results = saved_prediction["results"]
        summary = saved_prediction["summary"]
        overlay = saved_prediction["overlay"]
        inference_time = saved_prediction["inference_time"]
        predicted_mask = results["prediction_mask"]

        detected_classes = sum(
            row["Detected"] == "Yes" for row in summary
        )
        defective_pixels = int(np.any(predicted_mask, axis=0).sum())
        total_pixels = INPUT_HEIGHT * INPUT_WIDTH
        defective_area = (defective_pixels / total_pixels) * 100

        st.divider()
        st.subheader("Inspection Summary")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Defect Types",
            f"{detected_classes} / {len(CLASS_NAMES)}",
        )
        col2.metric("Defective Area", f"{defective_area:.2f}%")
        col3.metric("Inference Time", f"{inference_time:.2f} s")
        col4.metric("Image Size", f"{INPUT_WIDTH} × {INPUT_HEIGHT}")

        st.divider()
        st.subheader("Prediction Results")

        tabs = st.tabs(["Prediction", "Individual Class Masks"])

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
                    caption="ConvNeXt-Small Prediction Overlay",
                    use_container_width=True,
                )

            prediction_union = (
                np.any(predicted_mask, axis=0).astype(np.uint8) * 255
            )
            st.image(
                prediction_union,
                caption="Final Binary Prediction Mask",
                use_container_width=True,
            )

        with tabs[1]:
            class_columns = st.columns(2)
            for idx, class_name in enumerate(CLASS_NAMES):
                class_mask = (
                    predicted_mask[idx].astype(np.uint8) * 255
                )
                with class_columns[idx % 2]:
                    st.image(
                        class_mask,
                        caption=f"{class_name} - Prediction",
                        use_container_width=True,
                    )

        st.divider()
        st.subheader("Per-Class Summary")
        st.dataframe(
            pd.DataFrame(summary),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Maximum probability is reported for each class. "
            "Class-specific thresholds and minimum-area filters "
            "are applied to the Small model predictions."
        )

        st.divider()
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

        metadata = results.get("metadata", {})
        with st.expander("Model Information"):
            st.write("**Architecture:** U-Net + ConvNeXt-Small")
            st.write(f"Encoder: {SMALL_ENCODER}")
            st.write(
                f"Checkpoint epoch: {metadata.get('small_epoch')}"
            )
            st.write(
                "Validation score: "
                f"{metadata.get('small_validation_score')}"
            )

        with st.expander("Inference Configuration"):
            st.write(
                f"Input dimensions: {INPUT_WIDTH} × {INPUT_HEIGHT}"
            )
            st.write("Preprocessing: RGB + ImageNet normalization")
            st.write(
                "TTA: Original + Horizontal Flip + Vertical Flip"
            )
            st.write(
                "Post-processing: Class-specific thresholds "
                "and minimum areas"
            )
            st.write("Model: ConvNeXt-Small only")


# ============================================================
# SAMPLE GALLERY
# ============================================================

st.divider()
st.header("🖼️ Explore Sample Gallery")
st.caption(
    "Explore representative dataset images and compare "
    "ground-truth annotations with SurfaceGuard AI predictions."
)

GALLERY_DIR = Path("gallery_samples")
GALLERY_IMAGE_DIR = GALLERY_DIR / "images"
GALLERY_MASK_DIR = GALLERY_DIR / "masks"
MANIFEST_PATH = GALLERY_DIR / "manifest.csv"


@st.cache_data
def load_gallery_manifest(manifest_path: str) -> pd.DataFrame:
    return pd.read_csv(manifest_path)


if not MANIFEST_PATH.exists():
    st.error("Gallery manifest not found.")
else:
    gallery_df = load_gallery_manifest(str(MANIFEST_PATH))

    categories = ["All"] + sorted(
        gallery_df["category"].dropna().unique().tolist()
    )
    selected_category = st.selectbox(
        "Filter samples by category",
        categories,
        key="gallery_category",
    )

    filtered_df = gallery_df.copy()
    if selected_category != "All":
        filtered_df = filtered_df[
            filtered_df["category"] == selected_category
        ]

    if filtered_df.empty:
        st.warning("No samples available in this category.")
    else:
        sample_options = filtered_df["filename"].tolist()
        selected_filename = st.selectbox(
            "Choose a sample image",
            sample_options,
            format_func=lambda filename: (
                filtered_df.loc[
                    filtered_df["filename"] == filename,
                    "category",
                ].iloc[0] + f" ({filename})"
            ),
            key="gallery_sample",
        )

        sample = filtered_df[
            filtered_df["filename"] == selected_filename
        ].iloc[0]

        image_path = GALLERY_IMAGE_DIR / sample["filename"]
        mask_path = GALLERY_MASK_DIR / sample["mask_filename"]

        if not image_path.exists() or not mask_path.exists():
            st.error("Sample image or ground-truth mask is missing.")
        else:
            try:
                sample_image = np.asarray(
                    Image.open(image_path).convert("RGB")
                )
                ground_truth = np.load(mask_path).astype(bool)
            except Exception as exc:
                st.error(f"Unable to load gallery sample: {exc}")
                sample_image = None
                ground_truth = None

            if sample_image is not None and ground_truth is not None:
                expected_mask_shape = (
                    len(CLASS_NAMES),
                    INPUT_HEIGHT,
                    INPUT_WIDTH,
                )

                if ground_truth.shape != expected_mask_shape:
                    st.error(
                        "Unexpected ground-truth mask shape: "
                        f"{ground_truth.shape}"
                    )
                elif sample_image.shape[:2] != (
                    INPUT_HEIGHT,
                    INPUT_WIDTH,
                ):
                    st.error("Sample image has an unexpected size.")
                else:
                    st.markdown(
                        f"**Selected sample:** {sample['category']}"
                    )
                    st.image(
                        sample_image,
                        caption="Original Sample Image",
                        use_container_width=True,
                    )

                    if st.button(
                        "Run SurfaceGuard AI",
                        type="primary",
                        use_container_width=True,
                        key="run_gallery_inference",
                    ):
                        try:
                            with st.spinner("Running ConvNeXt-Small..."):
                                gallery_results = run_inference(sample_image)

                            predicted_mask = (
                                gallery_results["prediction_mask"].astype(bool)
                            )
                            ground_truth_overlay = make_overlay(
                                sample_image,
                                ground_truth,
                            )
                            prediction_overlay = make_overlay(
                                sample_image,
                                predicted_mask,
                            )
                            comparison = calculate_mask_comparison(
                                ground_truth,
                                predicted_mask,
                            )

                            st.session_state["gallery_prediction"] = {
                                "filename": selected_filename,
                                "ground_truth_overlay": ground_truth_overlay,
                                "prediction_overlay": prediction_overlay,
                                "comparison": comparison,
                            }
                            st.success("Sample inference completed!")

                        except Exception as exc:
                            st.error("Gallery inference failed.")
                            st.exception(exc)

                    gallery_result = st.session_state.get(
                        "gallery_prediction"
                    )

                    if (
                        gallery_result is not None
                        and gallery_result["filename"] == selected_filename
                    ):
                        ground_truth_overlay = gallery_result[
                            "ground_truth_overlay"
                        ]
                        prediction_overlay = gallery_result[
                            "prediction_overlay"
                        ]
                        comparison = gallery_result["comparison"]

                        st.divider()
                        st.subheader("Ground Truth vs Prediction")

                        tab1, tab2, tab3 = st.tabs([
                            "Ground Truth",
                            "AI Prediction",
                            "Comparison",
                        ])

                        with tab1:
                            st.image(
                                ground_truth_overlay,
                                caption="Dataset Ground-Truth Overlay",
                                use_container_width=True,
                            )

                        with tab2:
                            st.image(
                                prediction_overlay,
                                caption=(
                                    "SurfaceGuard AI ConvNeXt-Small "
                                    "Prediction"
                                ),
                                use_container_width=True,
                            )

                        with tab3:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.image(
                                    ground_truth_overlay,
                                    caption="Ground Truth",
                                    use_container_width=True,
                                )
                            with col2:
                                st.image(
                                    prediction_overlay,
                                    caption="Prediction",
                                    use_container_width=True,
                                )

                        st.subheader("Per-Class Comparison")
                        st.dataframe(
                            pd.DataFrame(comparison),
                            use_container_width=True,
                            hide_index=True,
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
