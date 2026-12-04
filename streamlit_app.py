import io
import time

import numpy as np
import streamlit as st
from PIL import Image

from inference import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    CLASS_NAMES,
    run_ensemble_inference,
    make_overlay,
)

st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 SurfaceGuard AI")
st.caption("Surface defect segmentation using an ensemble of two U-Net models.")

st.markdown(
    """
Upload an industrial surface image to view the predictions from:
- **SMP U-Net + ConvNeXtV2-Base**
- **SMP U-Net + ConvNeXt-Small**
- **Final ensemble** (logical OR of the two post-processed masks)
"""
)

uploaded_file = st.file_uploader(
    "Upload a surface image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.asarray(image)
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        st.stop()

    st.subheader("Input image")
    st.image(image_np, use_container_width=True)

    if image_np.shape[:2] != (INPUT_HEIGHT, INPUT_WIDTH):
        st.error(
            f"Expected image dimensions: {INPUT_WIDTH} × {INPUT_HEIGHT} "
            f"(width × height). Received: {image_np.shape[1]} × {image_np.shape[0]}. "
            "This demo does not resize images because resizing would change the "
            "competition inference pipeline."
        )
        st.stop()

    if st.button("Run defect detection", type="primary", use_container_width=True):
        progress = st.empty()
        start = time.perf_counter()

        try:
            progress.info("Running the two models sequentially on CPU. First run may take longer while checkpoints download.")
            results = run_ensemble_inference(image_np)
            elapsed = time.perf_counter() - start
            progress.empty()

            base_mask = results["base_mask"]
            small_mask = results["small_mask"]
            ensemble_mask = results["ensemble_mask"]

            st.success(f"Inference completed in {elapsed:.1f} seconds.")

            tabs = st.tabs(["Final ensemble", "ConvNeXtV2-Base", "ConvNeXt-Small", "Class masks"])

            with tabs[0]:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image_np, caption="Original image", use_container_width=True)
                with col2:
                    st.image(
                        make_overlay(image_np, ensemble_mask),
                        caption="Final ensemble overlay",
                        use_container_width=True,
                    )
                st.image(ensemble_mask.astype(np.uint8) * 255, caption="Final binary mask", use_container_width=True)

            with tabs[1]:
                st.image(make_overlay(image_np, base_mask), caption="ConvNeXtV2-Base overlay", use_container_width=True)
                st.image(base_mask.astype(np.uint8) * 255, caption="ConvNeXtV2-Base binary mask", use_container_width=True)

            with tabs[2]:
                st.image(make_overlay(image_np, small_mask), caption="ConvNeXt-Small overlay", use_container_width=True)
                st.image(small_mask.astype(np.uint8) * 255, caption="ConvNeXt-Small binary mask", use_container_width=True)

            with tabs[3]:
                for class_idx, class_name in enumerate(CLASS_NAMES):
                    # st.image(
                    #     ensemble_mask[class_idx].astype(np.uint8) * 255,
                    #     caption=f"{class_name} — final ensemble",
                    #     use_container_width=True,
                    # )
                    # Combine all class masks into one binary mask
                    ensemble_union = np.any(ensemble_mask, axis=0).astype(np.uint8) * 255
                    
                    st.image(
                        ensemble_union,
                        caption="Final binary mask (all classes)",
                        use_container_width=True
                    )

            st.caption(
                "The final ensemble applies each model's own class-specific "
                "probability threshold and minimum-area filter, then combines "
                "the binary masks with logical OR."
            )

        except Exception as exc:
            progress.empty()
            st.exception(exc)
            st.error(
                "Inference failed. Check that the W&B API key is configured in "
                "Streamlit Secrets and that both W&B artifacts are accessible."
            )

st.divider()
st.caption(
    "Research/demo application. Predictions are model outputs and should be "
    "reviewed by a qualified inspector before operational decisions."
)
