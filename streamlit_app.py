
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


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 SurfaceGuard AI")

st.caption(
    "Surface defect segmentation using an ensemble of two U-Net models."
)

st.markdown(
    """
Upload an industrial surface image to view predictions from:

- **SMP U-Net + ConvNeXtV2-Base**
- **SMP U-Net + ConvNeXt-Small**
- **Final ensemble** (logical OR of both post-processed masks)
"""
)


# --------------------------------------------------
# Image upload
# --------------------------------------------------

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

    # Validate input dimensions
    if image_np.shape[:2] != (INPUT_HEIGHT, INPUT_WIDTH):

        st.error(
            f"Expected image dimensions: {INPUT_WIDTH} × {INPUT_HEIGHT} "
            f"(width × height). Received: "
            f"{image_np.shape[1]} × {image_np.shape[0]}. "
            "This demo does not resize images because resizing would "
            "change the competition inference pipeline."
        )

        st.stop()


    # --------------------------------------------------
    # Run inference
    # --------------------------------------------------

    if st.button(
        "Run defect detection",
        type="primary",
        use_container_width=True,
    ):

        progress = st.empty()
        start = time.perf_counter()

        try:
            progress.info(
                "Running both models sequentially on CPU. "
                "The first run may take longer while checkpoints download."
            )

            results = run_ensemble_inference(image_np)

            elapsed = time.perf_counter() - start
            progress.empty()

            # Retrieve predictions
            base_mask = results["base_mask"]
            small_mask = results["small_mask"]
            ensemble_mask = results["ensemble_mask"]

            # Convert four-channel masks into displayable 2D masks
            base_union = (
                np.any(base_mask, axis=0).astype(np.uint8) * 255
            )

            small_union = (
                np.any(small_mask, axis=0).astype(np.uint8) * 255
            )

            ensemble_union = (
                np.any(ensemble_mask, axis=0).astype(np.uint8) * 255
            )

            st.success(
                f"Inference completed in {elapsed:.1f} seconds."
            )


            # --------------------------------------------------
            # Prediction tabs
            # --------------------------------------------------

            tabs = st.tabs(
                [
                    "Final ensemble",
                    "ConvNeXtV2-Base",
                    "ConvNeXt-Small",
                    "Class masks",
                ]
            )


            # --------------------------------------------------
            # Final ensemble
            # --------------------------------------------------

            with tabs[0]:

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        image_np,
                        caption="Original image",
                        use_container_width=True,
                    )

                with col2:
                    st.image(
                        make_overlay(image_np, ensemble_mask),
                        caption="Final ensemble overlay",
                        use_container_width=True,
                    )

                st.image(
                    ensemble_union,
                    caption="Final binary mask (all classes)",
                    use_container_width=True,
                )


            # --------------------------------------------------
            # ConvNeXtV2-Base
            # --------------------------------------------------

            with tabs[1]:

                st.image(
                    make_overlay(image_np, base_mask),
                    caption="ConvNeXtV2-Base overlay",
                    use_container_width=True,
                )

                st.image(
                    base_union,
                    caption="ConvNeXtV2-Base binary mask",
                    use_container_width=True,
                )


            # --------------------------------------------------
            # ConvNeXt-Small
            # --------------------------------------------------

            with tabs[2]:

                st.image(
                    make_overlay(image_np, small_mask),
                    caption="ConvNeXt-Small overlay",
                    use_container_width=True,
                )

                st.image(
                    small_union,
                    caption="ConvNeXt-Small binary mask",
                    use_container_width=True,
                )


            # --------------------------------------------------
            # Individual class masks
            # --------------------------------------------------

            with tabs[3]:

                for class_idx, class_name in enumerate(CLASS_NAMES):

                    class_mask = (
                        ensemble_mask[class_idx].astype(np.uint8) * 255
                    )

                    st.image(
                        class_mask,
                        caption=f"{class_name} - Final ensemble",
                        use_container_width=True,
                    )


            # --------------------------------------------------
            # Information
            # --------------------------------------------------

            st.caption(
                "The final ensemble applies each model's own "
                "class-specific probability threshold and minimum-area "
                "filter, then combines the binary masks using logical OR."
            )


        except Exception as exc:

            progress.empty()

            st.error("Something went wrong during prediction or visualization.")
            st.exception(exc)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Research/demo application. Predictions are model outputs and "
    "should be reviewed by a qualified inspector before operational decisions."
)
