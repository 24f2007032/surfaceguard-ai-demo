
import os
import gc
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import segmentation_models_pytorch as smp
import wandb


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_HEIGHT = 128
INPUT_WIDTH = 800
NUM_CLASSES = 4

CLASS_NAMES = [
    "defect_a",
    "defect_b",
    "defect_c",
    "defect_d",
]

SMALL_ENCODER = "tu-convnext_small.fb_in22k_ft_in1k"

SMALL_ARTIFACT = (
    "24f2007032-dl-genai-project/24f2007032-t32026/"
    "smp-unet-convnext-small-model3:v1"
)

# (probability threshold, minimum predicted pixel area)
SMALL_PARAMS = {
    0: (0.3, 60),
    1: (0.3, 200),
    2: (0.3, 28),
    3: (0.3, 200),
}

IMAGENET_MEAN = np.asarray(
    [0.485, 0.456, 0.406], dtype=np.float32
)

IMAGENET_STD = np.asarray(
    [0.229, 0.224, 0.225], dtype=np.float32
)

# Protect CPU inference when multiple sessions use the app.
INFERENCE_LOCK = threading.Lock()


# ============================================================
# MODEL LOADING
# ============================================================

def _get_wandb_api_key():
    try:
        api_key = st.secrets.get("WANDB_API_KEY")
    except Exception:
        api_key = os.environ.get("WANDB_API_KEY")

    if not api_key:
        raise RuntimeError(
            "WANDB_API_KEY is missing. Add it under "
            "Streamlit app Settings → Secrets."
        )

    return api_key


@st.cache_resource(show_spinner=False)
def _download_small_checkpoint(api_key: str) -> str:
    """Download and cache the Small model checkpoint."""

    api = wandb.Api(api_key=api_key)

    artifact = api.artifact(
        SMALL_ARTIFACT,
        type="model",
    )

    artifact_dir = Path(artifact.download())

    checkpoints = sorted(
        artifact_dir.rglob("*.pth")
    )

    if not checkpoints:
        raise FileNotFoundError(
            f"No .pth checkpoint found in {SMALL_ARTIFACT}"
        )

    return str(checkpoints[0])


@st.cache_resource(show_spinner=False)
def load_small_model():
    """
    Load the Small model once and share it across Streamlit sessions.
    """

    api_key = _get_wandb_api_key()

    checkpoint_path = _download_small_checkpoint(api_key)

    model = smp.Unet(
        encoder_name=SMALL_ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    checkpoint_epoch = checkpoint.get("epoch")
    checkpoint_score = checkpoint.get("competition_score")

    del checkpoint
    gc.collect()

    model.eval()

    return model, checkpoint_epoch, checkpoint_score


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def _prepare_image(image_rgb: np.ndarray) -> torch.Tensor:
    """RGB -> [0,1] -> ImageNet normalization."""

    image = image_rgb.astype(np.float32) / 255.0

    image = (
        image - IMAGENET_MEAN
    ) / IMAGENET_STD

    image = np.ascontiguousarray(
        image.transpose(2, 0, 1)
    )

    return torch.from_numpy(image).unsqueeze(0)


# ============================================================
# TEST-TIME AUGMENTATION
# ============================================================

@torch.inference_mode()
def _predict_probabilities_tta(
    model,
    image_tensor: torch.Tensor,
) -> np.ndarray:
    """
    Original + horizontal flip + vertical flip.
    Average the three sigmoid probability maps.
    """

    image_tensor = image_tensor.to("cpu")

    # Original image
    prob1 = torch.sigmoid(
        model(image_tensor)
    )

    # Horizontal flip
    horizontal = torch.flip(
        image_tensor,
        dims=[3],
    )

    prob2 = torch.sigmoid(
        model(horizontal)
    )

    prob2 = torch.flip(
        prob2,
        dims=[3],
    )

    # Vertical flip
    vertical = torch.flip(
        image_tensor,
        dims=[2],
    )

    prob3 = torch.sigmoid(
        model(vertical)
    )

    prob3 = torch.flip(
        prob3,
        dims=[2],
    )

    probabilities = (
        prob1 + prob2 + prob3
    ) / 3.0

    return probabilities[0].float().cpu().numpy()


# ============================================================
# POSTPROCESSING
# ============================================================

def _postprocess(
    probabilities: np.ndarray,
    class_params: dict,
) -> np.ndarray:

    masks = np.zeros(
        (NUM_CLASSES, INPUT_HEIGHT, INPUT_WIDTH),
        dtype=bool,
    )

    for class_idx, (threshold, min_area) in class_params.items():

        mask = probabilities[class_idx] >= threshold

        if int(mask.sum()) < min_area:
            mask[:] = False

        masks[class_idx] = mask

    return masks


# ============================================================
# MAIN INFERENCE
# ============================================================

def run_inference(image_rgb: np.ndarray) -> dict:
    """
    Run Small-only inference.

    The model is loaded once and shared across sessions.
    CPU inference is serialized using a global lock.
    """

    if image_rgb.shape != (
        INPUT_HEIGHT,
        INPUT_WIDTH,
        3,
    ):
        raise ValueError(
            f"Expected RGB image shape "
            f"{(INPUT_HEIGHT, INPUT_WIDTH, 3)}, "
            f"received {image_rgb.shape}."
        )

    torch.set_num_threads(
        max(1, min(4, os.cpu_count() or 1))
    )

    image_tensor = _prepare_image(image_rgb)

    with INFERENCE_LOCK:

        model, epoch, score = load_small_model()

        probabilities = _predict_probabilities_tta(
            model,
            image_tensor,
        )

        predicted_mask = _postprocess(
            probabilities,
            SMALL_PARAMS,
        )

    return {
        "prediction_mask": predicted_mask,
        "small_mask": predicted_mask,
        "small_probabilities": probabilities,
        "metadata": {
            "small_epoch": epoch,
            "small_validation_score": score,
        },
    }


# ============================================================
# VISUALIZATION
# ============================================================

def make_overlay(
    image_rgb: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:

    overlay = image_rgb.copy().astype(np.float32)

    class_colors = np.asarray(
        [
            [255, 70, 70],
            [70, 220, 90],
            [70, 140, 255],
            [255, 210, 60],
        ],
        dtype=np.float32,
    )

    alpha = 0.48

    for class_idx in range(NUM_CLASSES):

        region = masks[class_idx]

        if region.any():

            overlay[region] = (
                (1.0 - alpha) * overlay[region]
                + alpha * class_colors[class_idx]
            )

    return np.clip(
        overlay, 0, 255
    ).astype(np.uint8)
