import os
import gc
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import segmentation_models_pytorch as smp
import wandb


# ---------------------------------------------------------------------
# Exact inference configuration from the final Kaggle notebook
# ---------------------------------------------------------------------

INPUT_HEIGHT = 128
INPUT_WIDTH = 800
NUM_CLASSES = 4

CLASS_NAMES = [
    "defect_a",
    "defect_b",
    "defect_c",
    "defect_d",
]

BASE_ENCODER = "tu-convnextv2_base.fcmae_ft_in22k_in1k"
SMALL_ENCODER = "tu-convnext_small.fb_in22k_ft_in1k"

BASE_ARTIFACT = (
    "24f2007032-dl-genai-project/24f2007032-t32026/"
    "smp-unet-convnextv2-base-model3:v2"
)
SMALL_ARTIFACT = (
    "24f2007032-dl-genai-project/24f2007032-t32026/"
    "smp-unet-convnext-small-model3:v1"
)

# (probability threshold, minimum predicted pixel area), by output channel.
BASE_PARAMS = {
    0: (0.3, 100),
    1: (0.2, 100),
    2: (0.3, 100),
    3: (0.3, 200),
}
SMALL_PARAMS = {
    0: (0.3, 60),
    1: (0.3, 200),
    2: (0.3, 28),
    3: (0.3, 200),
}

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _get_wandb_api():
    api_key = None
    try:
        api_key = st.secrets.get("WANDB_API_KEY")
    except Exception:
        api_key = os.environ.get("WANDB_API_KEY")

    if not api_key:
        raise RuntimeError(
            "WANDB_API_KEY is missing. Add it under Streamlit app Settings → Secrets."
        )

    return wandb.Api(api_key=api_key)


@st.cache_resource(show_spinner=False)
def _download_artifact_checkpoint(artifact_name: str, api_key: str) -> str:
    """Download one W&B artifact and return its .pth checkpoint path."""
    api = wandb.Api(api_key=api_key)
    artifact = api.artifact(artifact_name, type="model")
    artifact_dir = Path(artifact.download())

    checkpoints = list(artifact_dir.rglob("*.pth"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No .pth checkpoint was found inside W&B artifact: {artifact_name}"
        )
    if len(checkpoints) > 1:
        # The Kaggle notebook selects the first .pth found recursively.
        checkpoints.sort()
    return str(checkpoints[0])


def _load_model(encoder_name: str, artifact_name: str):
    api_key = None
    try:
        api_key = st.secrets.get("WANDB_API_KEY")
    except Exception:
        api_key = os.environ.get("WANDB_API_KEY")

    if not api_key:
        raise RuntimeError("WANDB_API_KEY is not configured.")

    checkpoint_path = _download_artifact_checkpoint(artifact_name, api_key)

    model = smp.Unet(
        encoder_name=encoder_name,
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
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    checkpoint_epoch = checkpoint.get("epoch")
    checkpoint_score = checkpoint.get("competition_score")
    del checkpoint
    gc.collect()

    return model, checkpoint_epoch, checkpoint_score


def _prepare_image(image_rgb: np.ndarray) -> torch.Tensor:
    """Match the notebook's RGB -> [0,1] -> ImageNet normalization pipeline."""
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(image).unsqueeze(0)


@torch.inference_mode()
def _predict_probabilities_tta(model, image_tensor: torch.Tensor) -> np.ndarray:
    """Original + horizontal flip + vertical flip; average sigmoid probabilities."""
    image_tensor = image_tensor.to("cpu")

    prob1 = torch.sigmoid(model(image_tensor))

    horizontal = torch.flip(image_tensor, dims=[3])
    prob2 = torch.sigmoid(model(horizontal))
    prob2 = torch.flip(prob2, dims=[3])

    vertical = torch.flip(image_tensor, dims=[2])
    prob3 = torch.sigmoid(model(vertical))
    prob3 = torch.flip(prob3, dims=[2])

    probabilities = (prob1 + prob2 + prob3) / 3.0
    return probabilities[0].float().cpu().numpy()


def _postprocess(probabilities: np.ndarray, class_params: dict) -> np.ndarray:
    """Apply each class threshold and minimum-area filter exactly as notebook."""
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



def _run_one_model(
    image_tensor: torch.Tensor,
    encoder_name: str,
    artifact_name: str,
    class_params: dict,
):
    model = None

    try:
        model, epoch, score = _load_model(
            encoder_name,
            artifact_name,
        )

        probabilities = _predict_probabilities_tta(
            model,
            image_tensor,
        )

        masks = _postprocess(
            probabilities,
            class_params,
        )

        return masks, probabilities, epoch, score

    finally:
        if model is not None:
            del model

        gc.collect()




def run_ensemble_inference(image_rgb: np.ndarray) -> dict:
    """
    Run Base, release it, then run Small.
    Preserve probability maps for dashboard statistics.
    """

    if image_rgb.shape != (INPUT_HEIGHT, INPUT_WIDTH, 3):
        raise ValueError(
            f"Expected RGB image shape "
            f"{(INPUT_HEIGHT, INPUT_WIDTH, 3)}, "
            f"received {image_rgb.shape}."
        )

    torch.set_num_threads(
        max(1, min(4, os.cpu_count() or 1))
    )

    image_tensor = _prepare_image(image_rgb)

    # Model 1: ConvNeXtV2-Base
    base_mask, base_probabilities, base_epoch, base_score = (
        _run_one_model(
            image_tensor,
            BASE_ENCODER,
            BASE_ARTIFACT,
            BASE_PARAMS,
        )
    )

    # Model 2: ConvNeXt-Small
    small_mask, small_probabilities, small_epoch, small_score = (
        _run_one_model(
            image_tensor,
            SMALL_ENCODER,
            SMALL_ARTIFACT,
            SMALL_PARAMS,
        )
    )

    # Logical OR ensemble
    ensemble_mask = np.logical_or(
        base_mask,
        small_mask,
    )

    return {
        "base_mask": base_mask,
        "small_mask": small_mask,
        "ensemble_mask": ensemble_mask,

        "base_probabilities": base_probabilities,
        "small_probabilities": small_probabilities,

        "metadata": {
            "base_epoch": base_epoch,
            "base_validation_score": base_score,
            "small_epoch": small_epoch,
            "small_validation_score": small_score,
        },
    }



def make_overlay(image_rgb: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Create a readable class-coloured overlay for display."""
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

    return np.clip(overlay, 0, 255).astype(np.uint8)
