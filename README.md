# SurfaceGuard AI

Industrial surface defect segmentation demo using an ensemble of two SMP U-Net models:

1. U-Net + ConvNeXtV2-Base
2. U-Net + ConvNeXt-Small

The final mask is the logical OR of the two individually post-processed masks.

## Features

- Upload one RGB image.
- Run both trained models sequentially on CPU.
- Apply original + horizontal flip + vertical flip test-time augmentation.
- Apply model-specific class thresholds and minimum-area filtering.
- Display individual model masks and the final ensemble overlay.

## Input requirements

The uploaded image must be exactly **800 × 128 pixels** (width × height), matching the final Kaggle inference pipeline. The app intentionally does not resize images.

## Python version

Use **Python 3.11** for the initial deployment. The pinned PyTorch CPU wheels in `requirements.txt` are selected for that compatible runtime.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Set the W&B API key as an environment variable:

**PowerShell**
```powershell
$env:WANDB_API_KEY="your_wandb_api_key"
streamlit run streamlit_app.py
```

## Streamlit Community Cloud secrets

In the deployed app, open **App settings → Secrets** and add:

```toml
WANDB_API_KEY = "your_actual_wandb_api_key"
```

Do not commit the API key to GitHub.

## W&B artifacts

The application downloads these model artifacts:

- `24f2007032-dl-genai-project/24f2007032-t32026/smp-unet-convnextv2-base-model3:v2`
- `24f2007032-dl-genai-project/24f2007032-t32026/smp-unet-convnext-small-model3:v1`

The W&B account associated with the API key must have permission to access both artifacts.

## Important deployment note

The two models are loaded one at a time to reduce peak memory usage. This does **not** guarantee that the free hosting memory limit is sufficient. Test on the target host before treating the deployment as stable.

## Project disclaimer

This is an academic/research demonstration. Predictions should be reviewed by a qualified inspector before operational use.
