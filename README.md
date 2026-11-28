# BSD3513 Lab Report 5 – CPU-Based Image Classification (PyTorch + Streamlit)

A minimal computer-vision web app that classifies an uploaded image into one of the
1,000 ImageNet classes using a pretrained **ResNet-18**, running on **CPU only**.

**Live app:** <https://labreport-5-sd24037.streamlit.app/>

## Features
- Choose how to provide an image with a segmented control: **upload a file, paste a screenshot from the clipboard, or use the camera**
- Wide two-column layout: input image on the left; Top-1 prediction, confidence level and Top-5 probability bars on the right
- Fixed, more accurate configuration (no user options): **ResNet-50** with **10-view test-time augmentation**, CPU only
- Preprocessing: Resize → crops → ToTensor → ImageNet Normalize; inference with `torch.no_grad()`, softmax, Top-5 as text, table and bar chart
- Input fixes: EXIF rotation and transparent-background handling

> To use the lab baseline instead, set `MODEL_NAME = "ResNet-18"` and `USE_TTA = False` at the top of `StudentID_Lab5.py`.
> Clipboard paste uses `streamlit-paste-button` and needs Chrome, Edge or Safari over HTTPS (or localhost). Uploading works everywhere.

## Run locally
```bash
pip install -r requirements.txt
streamlit run StudentID_Lab5.py
```

## Deploy on Streamlit Community Cloud
1. Push `StudentID_Lab5.py`, `requirements.txt` and this README to a public GitHub repo.
2. Go to share.streamlit.io → New app → select the repo, branch and `StudentID_Lab5.py`.
3. Deploy and copy the public URL into this README.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `requirements.txt` | CPU-only dependencies (incl. `streamlit-paste-button`) |
