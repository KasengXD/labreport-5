# BSD3513 Lab Report 5 – CPU-Based Image Classification (PyTorch + Streamlit)

A minimal computer-vision web app that classifies an uploaded image into one of the
1,000 ImageNet classes using a pretrained **ResNet-18**, running on **CPU only**.

**Live app:** <PASTE YOUR STREAMLIT URL HERE>

## Features
- Upload a JPG / JPEG / PNG image
- Preprocessing: Resize(256) → CenterCrop(224) → ToTensor → ImageNet Normalize
- Inference with `torch.no_grad()` on CPU, softmax probabilities
- Top-5 predictions as text, table and bar chart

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
| `StudentID_Lab5.py` | Streamlit app |
| `requirements.txt` | CPU-only dependencies |
