import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image, ImageOps
import pandas as pd
from streamlit_paste_button import paste_image_button as pbutton

# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="Image Classification with PyTorch & Streamlit",
    page_icon="🖼️",
    layout="centered"
)

st.title("CPU-Based Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit")

# -----------------------------
# 2. Configure device (CPU only)
# -----------------------------
# The whole app is forced to run on the CPU, so no GPU is required
# (suitable for free hosting such as Streamlit Community Cloud).
device = torch.device("cpu")

# -----------------------------
# 3. Model options
# -----------------------------
# ResNet-18 is the lab default. ResNet-50 is an optional, more accurate
# (but slower) model. Each entry: (constructor, weights, resize size).
MODEL_OPTIONS = {
    "ResNet-18 (lab default, fastest)": (models.resnet18, models.ResNet18_Weights.DEFAULT, 256),
    "ResNet-50 (more accurate, slower)": (models.resnet50, models.ResNet50_Weights.DEFAULT, 232),
}

# -----------------------------
# 4. Utility: Load labels
# -----------------------------
@st.cache_data
def load_imagenet_labels():
    """
    Read the 1000 ImageNet class names bundled with the pretrained weights
    (no internet download needed, so the app is more reliable).
    Cached so it only runs once.
    """
    weights = models.ResNet18_Weights.DEFAULT
    return weights.meta["categories"]

# -----------------------------
# 5. Utility: Load model
# -----------------------------
@st.cache_resource
def load_model(model_name):
    """
    Load a ResNet pretrained on ImageNet, move it to CPU
    and switch to evaluation mode (disables dropout / batch-norm updates).
    """
    constructor, weights, _ = MODEL_OPTIONS[model_name]
    model = constructor(weights=weights)
    model = model.to(device)
    model.eval()
    return model

# -----------------------------
# 6. Utility: Image helpers
# -----------------------------
def to_rgb(img):
    """
    Fix phone-photo rotation (EXIF) and flatten transparency onto white,
    so screenshots / PNGs with an alpha channel are handled correctly.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")

def pad_to_square(img):
    """
    Pad the shorter side with the ImageNet mean colour so the centre crop
    does not cut off the sides of wide / tall images (e.g. screenshots).
    """
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(124, 116, 104))

def confidence_level(p):
    """Simple confidence category used in the lab discussion."""
    if p >= 0.80:
        return "High"
    elif p >= 0.30:
        return "Moderate"
    return "Low"

# -----------------------------
# 7. Sidebar: model and accuracy options
# -----------------------------
st.sidebar.header("Model & accuracy options")
model_name = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()))
use_tta = st.sidebar.checkbox(
    "Test-time augmentation (average 10 views)",
    value=False,
    help="Classifies 4 corner crops + the centre crop and their mirror images, "
         "then averages the probabilities. Slower (about 10x) but usually a little more reliable."
)
use_pad = st.sidebar.checkbox(
    "Keep whole image (pad to square)",
    value=False,
    help="Useful for screenshots and wide photos: avoids cropping away the sides."
)

labels = load_imagenet_labels()
model = load_model(model_name)
resize_size = MODEL_OPTIONS[model_name][2]

# -----------------------------
# 8. Define transforms
# -----------------------------
# Normalization for ImageNet pretrained models
to_normalized_tensor = transforms.Compose([
    transforms.ToTensor(),           # PIL [0,255] -> tensor [0,1], shape [3, H, W]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Standard preprocessing (lab default): one centre crop
preprocess = transforms.Compose([
    transforms.Resize(resize_size),  # shorter side -> 256 px (232 px for ResNet-50)
    transforms.CenterCrop(224),      # 224 x 224 crop (ResNet input size)
    to_normalized_tensor
])

# Test-time augmentation: 10 crops (4 corners + centre, each also mirrored)
preprocess_tta = transforms.Compose([
    transforms.Resize(resize_size),
    transforms.TenCrop(224),
    transforms.Lambda(lambda crops: torch.stack([to_normalized_tensor(c) for c in crops]))
])

# -----------------------------
# 9. Image input: upload OR paste a screenshot
# -----------------------------
input_method = st.radio(
    "Choose how to provide an image",
    ["Upload a file", "Paste a screenshot"],
    horizontal=True
)

image = None

if input_method == "Upload a file":
    uploaded_file = st.file_uploader(
        "Upload an image (jpg/jpeg/png)",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
else:
    st.caption(
        "Take a screenshot to the clipboard (Windows: Win+Shift+S, "
        "Mac: Cmd+Ctrl+Shift+4) or copy any image, then click the button below "
        "and allow clipboard access. Works in Chrome, Edge and Safari over HTTPS."
    )
    paste_result = pbutton("Paste image from clipboard", key="paste_button")
    if paste_result.image_data is not None:
        image = paste_result.image_data

if image is not None:
    # Display original image
    image = to_rgb(image)
    st.image(image, caption="Input Image")

    # Preprocess
    model_input = pad_to_square(image) if use_pad else image
    if use_tta:
        input_batch = preprocess_tta(model_input).to(device)             # shape: [10, 3, 224, 224]
    else:
        input_batch = preprocess(model_input).unsqueeze(0).to(device)    # shape: [1, 3, 224, 224]

    # Inference without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)                            # raw logits, shape: [N, 1000]
        # softmax per view, then average the views (N = 1 -> same as a single prediction)
        probabilities = F.softmax(outputs, dim=1).mean(dim=0)   # shape: [1000], sum = 1

    # Get top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i].item():.4f}"
        )
    st.caption(
        f"Confidence level: **{confidence_level(top5_prob[0].item())}** | "
        f"Model: {model_name} | Views averaged: {input_batch.size(0)}"
    )

    # Show as table
    st.write("### 📊 Predictions Table")
    df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })
    st.dataframe(df)

    # Visualize probabilities as a bar chart
    st.write("### 📈 Probability Bar Chart")
    st.bar_chart(df.set_index("Label")["Probability"])

else:
    st.info("👆 Please upload or paste an image to start.")
