import time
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
    layout="wide"
)

# Light custom styling (works in both light and dark theme)
st.markdown(
    """
    <style>
    .hero {
        padding: 1.4rem 1.7rem; border-radius: 16px; margin-bottom: 1.2rem;
        background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%); color: #ffffff;
    }
    .hero-title { font-size: 2rem; font-weight: 700; line-height: 1.2; }
    .hero-sub { margin-top: 0.4rem; opacity: 0.93; font-size: 1.02rem; }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.30); border-radius: 12px; padding: 0.7rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# 2. Configure device (CPU only)
# -----------------------------
# The whole app is forced to run on the CPU, so no GPU is required
# (suitable for free hosting such as Streamlit Community Cloud).
device = torch.device("cpu")

# -----------------------------
# 3. Model options
# -----------------------------
# Each entry: (constructor, pretrained weights, resize size, short description).
# To make the lab baseline (ResNet-18) the default, set DEFAULT_MODEL to its name.
MODEL_OPTIONS = {
    "ResNet-50 (accurate)": (
        models.resnet50, models.ResNet50_Weights.DEFAULT, 232,
        "25.6 M parameters | ~4.1 GFLOPs | ~80.9% ImageNet Top-1"
    ),
    "ResNet-18 (fast, lab baseline)": (
        models.resnet18, models.ResNet18_Weights.DEFAULT, 256,
        "11.7 M parameters | ~1.8 GFLOPs | ~69.8% ImageNet Top-1"
    ),
}
DEFAULT_MODEL = "ResNet-50 (accurate)"

INPUT_OPTIONS = {
    "upload": ":material/upload_file: Upload file",
    "paste": ":material/content_paste: Paste screenshot",
    "camera": ":material/photo_camera: Use camera",
}

LEVEL_COLOR = {"High": "green", "Moderate": "orange", "Low": "red"}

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
    constructor, weights, _, _ = MODEL_OPTIONS[model_name]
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
with st.sidebar:
    st.header("⚙️ Model & accuracy")
    model_name = st.radio(
        "Model",
        list(MODEL_OPTIONS.keys()),
        index=list(MODEL_OPTIONS.keys()).index(DEFAULT_MODEL)
    )
    st.caption(MODEL_OPTIONS[model_name][3])

    use_tta = st.toggle(
        "Test-time augmentation (10 views)",
        value=True,
        help="Classifies 4 corner crops + the centre crop and their mirror images, "
             "then averages the probabilities. About 10x slower but more reliable."
    )
    use_pad = st.toggle(
        "Keep whole image (pad to square)",
        value=False,
        help="Useful for screenshots and wide photos: avoids cropping away the sides."
    )
    st.divider()
    st.caption(
        "Runs on **CPU only**. For the fastest result choose ResNet-18 and "
        "turn test-time augmentation off."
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

# Standard preprocessing: one centre crop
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
# 9. Utility: Classify one image
# -----------------------------
def classify(img):
    """Return (probabilities [1000], number of views, seconds taken)."""
    model_input = pad_to_square(img) if use_pad else img
    if use_tta:
        input_batch = preprocess_tta(model_input).to(device)             # shape: [10, 3, 224, 224]
    else:
        input_batch = preprocess(model_input).unsqueeze(0).to(device)    # shape: [1, 3, 224, 224]

    start = time.perf_counter()
    # Inference without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)                            # raw logits, shape: [N, 1000]
        # softmax per view, then average the views (N = 1 -> same as a single prediction)
        probabilities = F.softmax(outputs, dim=1).mean(dim=0)   # shape: [1000], sum = 1
    return probabilities, input_batch.size(0), time.perf_counter() - start

# -----------------------------
# 10. Header
# -----------------------------
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-title">🖼️ Image Classification Web App</div>
        <div class="hero-sub">PyTorch <b>{model_name.split(' (')[0]}</b> pretrained on ImageNet
        + Streamlit | 1,000 classes | CPU only</div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# 11. Image input: upload, paste a screenshot, or camera
# -----------------------------
st.subheader("1️⃣ Choose how to provide an image")
method = st.segmented_control(
    "Input method",
    options=list(INPUT_OPTIONS.keys()),
    format_func=lambda key: INPUT_OPTIONS[key],
    selection_mode="single",
    default="upload",
    label_visibility="collapsed"
) or "upload"

image = None

with st.container(border=True):
    if method == "upload":
        uploaded_file = st.file_uploader(
            "Upload an image (jpg/jpeg/png)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file)

    elif method == "paste":
        st.caption(
            "Take a screenshot to the clipboard (Windows: Win+Shift+S, Mac: Cmd+Ctrl+Shift+4) "
            "or copy any image, then click the button and allow clipboard access. "
            "Works in Chrome, Edge and Safari over HTTPS."
        )
        paste_result = pbutton("Paste image from clipboard", key="paste_button")
        if paste_result.image_data is not None:
            image = paste_result.image_data

    else:
        camera_file = st.camera_input("Take a photo")
        if camera_file is not None:
            image = Image.open(camera_file)

# -----------------------------
# 12. Prediction and results
# -----------------------------
if image is not None:
    image = to_rgb(image)

    with st.spinner("Classifying on CPU..."):
        probabilities, n_views, seconds = classify(image)

    # Get top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)
    top1_prob = top5_prob[0].item()
    level = confidence_level(top1_prob)

    st.subheader("2️⃣ Results")
    col_image, col_result = st.columns([1, 1.2], gap="large")

    with col_image:
        st.image(image, caption=f"Input image ({image.size[0]} x {image.size[1]} px)")

    with col_result:
        m1, m2 = st.columns(2)
        m1.metric("Top-1 prediction", labels[top5_catid[0]])
        m2.metric("Confidence", f"{top1_prob * 100:.1f}%")
        st.markdown(f"Confidence level: :{LEVEL_COLOR[level]}[**{level}**]")

        st.markdown("#### 🔍 Top-5 Predictions")
        for i in range(top5_prob.size(0)):
            st.write(
                f"**{labels[top5_catid[i]]}** — "
                f"probability: {top5_prob[i].item():.4f}"
            )
            st.progress(min(max(top5_prob[i].item(), 0.0), 1.0))

    df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })

    tab_chart, tab_table = st.tabs(["📈 Probability bar chart", "📊 Predictions table"])
    with tab_chart:
        st.bar_chart(df.set_index("Label")["Probability"])
    with tab_table:
        st.dataframe(df)

    with st.expander("🧭 How this prediction was made"):
        st.markdown(
            f"""
            1. **Input** converted to RGB ({image.size[0]} x {image.size[1]} px).
            2. **Preprocessing:** Resize({resize_size}) then {"10-crop" if use_tta else "CenterCrop"}(224), ToTensor, ImageNet Normalize.
            3. **Batch tensor** on CPU with shape `[{n_views}, 3, 224, 224]`.
            4. **{model_name.split(' (')[0]}** forward pass under `torch.no_grad()` gives logits of shape `[{n_views}, 1000]`.
            5. **Softmax** on every view, then the views are averaged into one probability vector (sum = 1).
            6. **Top-5** classes are selected with `torch.topk` and shown above.

            Inference time: **{seconds:.2f} s** on CPU.
            """
        )

else:
    st.info("👆 Choose an input method above, then provide an image to start.")
