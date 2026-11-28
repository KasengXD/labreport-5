import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import pandas as pd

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
# 3. Utility: Load labels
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
# 4. Utility: Load model
# -----------------------------
@st.cache_resource
def load_model():
    """
    Load ResNet-18 pretrained on ImageNet, move it to CPU
    and switch to evaluation mode (disables dropout / batch-norm updates).
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model = model.to(device)
    model.eval()
    return model

labels = load_imagenet_labels()
model = load_model()

# -----------------------------
# 5. Define transforms
# -----------------------------
preprocess = transforms.Compose([
    transforms.Resize(256),          # shorter side -> 256 px
    transforms.CenterCrop(224),      # 224 x 224 crop (ResNet input size)
    transforms.ToTensor(),           # PIL [0,255] -> tensor [0,1], shape [3, H, W]
    # Normalization for ImageNet pretrained models
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# 6. File uploader
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image (jpg/jpeg/png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display original image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    # Preprocess
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # shape: [1, 3, 224, 224] on CPU

    # Inference without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)                    # raw logits, shape: [1, 1000]
        probabilities = F.softmax(outputs[0], dim=0)    # logits -> probabilities (sum = 1)

    # Get top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i].item():.4f}"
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
    st.info("👆 Please upload an image to start.")
