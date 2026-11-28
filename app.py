import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import requests

# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="CPU Image Classification with PyTorch & Streamlit",
    page_icon="🖼️",
    layout="centered"
)

st.title("CPU Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit (CPU Mode)")

# -----------------------------
# 2. Configure CPU device
# -----------------------------
device = torch.device("cpu")

# -----------------------------
# 3. Utility: Load labels
# -----------------------------
@st.cache_data
def load_imagenet_labels():
    """
    Download ImageNet class index (only once, then cached).
    """
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    response = requests.get(url)
    labels = response.text.strip().split("\n")
    return labels

# -----------------------------
# 4. Utility: Load model
# -----------------------------
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model, weights

labels = load_imagenet_labels()
model, weights = load_model()

# -----------------------------
# 5. Define transforms
# -----------------------------
# Recommended preprocessing transformations for ResNet18 pretrained weights
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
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
    "Upload an image (jpg/png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display original image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess and convert to tensor
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # shape: [1, 3, 224, 224]

    # Run inference on CPU without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = F.softmax(outputs[0], dim=0)

    # Get top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{i + 1}. {labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i].item():.4f} ({top5_prob[i].item() * 100:.2f}%)"
        )

    # Show as table
    st.write("### 📊 Predictions Table")
    df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })
    st.dataframe(df, use_container_width=True)

    # Visualize prediction probabilities using a bar chart
    st.write("### 📈 Prediction Probabilities Bar Chart")
    chart_df = df.set_index("Label")
    st.bar_chart(chart_df)

else:
    st.info("👆 Please upload an image to start.")