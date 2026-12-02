import json
import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import zoom
from torchvision import models, transforms

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Industrial AI Quality Inspection",
    page_icon="🛡️",
    layout="wide",
)

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_best.pth")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

inference_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


@st.cache_data
def load_class_names():
    try:
        with open(CLASS_NAMES_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return ["crack", "hole", "normal", "rust", "scratch"]


def build_model(num_classes: int):
    m = models.efficientnet_b2()
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return m


@st.cache_resource
def load_model(num_classes: int):
    model = build_model(num_classes)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def get_gradcam(model, img_tensor, target_class: int):
    model.eval()
    target_layer = model.features[-1]
    act, grad = {}, {}

    def fw_hook(m, i, o):
        act["f"] = o.detach()

    def bw_hook(m, gi, go):
        grad["b"] = go[0].detach()

    h1 = target_layer.register_forward_hook(fw_hook)
    h2 = target_layer.register_full_backward_hook(bw_hook)

    output = model(img_tensor)
    model.zero_grad()
    output[0, target_class].backward()
    h1.remove()
    h2.remove()

    w = grad["b"].mean((2, 3), keepdim=True)
    cam = torch.relu(torch.sum(w * act["f"], dim=1, keepdim=True))
    cam = (cam - cam.min()) / (cam.max() + 1e-8)
    return cam.cpu().numpy()[0, 0]


def predict(model, class_names, img: Image.Image):
    img_t = inference_transforms(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        confidences = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        top_idx = int(outputs.argmax(1).item())

    model.zero_grad()
    cam = get_gradcam(model, img_t, top_idx)

    cam_resized = zoom(cam, 224 / cam.shape[0])
    cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() + 1e-8)

    img_resized = img.resize((224, 224)).convert("RGB")
    img_np = np.array(img_resized) / 255.0
    heatmap = plt.get_cmap("jet")(cam_resized)[:, :, :3]
    overlay = (0.6 * img_np + 0.4 * heatmap)
    overlay = (overlay * 255).astype(np.uint8)

    return confidences, class_names[top_idx], Image.fromarray(overlay)


# --- UI ---
st.title("🛡️ Industrial AI Quality Inspection")
st.markdown(
    "Upload a metal surface image to classify defects (**crack**, **hole**, **normal**, **rust**, **scratch**) "
    "and visualize **Grad-CAM** explainability heatmaps."
)

class_names = load_class_names()

with st.sidebar:
    st.header("Model Info")
    st.write("**Backbone:** EfficientNet-B2")
    st.write(f"**Device:** `{DEVICE}`")
    st.write(f"**Classes ({len(class_names)}):** {', '.join(class_names)}")
    st.markdown("---")
    st.caption("Run locally with: `streamlit run main/streamlit_app.py`")

try:
    model = load_model(len(class_names))
except Exception as e:
    st.error(f"Failed to load model from `{MODEL_PATH}`: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload a metal surface image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input Surface Image")
        st.image(image, use_container_width=True)

    with st.spinner("Analyzing surface..."):
        confidences, top_class, heatmap_img = predict(model, class_names, image)

    with col2:
        st.subheader("AI Focus (Grad-CAM Heatmap)")
        st.image(heatmap_img, use_container_width=True)

    st.markdown("---")
    st.subheader(f"Detection Result: `{top_class.upper()}` ({confidences[top_class] * 100:.2f}%)")

    sorted_probs = dict(sorted(confidences.items(), key=lambda x: x[1], reverse=True))
    for cls, prob in sorted_probs.items():
        st.write(f"**{cls}** — {prob * 100:.2f}%")
        st.progress(prob)
else:
    st.info("Please upload an image above to run defect classification.")
