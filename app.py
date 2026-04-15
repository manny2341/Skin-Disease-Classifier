"""
Skin Disease Classifier — Streamlit Web App
Upload a skin lesion image OR pick from dataset examples → Benign / Malignant prediction
"""

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os
import random
from tensorflow.keras.applications.efficientnet import preprocess_input

# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🔬",
    layout="wide",
)

# ── STYLES ────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #f0f0f0; }
    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin-top: 10px;
    }
    .benign    { background-color: #1a3a2a; border: 2px solid #2ecc71; color: #2ecc71; }
    .malignant { background-color: #3a1a1a; border: 2px solid #e74c3c; color: #e74c3c; }
    .warning-box {
        background-color: #2e2a14;
        border: 2px solid #f39c12;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
        color: #f39c12;
        margin-top: 10px;
    }
    .disclaimer {
        background-color: #1e2130;
        border-left: 4px solid #f39c12;
        padding: 12px 16px;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #f39c12;
        margin-top: 20px;
    }
    .sample-card {
        background-color: #1a1d2e;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
        border: 1px solid #2a2d3e;
    }
    .tag-benign    { background-color: #1a3a2a; color: #2ecc71; padding: 3px 10px; border-radius: 12px; font-size: 0.8rem; }
    .tag-malignant { background-color: #3a1a1a; color: #e74c3c; padding: 3px 10px; border-radius: 12px; font-size: 0.8rem; }
    .sample-label { text-align: center; font-size: 0.78rem; color: #aaaaaa; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = 'saved_model/skin_classifier.h5'
    if not os.path.exists(model_path):
        st.error("Model not found. Run train_model.py first.")
        st.stop()
    return tf.keras.models.load_model(model_path)

IMG_SIZE   = 224
CLASSES    = ['Benign', 'Malignant']
DATA_DIR   = '../archive'
BENIGN_DIR = os.path.join(DATA_DIR, 'Benign')
MAL_DIR    = os.path.join(DATA_DIR, 'Malignant')

model = load_model()

# ── CURATED SUGGESTED SAMPLES ────────────────────────────────
# Hand-picked representative images for each class
SUGGESTED = {
    "Benign": [
        "ISIC_7392005.jpg", "ISIC_6412759.jpg", "ISIC_1275008.jpg",
        "ISIC_1632378.jpg", "ISIC_0066400.jpg", "ISIC_0022654.jpg",
    ],
    "Malignant": [
        "ISIC_0067659.jpg", "ISIC_0071113.jpg", "ISIC_1315058.jpg",
        "ISIC_0025932.jpg", "ISIC_8540289.jpg", "ISIC_0022929.jpg",
    ],
}

# ── PREDICT FUNCTION ─────────────────────────────────────────
def predict(image: Image.Image):
    img_array = np.array(image.resize((IMG_SIZE, IMG_SIZE))).astype('float32')
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    prob           = model.predict(img_array, verbose=0)[0][0]
    malignant_prob = float(prob)
    benign_prob    = 1 - malignant_prob
    label          = 'Malignant' if malignant_prob > 0.5 else 'Benign'
    confidence     = malignant_prob if label == 'Malignant' else benign_prob
    return label, confidence, benign_prob, malignant_prob

def show_result(image, label, confidence, benign_prob, malignant_prob, true_label=None):
    st.image(image, use_column_width=True)

    # ── CONFIDENCE WARNING (suggestion 3) ────────────────────
    if confidence < 0.60:
        st.markdown(
            f'<div class="warning-box">'
            f'⚠️ Low Confidence — {confidence*100:.1f}%<br>'
            f'<span style="font-size:0.9rem; font-weight:normal;">'
            f'Model is uncertain. Treat this result with caution.</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        css_class = label.lower()
        icon      = "🔴" if label == "Malignant" else "🟢"
        st.markdown(
            f'<div class="result-box {css_class}">{icon} {label} — {confidence*100:.1f}% confidence</div>',
            unsafe_allow_html=True,
        )

    if true_label:
        correct = "✅ Correct" if true_label == label else "❌ Wrong"
        col_l, col_r = st.columns(2)
        col_l.markdown(f"**True label:** `{true_label}`")
        col_r.markdown(f"**Result:** {correct}")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("🟢 Benign",    f"{benign_prob*100:.1f}%")
        st.progress(benign_prob)
    with col2:
        st.metric("🔴 Malignant", f"{malignant_prob*100:.1f}%")
        st.progress(malignant_prob)

    st.markdown(
        '<div class="disclaimer">⚠️ For educational purposes only. '
        'Not a substitute for professional medical diagnosis.</div>',
        unsafe_allow_html=True,
    )

# ── HEADER ────────────────────────────────────────────────────
st.title("🔬 Skin Disease Classifier")
st.markdown("Classify skin lesion images as **Benign** or **Malignant** using EfficientNetB0.")
st.markdown("---")

# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Model:** EfficientNetB0 (transfer learning)
    **Dataset:** ISIC — 21,278 images
    **Accuracy:** 73.3%  |  **AUC:** 0.831

    **Classes:**
    - 🟢 **Benign** — non-cancerous
    - 🔴 **Malignant** — cancerous
    """)
    st.markdown("---")
    st.markdown("""
    **Confidence levels:**
    - ✅ **≥ 80%** — High confidence
    - 🟡 **60–79%** — Moderate confidence
    - ⚠️ **< 60%** — Low confidence (uncertain)
    """)
    st.markdown("---")
    st.markdown("**ISIC Dataset**\nInternational Skin Imaging Collaboration")

# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📤 Upload Your Own", "💡 Suggested Test Images", "🗂️ Random Dataset Samples"])

# ═══════════════════════════════════════════
# TAB 1 — Upload
# ═══════════════════════════════════════════
with tab1:
    st.markdown("### Upload a skin lesion image")
    uploaded = st.file_uploader("JPG / PNG accepted", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        label, confidence, benign_prob, malignant_prob = predict(image)
        show_result(image, label, confidence, benign_prob, malignant_prob)
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.success("🟢 **Benign**\nNon-cancerous — typically harmless moles or growths.")
        with col2:
            st.error("🔴 **Malignant**\nPotentially cancerous — requires medical attention.")

# ═══════════════════════════════════════════
# TAB 2 — Suggested Test Images
# ═══════════════════════════════════════════
with tab2:
    st.markdown("### Suggested images to test the model")
    st.markdown(
        "These are **curated examples** from the ISIC dataset — 6 Benign and 6 Malignant. "
        "Click any image to run the classifier on it and see the result."
    )

    for class_name, files in SUGGESTED.items():
        folder  = BENIGN_DIR if class_name == "Benign" else MAL_DIR
        tag_cls = "tag-benign" if class_name == "Benign" else "tag-malignant"
        icon    = "🟢" if class_name == "Benign" else "🔴"

        st.markdown(f"#### {icon} {class_name} Samples")
        cols = st.columns(6)
        for i, fname in enumerate(files):
            fpath = os.path.join(folder, fname)
            if not os.path.exists(fpath):
                continue
            with cols[i]:
                thumb = Image.open(fpath).convert('RGB')
                st.image(thumb, use_column_width=True)
                st.markdown(
                    f'<div class="sample-label">{fname[:12]}...</div>',
                    unsafe_allow_html=True,
                )
                if st.button(f"Test", key=f"btn_{class_name}_{i}"):
                    st.session_state['selected_image'] = (fpath, class_name)

        st.markdown("")

    # Run prediction if one was selected
    if 'selected_image' in st.session_state:
        fpath, true_label = st.session_state['selected_image']
        st.markdown("---")
        st.markdown(f"### Result for selected image")
        image = Image.open(fpath).convert('RGB')
        label, confidence, benign_prob, malignant_prob = predict(image)
        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.image(image, caption=os.path.basename(fpath), use_column_width=True)
        with col_res:
            show_result(image, label, confidence, benign_prob, malignant_prob, true_label=true_label)

# ═══════════════════════════════════════════
# TAB 3 — Random Dataset Samples
# ═══════════════════════════════════════════
with tab3:
    st.markdown("### Random samples from the full ISIC dataset")

    col_a, col_b, col_c = st.columns([2, 2, 1])
    with col_a:
        sample_class = st.selectbox(
            "Class to sample from",
            ["Both (random mix)", "Benign only", "Malignant only"],
        )
    with col_b:
        n_samples = st.slider("Number of samples", min_value=1, max_value=9, value=4)
    with col_c:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("▶ Run", use_container_width=True)

    if run_btn:
        samples = []
        if sample_class in ["Both (random mix)", "Benign only"]:
            benign_files = [os.path.join(BENIGN_DIR, f)
                            for f in os.listdir(BENIGN_DIR) if f.endswith('.jpg')]
            samples += [("Benign", f) for f in random.sample(benign_files, min(n_samples, len(benign_files)))]
        if sample_class in ["Both (random mix)", "Malignant only"]:
            mal_files = [os.path.join(MAL_DIR, f)
                         for f in os.listdir(MAL_DIR) if f.endswith('.jpg')]
            samples += [("Malignant", f) for f in random.sample(mal_files, min(n_samples, len(mal_files)))]

        if sample_class == "Both (random mix)":
            random.shuffle(samples)
            samples = samples[:n_samples]

        correct = 0
        cols = st.columns(3)
        for i, (true_label, img_path) in enumerate(samples):
            with cols[i % 3]:
                image = Image.open(img_path).convert('RGB')
                label, confidence, benign_prob, malignant_prob = predict(image)
                if label == true_label:
                    correct += 1
                show_result(image, label, confidence, benign_prob, malignant_prob, true_label=true_label)
                st.markdown(
                    f'<div class="sample-label">{os.path.basename(img_path)}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        accuracy = correct / len(samples) * 100
        st.markdown(f"### Results: **{correct}/{len(samples)} correct** ({accuracy:.0f}% on this batch)")
        if accuracy == 100:
            st.success("Perfect score on this batch!")
        elif accuracy >= 75:
            st.info(f"Good performance — {100-accuracy:.0f}% missed.")
        else:
            st.warning(f"Some misclassifications — {100-accuracy:.0f}% missed.")
