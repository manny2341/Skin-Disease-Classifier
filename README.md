# 🔬 Skin Disease Classifier

A deep learning system that classifies skin lesion images as **Benign** or **Malignant** using EfficientNetB0 transfer learning, trained on the ISIC dataset. Deployed as an interactive Streamlit web app with confidence warnings and curated test examples.

---

## Results

| Metric | Score |
|---|---|
| Validation Accuracy | **73.3%** |
| Validation AUC | **0.831** |
| Dataset | ISIC — 21,278 images |
| Model | EfficientNetB0 (transfer learning) |
| Classes | Benign · Malignant |

## Per-Class Performance

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| 🟢 Benign | 0.71 | 0.88 | 0.79 |
| 🔴 Malignant | 0.78 | 0.54 | 0.64 |

---

## Features

| Feature | Description |
|---|---|
| Live Prediction | Upload any skin lesion image → instant Benign / Malignant result |
| Confidence Warning | Flags predictions below 60% confidence as uncertain |
| Suggested Test Images | 12 curated ISIC examples (6 Benign + 6 Malignant) ready to test |
| Random Sampler | Draw random images from the full dataset and batch-test the model |
| Batch Scoring | Shows correct/wrong per image + overall accuracy on the batch |
| Dark UI | Clean dark-themed dashboard with colour-coded results |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| Model | EfficientNetB0 (ImageNet weights, fine-tuned) |
| Dataset | ISIC (International Skin Imaging Collaboration) |
| Web App | Streamlit |
| Language | Python |

---

## Installation

```bash
git clone https://github.com/manny2341/Skin-Disease-Classifier.git
cd Skin-Disease-Classifier
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## How to Run

### Step 1 — Train the model
```bash
python3 train_model.py
```
Downloads EfficientNetB0 weights, trains in 2 phases, saves to `saved_model/skin_classifier.h5`.

### Step 2 — Launch the app
```bash
streamlit run app.py
```
Open **http://localhost:8501**

---

## Dataset

Download the ISIC dataset from [Kaggle](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic) and place it as:

```
archive/
├── Benign/       # 11,982 images
└── Malignant/    #  9,296 images
```

---

## Project Structure

```
Skin-Disease-Classifier/
├── train_model.py           # EfficientNetB0 training pipeline
├── app.py                   # Streamlit web app
├── requirements.txt
├── saved_model/             # Trained model (local only)
│   └── skin_classifier.h5
└── results/                 # Charts (local only)
    ├── confusion_matrix.png
    └── training_history.png
```

---

## Training Pipeline

```
ISIC Dataset (21,278 images)
        ↓
ImageDataGenerator (augmentation: flip, rotate, zoom, brightness)
        ↓
EfficientNetB0 (ImageNet pretrained, frozen base)
        ↓
Phase 1: Train classifier head (10 epochs)
        ↓
Phase 2: Fine-tune top 30 layers (up to 30 epochs)
        ↓
EarlyStopping + ReduceLROnPlateau + ModelCheckpoint
        ↓
saved_model/skin_classifier.h5
```

---

## Disclaimer

This project is for **educational purposes only**. It is NOT a substitute for professional medical diagnosis. Always consult a qualified dermatologist for skin concerns.

---

## Author

**Ovowero Itoje** — [@manny2341](https://github.com/manny2341)

---

## Licence

MIT Licence — free to use, modify, and distribute with attribution.
