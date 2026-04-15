"""
Skin Disease Classifier — Model Training
Uses EfficientNetB0 transfer learning on ISIC dataset (Benign vs Malignant)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
Image.MAX_IMAGE_PIXELS = None   # disable decompression bomb check for ISIC images
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# ── CONFIG ────────────────────────────────────────────────────
DATA_DIR    = '../archive'          # path to Benign / Malignant folders
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS      = 30
CLASSES     = ['Benign', 'Malignant']

os.makedirs('saved_model', exist_ok=True)
os.makedirs('results',     exist_ok=True)

print("=" * 55)
print("  Skin Disease Classifier — Training")
print("=" * 55)

# ── DATA GENERATORS ──────────────────────────────────────────
from tensorflow.keras.applications.efficientnet import preprocess_input

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
)

print("\nLoading training data...")
train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    seed=42,
)

print("Loading validation data...")
val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    seed=42,
    shuffle=False,
)

print(f"\nClass indices: {train_gen.class_indices}")
print(f"Training samples:   {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")

# ── CLASS WEIGHTS ────────────────────────────────────────────
n_benign    = train_gen.samples * (sum(train_gen.labels == 0) / len(train_gen.labels))
n_malignant = train_gen.samples * (sum(train_gen.labels == 1) / len(train_gen.labels))
total       = n_benign + n_malignant
class_weight = {
    0: total / (2 * n_benign),
    1: total / (2 * n_malignant),
}
print(f"\nClass weights: Benign={class_weight[0]:.2f}  Malignant={class_weight[1]:.2f}")

# ── MODEL ────────────────────────────────────────────────────
print("\nBuilding EfficientNetB0 model...")
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)

# Freeze base initially
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
)

print(f"Total parameters: {model.count_params():,}")

# ── PHASE 1: Train head only ─────────────────────────────────
print("\n--- Phase 1: Training classifier head ---")
callbacks = [
    EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True,
                  mode='max', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                      min_lr=1e-7, verbose=1),
    ModelCheckpoint('saved_model/skin_classifier.h5', monitor='val_auc',
                    save_best_only=True, mode='max', verbose=1),
]

history1 = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

# ── PHASE 2: Fine-tune top 30 layers ─────────────────────────
print("\n--- Phase 2: Fine-tuning top 30 layers ---")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
)

history2 = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

# ── EVALUATE ─────────────────────────────────────────────────
print("\nEvaluating on validation set...")
loss, acc, auc = model.evaluate(val_gen, verbose=0)
print(f"\nValidation Accuracy: {acc*100:.2f}%")
print(f"Validation AUC:      {auc:.4f}")
print(f"Validation Loss:     {loss:.4f}")

val_gen.reset()
y_pred  = (model.predict(val_gen, verbose=0) > 0.5).astype(int).flatten()
y_true  = val_gen.labels
print("\nPer-class report:")
print(classification_report(y_true, y_pred, target_names=CLASSES))

# ── CONFUSION MATRIX ─────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASSES, yticklabels=CLASSES)
plt.title(f'Confusion Matrix\nAccuracy: {acc*100:.2f}%  AUC: {auc:.4f}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=150)
plt.close()

# ── TRAINING HISTORY ─────────────────────────────────────────
# Merge both phases
all_acc  = history1.history['accuracy']     + history2.history['accuracy']
all_val  = history1.history['val_accuracy'] + history2.history['val_accuracy']
all_loss = history1.history['loss']         + history2.history['loss']
all_vloss= history1.history['val_loss']     + history2.history['val_loss']
all_auc  = history1.history['auc']          + history2.history['auc']
all_vauc = history1.history['val_auc']      + history2.history['val_auc']

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle('Skin Disease Classifier — Training History', fontsize=13, fontweight='bold')

axes[0].plot(all_acc, label='Train'); axes[0].plot(all_val, label='Validation')
axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[0].axvline(x=len(history1.history['accuracy'])-1, color='red', linestyle='--', alpha=0.5, label='Fine-tune start')

axes[1].plot(all_loss, label='Train'); axes[1].plot(all_vloss, label='Validation')
axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(all_auc, label='Train'); axes[2].plot(all_vauc, label='Validation')
axes[2].set_title('AUC'); axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/training_history.png', dpi=150)
plt.close()

print("\nSaved: results/confusion_matrix.png")
print("Saved: results/training_history.png")
print("Saved: saved_model/skin_classifier.h5")
print("\nTraining complete!")
