"""
image_classification.py
FINAL VERSION – works with your real folder structure:

waste_Classification_main/
│
├── waste_dataset/train/
├── waste_dataset/val/
├── model/
├── app.py
├── image classification.py
"""

import os
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import seaborn as sns

# =======================================================
# CORRECT PATHS (simple relative paths)
# =======================================================

PROJECT_ROOT = os.getcwd()   # The folder where this script lives

DATASET_DIR = os.path.join(PROJECT_ROOT, "waste_dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR   = os.path.join(DATASET_DIR, "val")

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

BEST_CHECKPOINT     = os.path.join(MODEL_DIR, "best_waste_classification.h5")
FINAL_MODEL         = os.path.join(MODEL_DIR, "waste_classification.h5")
CLASS_INDICES_FILE  = os.path.join(MODEL_DIR, "class_indices.json")
CONFIG_FILE         = os.path.join(MODEL_DIR, "config.json")
TRAIN_ACC_PNG       = os.path.join(MODEL_DIR, "training_accuracy.png")
CONF_MATRIX_PNG     = os.path.join(MODEL_DIR, "confusion_matrix.png")

print("\n📁 PROJECT ROOT:", PROJECT_ROOT)
print("📁 TRAIN DIR:", TRAIN_DIR)
print("📁 VAL DIR:", VAL_DIR)
print("📁 MODEL DIR:", MODEL_DIR)

# =======================================================
# TRAINING CONFIG
# =======================================================
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 2


# =======================================================
# DATA GENERATORS
# =======================================================
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1.0/255.0)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

# Save class indices (label mapping)
with open(CLASS_INDICES_FILE, "w") as f:
    json.dump(train_generator.class_indices, f, indent=4)
print(f"\n✅ Saved class indices to {CLASS_INDICES_FILE}\n")

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = train_generator.num_classes

# =======================================================
# MODEL (MobileNetV2 Transfer Learning)
# =======================================================
base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)
base_model.trainable = False

inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(inputs, outputs)
model.compile(
    optimizer=optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =======================================================
# CALLBACKS
# =======================================================
checkpoint_cb = ModelCheckpoint(
    BEST_CHECKPOINT,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)

earlystop_cb = EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=False
)

# =======================================================
# TRAINING
# =======================================================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, earlystop_cb]
)

# Print history keys
print("\n📌 Training History Keys:", history.history.keys())
print("Train Accuracy:", history.history.get("accuracy"))
print("Val Accuracy:", history.history.get("val_accuracy"))

# =======================================================
# Save best model → final model
# =======================================================
shutil.copyfile(BEST_CHECKPOINT, FINAL_MODEL)
print(f"\n🎉 Final model saved at: {FINAL_MODEL}")

# =======================================================
# PLOT: training_accuracy.png
# =======================================================
epochs_range = range(1, len(history.history["accuracy"]) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history.history["accuracy"], "o-", label="Train Acc")
plt.plot(epochs_range, history.history["val_accuracy"], "s-", label="Val Acc")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(TRAIN_ACC_PNG)
plt.close()

print(f"📊 Saved training_accuracy.png at {TRAIN_ACC_PNG}")

# =======================================================
# EVALUATION & CONFUSION MATRIX
# =======================================================
eval_model = tf.keras.models.load_model(FINAL_MODEL)

val_steps = int(np.ceil(val_generator.samples / val_generator.batch_size))
val_generator.reset()
preds = eval_model.predict(val_generator, steps=val_steps)

y_pred = np.argmax(preds, axis=1)
y_true = val_generator.classes

cm = confusion_matrix(y_true, y_pred)
print("\n🧾 Confusion Matrix:\n", cm)

# Load class labels
with open(CLASS_INDICES_FILE, "r") as f:
    idx_map = json.load(f)

idx_to_label = {v: k for k, v in idx_map.items()}
labels = [idx_to_label[i] for i in range(num_classes)]

print("\n📋 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=labels))

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(CONF_MATRIX_PNG)
plt.close()

print(f"📊 Saved confusion_matrix.png at {CONF_MATRIX_PNG}")

# =======================================================
# AUTO THRESHOLD OPTIMIZATION
# =======================================================
print("\n🔍 Auto-optimizing threshold...")

class1_probs = preds[:, 1]  # softmax probability for class index 1

thresholds = np.arange(0, 1.01, 0.01)
best_f1 = 0
best_threshold = 0.5

for t in thresholds:
    y_pred_t = (class1_probs >= t).astype(int)
    f1 = f1_score(y_true, y_pred_t)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = float(t)

print(f"\n✅ Best Threshold = {best_threshold} (F1 = {best_f1:.4f})")

with open(CONFIG_FILE, "w") as f:
    json.dump({"optimal_threshold": best_threshold}, f, indent=4)

print(f"💾 Saved optimal threshold to {CONFIG_FILE}")

# =======================================================
# OPTIONAL CLI PREDICTION (safe)
# =======================================================
if __name__ == "__main__":
    print("\nYou can now test predictions from CLI.\nType image path or 'exit'.")
    while True:
        p = input("Image path: ").strip()
        if p.lower() in ("exit", ""):
            break
        if not os.path.exists(p):
            print("Invalid path.")
            continue

        img = tf.keras.preprocessing.image.load_img(p, target_size=(IMG_HEIGHT, IMG_WIDTH))
        arr = tf.keras.preprocessing.image.img_to_array(img)
        arr = np.expand_dims(arr, 0) / 255.0
        pred = eval_model.predict(arr)[0]
        idx = np.argmax(pred)
        prob = float(np.max(pred))

        print(f"Prediction: {labels[idx]} (prob: {prob:.4f})")
