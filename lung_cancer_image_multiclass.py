# -*- coding: utf-8 -*-
"""
Lung Dataset Classification (ResNet50 + Class Weights + Fine-Tuning + Grad-CAM)
Saves:
  - outputs/lung_transfer_model.keras
  - outputs/metrics_report.json
  - outputs/confusion_matrix.png
  - outputs/roc_curve.png
  - outputs/training_curves.png
  - outputs/gradcam_sample.png
"""

import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ======================
# CONFIG
# ======================
IMG_SIZE = 224
BATCH = 16
EPOCHS_HEAD = 15
EPOCHS_FINE = 10
SEED = 42

TRAIN_DIR = Path("lung_dataset/train")
TEST_DIR = Path("lung_dataset/test")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ======================
# DATA GENERATORS
# ======================
train_aug_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2,
)

# Separate generator (no augmentation) for validation split
val_raw_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
)

test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_aug_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode="categorical",
    subset="training",
    seed=SEED,
)

val_data = val_raw_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED,
)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=False,
)

class_names = list(test_data.class_indices.keys())
num_classes = test_data.num_classes

# ======================
# CLASS WEIGHTS
# ======================
classes = np.unique(train_data.classes)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_data.classes,
)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
print("Class Weights:", class_weights)

# ======================
# TRANSFER MODEL
# ======================
base = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base.trainable = False

inputs = base.input
x = base.output
x = GlobalAveragePooling2D(name="gap")(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

ckpt_path = OUT_DIR / "lung_transfer_model.keras"
callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ModelCheckpoint(str(ckpt_path), monitor="val_accuracy", save_best_only=True),
]

# Stage 1: Train classification head
history_head = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_HEAD,
    class_weight=class_weights,
    callbacks=callbacks,
)

# Stage 2: Fine-tune top ResNet50 layers
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_FINE,
    class_weight=class_weights,
    callbacks=callbacks,
)

# ======================
# EVALUATION
# ======================
test_loss, test_acc = model.evaluate(test_data, verbose=0)
y_probs = model.predict(test_data, verbose=0)
y_pred = np.argmax(y_probs, axis=1)
y_true = test_data.classes

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)
report_text = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0,
)
f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

print("\nClassification Report:\n")
print(report_text)
print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")
print(f"Weighted F1: {f1_weighted:.4f} | Macro F1: {f1_macro:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (Lung Dataset)")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=200)
plt.close()

# Multi-Class ROC
y_bin = label_binarize(y_true, classes=list(range(num_classes)))
roc_auc_scores = {}
plt.figure(figsize=(7, 6))
for i, label in enumerate(class_names):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
    score = float(auc(fpr, tpr))
    roc_auc_scores[label] = score
    plt.plot(fpr, tpr, label=f"{label} (AUC={score:.2f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multi-Class ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curve.png", dpi=200)
plt.close()

# Training Curves
acc_all = history_head.history["accuracy"] + history_fine.history["accuracy"]
val_acc_all = history_head.history["val_accuracy"] + history_fine.history["val_accuracy"]
loss_all = history_head.history["loss"] + history_fine.history["loss"]
val_loss_all = history_head.history["val_loss"] + history_fine.history["val_loss"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(acc_all, label="train_acc")
ax1.plot(val_acc_all, label="val_acc")
ax1.set_title("Accuracy")
ax1.legend()
ax2.plot(loss_all, label="train_loss")
ax2.plot(val_loss_all, label="val_loss")
ax2.set_title("Loss")
ax2.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.png", dpi=200)
plt.close()

# Save JSON Metrics Summary
metrics_payload = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_acc),
    "f1_weighted": f1_weighted,
    "f1_macro": f1_macro,
    "roc_auc": roc_auc_scores,
    "confusion_matrix": cm.tolist(),
    "class_indices": test_data.class_indices,
    "classification_report": report_dict,
}
with open(OUT_DIR / "metrics_report.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

# ======================
# GRAD-CAM
# ======================
def make_gradcam_heatmap(img_array, target_model, last_conv_layer_name, pred_index=None):
    grad_model = Model(
        inputs=target_model.inputs,
        outputs=[
            target_model.get_layer(last_conv_layer_name).output,
            target_model.output,
        ],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy(), int(pred_index)


def save_gradcam(img_path: Path, save_path: Path, layer_name: str = "conv5_block3_out"):
    if not img_path.exists():
        print(f"Grad-CAM skipped: '{img_path}' not found.")
        return

    pil_img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.keras.preprocessing.image.img_to_array(pil_img)
    arr_prep = preprocess_input(np.expand_dims(arr.copy(), axis=0))

    heatmap, pred_idx = make_gradcam_heatmap(arr_prep, model, layer_name)
    orig = cv2.imread(str(img_path))
    orig = cv2.resize(orig, (IMG_SIZE, IMG_SIZE))

    hm_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    hm_color = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig, 0.6, hm_color, 0.4, 0)

    cv2.imwrite(str(save_path), overlay)
    print(f"Saved Grad-CAM ({class_names[pred_idx]}) -> {save_path}")


save_gradcam(
    Path("lung_dataset/test/malignant/sample1.jpg"),
    OUT_DIR / "gradcam_sample.png",
)
print(f"All artifacts saved in '{OUT_DIR}/'.")
