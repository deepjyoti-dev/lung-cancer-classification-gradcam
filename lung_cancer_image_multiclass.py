
numpy>=1.24.0,<2.0.0
scipy>=1.10.0,<1.14.0
scikit-learn>=1.3.0,<1.7.0
matplotlib>=3.7.0,<3.10.0
seaborn>=0.12.0,<0.14.0
opencv-python-headless>=4.8.0,<4.11.0
tensorflow>=2.14.0,<2.16.0


[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "lung-classifier"
version = "0.1.0"
description = "ResNet50 lung dataset training, evaluation, and Grad-CAM script"
requires-python = ">=3.9,<3.10"
dependencies = [
  "numpy>=1.24.0,<2.0.0",
  "scipy>=1.10.0,<1.14.0",
  "scikit-learn>=1.3.0,<1.7.0",
  "matplotlib>=3.7.0,<3.10.0",
  "seaborn>=0.12.0,<0.14.0",
  "opencv-python-headless>=4.8.0,<4.11.0",
  "tensorflow>=2.14.0,<2.16.0",
]

[tool.setuptools]
py-modules = ["train_lung"]









# -*- coding: utf-8 -*-
"""
Lung Dataset Classification (ResNet50 + Class Weights + Fine-Tuning + Grad-CAM)
Saves:
- outputs/lung_head_best.keras
- outputs/lung_transfer_model.keras
- outputs/metrics_report.json
- outputs/confusion_matrix.png
- outputs/roc_curve.png
- outputs/training_curves.png
- outputs/gradcam_sample.png
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ======================
# DEFAULT CONFIG
# ======================
IMG_SIZE = 224
BATCH = 16
EPOCHS_HEAD = 15
EPOCHS_FINE = 10
SEED = 42

DEFAULT_TRAIN_DIR = Path("lung_dataset/train")
DEFAULT_TEST_DIR = Path("lung_dataset/test")
DEFAULT_OUT_DIR = Path("outputs")
DEFAULT_SAMPLE_IMG = Path("lung_dataset/test/malignant/sample1.jpg")


def build_generators(
    train_dir: Path,
    test_dir: Path,
    img_size: int = IMG_SIZE,
    batch_size: int = BATCH,
    seed: int = SEED,
):
    train_aug_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
    )
    val_raw_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
    )
    test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_aug_gen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        seed=seed,
    )
    val_data = val_raw_gen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=seed,
    )
    test_data = test_gen.flow_from_directory(
        test_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    if train_data.class_indices != test_data.class_indices:
        raise ValueError(
            f"Class index mismatch between train ({train_data.class_indices}) "
            f"and test ({test_data.class_indices})."
        )

    return train_data, val_data, test_data


def build_transfer_model(num_classes: int, img_size: int = IMG_SIZE) -> Tuple[Model, Model]:
    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    inputs = base.input
    x = GlobalAveragePooling2D(name="gap")(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def _find_layer(target_model: tf.keras.Model, layer_name: str):
    try:
        return target_model.get_layer(layer_name)
    except ValueError:
        for layer in target_model.layers:
            if isinstance(layer, tf.keras.Model):
                try:
                    return layer.get_layer(layer_name)
                except ValueError:
                    continue
        raise


def make_gradcam_heatmap(
    img_array: np.ndarray,
    target_model: tf.keras.Model,
    last_conv_layer_name: str,
    pred_index: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    conv_layer = _find_layer(target_model, last_conv_layer_name)

    # Ensure symbolic graph is built before constructing grad_model
    _ = target_model(img_array, training=False)

    grad_model = Model(
        inputs=target_model.inputs,
        outputs=[conv_layer.output, target_model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if isinstance(conv_outputs, (list, tuple)):
            conv_outputs = conv_outputs[0]
        if pred_index is None:
            pred_index = int(tf.argmax(predictions[0]).numpy())
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"Gradients for layer '{last_conv_layer_name}' are None; check model graph connectivity."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy(), int(pred_index)


def save_gradcam(
    model: tf.keras.Model,
    class_names: List[str],
    img_path: Path,
    save_path: Path,
    img_size: int = IMG_SIZE,
    layer_name: str = "conv5_block3_out",
) -> None:
    if not img_path.exists():
        print(f"Grad-CAM skipped: '{img_path}' not found.")
        return

    pil_img = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
    arr = tf.keras.preprocessing.image.img_to_array(pil_img)
    arr_prep = preprocess_input(np.expand_dims(arr.copy(), axis=0))

    heatmap, pred_idx = make_gradcam_heatmap(arr_prep, model, layer_name)
    orig_rgb = np.uint8(np.clip(arr, 0, 255))

    hm_resized = cv2.resize(heatmap, (img_size, img_size))
    hm_color_bgr = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
    hm_color_rgb = cv2.cvtColor(hm_color_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = cv2.addWeighted(orig_rgb, 0.6, hm_color_rgb, 0.4, 0)
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

    cv2.imwrite(str(save_path), overlay_bgr)
    print(f"Saved Grad-CAM ({class_names[pred_idx]}) -> {save_path}")


def plot_artifacts(
    out_dir: Path,
    class_names: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    history_head,
    history_fine,
) -> Dict[str, float]:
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
    plt.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close()

    num_classes = len(class_names)
    roc_auc_scores: Dict[str, float] = {}
    plt.figure(figsize=(7, 6))
    if num_classes == 2:
        pos_idx = 1
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, pos_idx])
        score = float(auc(fpr, tpr))
        roc_auc_scores[class_names[pos_idx]] = score
        plt.plot(fpr, tpr, label=f"{class_names[pos_idx]} (AUC={score:.2f})")
    else:
        y_bin = np.eye(num_classes)[y_true]
        for i, label in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
            score = float(auc(fpr, tpr))
            roc_auc_scores[label] = score
            plt.plot(fpr, tpr, label=f"{label} (AUC={score:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png", dpi=200)
    plt.close()

    acc_all = history_head.history["accuracy"] + history_fine.history["accuracy"]
    val_acc_all = history_head.history["val_accuracy"] + history_fine.history["val_accuracy"]
    loss_all = history_head.history["loss"] + history_fine.history["loss"]
    val_loss_all = history_head.history["val_loss"] + history_fine.history["val_loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(acc_all, label="train_acc")
    ax1.plot(val_acc_all, label="val_acc")
    ax1.axvline(len(history_head.history["accuracy"]) - 1, color="gray", linestyle="--", label="fine-tune start")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax2.plot(loss_all, label="train_loss")
    ax2.plot(val_loss_all, label="val_loss")
    ax2.axvline(len(history_head.history["loss"]) - 1, color="gray", linestyle="--", label="fine-tune start")
    ax2.set_title("Loss")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close()

    return roc_auc_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate ResNet50 lung classifier.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-img", type=Path, default=DEFAULT_SAMPLE_IMG)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs-fine", type=int, default=EPOCHS_FINE)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    train_data, val_data, test_data = build_generators(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    class_names = list(test_data.class_indices.keys())
    num_classes = test_data.num_classes

    classes = np.unique(train_data.classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_data.classes,
    )
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Class Weights:", class_weights)

    model, base = build_transfer_model(num_classes=num_classes, img_size=args.img_size)

    ckpt_head_path = args.out_dir / "lung_head_best.keras"
    ckpt_fine_path = args.out_dir / "lung_transfer_model.keras"

    head_callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
        ModelCheckpoint(str(ckpt_head_path), monitor="val_accuracy", save_best_only=True),
    ]

    history_head = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs_head,
        class_weight=class_weights,
        callbacks=head_callbacks,
    )

    if ckpt_head_path.exists():
        model = tf.keras.models.load_model(ckpt_head_path)
        base = model.get_layer("resnet50") if "resnet50" in [l.name for l in model.layers] else base

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, BatchNormalization):
            layer.trainable = False

    fine_callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        ModelCheckpoint(str(ckpt_fine_path), monitor="val_accuracy", save_best_only=True),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_fine = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs_fine,
        class_weight=class_weights,
        callbacks=fine_callbacks,
    )

    if ckpt_fine_path.exists():
        model = tf.keras.models.load_model(ckpt_fine_path)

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

    roc_auc_scores = plot_artifacts(
        out_dir=args.out_dir,
        class_names=class_names,
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        history_head=history_head,
        history_fine=history_fine,
    )

    cm = confusion_matrix(y_true, y_pred)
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
    with open(args.out_dir / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    save_gradcam(
        model=model,
        class_names=class_names,
        img_path=args.sample_img,
        save_path=args.out_dir / "gradcam_sample.png",
        img_size=args.img_size,
    )
    print(f"All artifacts saved in '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
