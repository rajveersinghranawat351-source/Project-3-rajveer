"""
Skin Disease Detection - Model Training Script
Uses Transfer Learning with ResNet50 (pre-trained on ImageNet)
Dataset: DermNet / ISIC / HAM10000 or similar skin disease dataset

Usage:
    python train_model.py --data_dir /path/to/dataset --epochs 20 --batch_size 32
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
NUM_CLASSES = 23

DISEASE_CLASSES = [
    'Acne and Rosacea',
    'Actinic Keratosis Basal Cell Carcinoma',
    'Atopic Dermatitis',
    'Bullous Disease',
    'Cellulitis Impetigo',
    'Eczema',
    'Exanthems and Drug Eruptions',
    'Hair Loss Alopecia',
    'Herpes HPV and STDs',
    'Light Diseases and Disorders of Pigmentation',
    'Lupus and other Connective Tissue diseases',
    'Melanoma Skin Cancer Nevi and Moles',
    'Nail Fungus and other Nail Disease',
    'Poison Ivy and other Contact Dermatitis',
    'Psoriasis and Lichen Planus',
    'Scabies Lyme Disease and other Infestations',
    'Seborrheic Keratoses and other Benign Tumors',
    'Systemic Disease',
    'Tinea Ringworm Candidiasis',
    'Urticaria Hives',
    'Vascular Tumors',
    'Vasculitis Photos',
    'Warts Molluscum and other Viral Infections'
]

# ─────────────────────────────────────────────
# Data Augmentation
# ─────────────────────────────────────────────
def create_data_generators(data_dir, batch_size=BATCH_SIZE):
    """Create training and validation data generators with augmentation."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=False,
        zoom_range=0.15,
        shear_range=0.1,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=0.2
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_gen, val_gen

# ─────────────────────────────────────────────
# Model Architecture: Transfer Learning
# ─────────────────────────────────────────────
def build_model(base_architecture='resnet50', num_classes=NUM_CLASSES, fine_tune=True):
    """
    Build CNN model using Transfer Learning.

    Args:
        base_architecture: 'resnet50', 'vgg16', or 'mobilenetv2'
        num_classes: Number of output classes
        fine_tune: Whether to unfreeze top layers for fine-tuning
    """

    input_shape = (*IMG_SIZE, 3)

    # Select base model
    if base_architecture == 'resnet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
        fine_tune_at = 140  # Unfreeze from this layer onwards
    elif base_architecture == 'vgg16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
        fine_tune_at = 15
    elif base_architecture == 'mobilenetv2':
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
        fine_tune_at = 100
    else:
        raise ValueError(f"Unknown architecture: {base_architecture}")

    # Freeze all base layers initially
    base_model.trainable = False

    # Build classifier head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Compile for initial training (frozen base)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_accuracy')]
    )

    print(f"\n✅ Model built with {base_architecture.upper()} base")
    print(f"   Total params: {model.count_params():,}")
    print(f"   Trainable params: {sum([np.prod(v.shape) for v in model.trainable_variables]):,}")

    return model, base_model, fine_tune_at

# ─────────────────────────────────────────────
# Training Callbacks
# ─────────────────────────────────────────────
def get_callbacks(model_save_path='model/skin_disease_model.h5'):
    """Define training callbacks."""
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    return [
        callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.CSVLogger('training_log.csv', append=False)
    ]

# ─────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────
def train(data_dir, epochs=EPOCHS, batch_size=BATCH_SIZE, architecture='resnet50'):
    print("=" * 60)
    print("   SKIN DISEASE DETECTION - MODEL TRAINING")
    print("=" * 60)
    print(f"   Architecture : {architecture.upper()}")
    print(f"   Data dir     : {data_dir}")
    print(f"   Image size   : {IMG_SIZE}")
    print(f"   Epochs       : {epochs}")
    print(f"   Batch size   : {batch_size}")
    print("=" * 60)

    # Data generators
    print("\n📂 Loading dataset...")
    train_gen, val_gen = create_data_generators(data_dir, batch_size)
    print(f"   Training samples  : {train_gen.samples:,}")
    print(f"   Validation samples: {val_gen.samples:,}")
    print(f"   Classes found     : {train_gen.num_classes}")

    # Build model
    model, base_model, fine_tune_at = build_model(architecture, train_gen.num_classes)

    # ── Phase 1: Train classifier head (base frozen) ──
    print("\n📌 Phase 1: Training classifier head (frozen base)...")
    cbks = get_callbacks()
    history1 = model.fit(
        train_gen,
        epochs=min(10, epochs // 2),
        validation_data=val_gen,
        callbacks=cbks,
        verbose=1
    )

    # ── Phase 2: Fine-tune top layers ──
    print(f"\n🔓 Phase 2: Fine-tuning top layers (from layer {fine_tune_at})...")
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_accuracy')]
    )

    history2 = model.fit(
        train_gen,
        epochs=epochs,
        initial_epoch=len(history1.history['accuracy']),
        validation_data=val_gen,
        callbacks=cbks,
        verbose=1
    )

    # ── Evaluation ──
    print("\n📊 Evaluating model...")
    loss, acc, top3_acc = model.evaluate(val_gen, verbose=0)
    print(f"   Validation Loss     : {loss:.4f}")
    print(f"   Validation Accuracy : {acc*100:.2f}%")
    print(f"   Top-3 Accuracy      : {top3_acc*100:.2f}%")

    # ── Save class indices ──
    class_indices = {v: k for k, v in train_gen.class_indices.items()}
    with open('model/class_indices.json', 'w') as f:
        json.dump(class_indices, f, indent=2)
    print("\n✅ Class indices saved to model/class_indices.json")

    # ── Plot training curves ──
    plot_history(history1, history2)

    # ── Classification report ──
    print("\n📋 Generating classification report...")
    val_gen.reset()
    y_pred = np.argmax(model.predict(val_gen, verbose=0), axis=1)
    y_true = val_gen.classes
    print(classification_report(y_true, y_pred, target_names=list(train_gen.class_indices.keys())))

    print("\n🎉 Training complete! Model saved to model/skin_disease_model.h5")
    return model, history1, history2

# ─────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────
def plot_history(history1, history2):
    """Plot training and validation accuracy/loss curves."""
    # Combine histories
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']

    epochs_range = range(len(acc))
    phase2_start = len(history1.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Skin Disease Detection - Training History', fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(epochs_range, acc, label='Train Accuracy', color='#4CAF50', linewidth=2)
    axes[0].plot(epochs_range, val_acc, label='Val Accuracy', color='#2196F3', linewidth=2, linestyle='--')
    axes[0].axvline(x=phase2_start, color='orange', linestyle=':', label='Fine-tuning start')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs_range, loss, label='Train Loss', color='#F44336', linewidth=2)
    axes[1].plot(epochs_range, val_loss, label='Val Loss', color='#FF9800', linewidth=2, linestyle='--')
    axes[1].axvline(x=phase2_start, color='orange', linestyle=':', label='Fine-tuning start')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('model/training_history.png', dpi=120, bbox_inches='tight')
    print("📈 Training history plot saved to model/training_history.png")
    plt.close()

# ─────────────────────────────────────────────
# Grad-CAM Visualization
# ─────────────────────────────────────────────
def generate_gradcam(model, img_path, class_idx, layer_name='conv5_block3_out'):
    """Generate Grad-CAM heatmap for model explainability."""
    import cv2

    from PIL import Image as PILImage
    img = PILImage.open(img_path).convert('RGB').resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_tensor = np.expand_dims(img_array, axis=0)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Overlay on original image
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    original = np.uint8(255 * img_array)
    superimposed = cv2.addWeighted(original, 0.6, heatmap_colored, 0.4, 0)

    return superimposed, heatmap

# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Skin Disease Detection Model')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory (with class subfolders)')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--architecture', type=str, default='resnet50',
                        choices=['resnet50', 'vgg16', 'mobilenetv2'],
                        help='Base CNN architecture')
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        architecture=args.architecture
    )
