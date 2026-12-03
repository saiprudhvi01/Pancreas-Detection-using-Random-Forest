"""
Pancreas Image Detection Training Script
Uses TensorFlow/Keras CNN for fast training (<10 minutes)
Compatible with Python 3.13.4 and TensorFlow 2.16.1
"""

import os
import json
import numpy as np
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
IMAGES_DIR = os.path.join(BACKEND_DIR, "images")
MODEL_DIR = BASE_DIR

# Configuration
IMG_SIZE = (128, 128)  # Smaller size for faster training
BATCH_SIZE = 32
EPOCHS = 20  # More epochs for better learning
LEARNING_RATE = 0.0005  # Lower learning rate for better convergence

print("=" * 60)
print("Pancreas Image Detection Training")
print("=" * 60)
print(f"TensorFlow Version: {tf.__version__}")
print(f"Images Directory: {IMAGES_DIR}")
print(f"Model Directory: {MODEL_DIR}")
print()

# Load and prepare datasets
print("Loading datasets...")
try:
    train_ds = image_dataset_from_directory(
        IMAGES_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )
    
    val_ds = image_dataset_from_directory(
        IMAGES_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )
    
    class_names = train_ds.class_names
    print(f"Classes found: {class_names}")
    print(f"Training batches: {len(train_ds)}")
    print(f"Validation batches: {len(val_ds)}")
    print()
    
except Exception as e:
    print(f"Error loading datasets: {e}")
    print("Make sure images/positive and images/negative directories exist.")
    exit(1)

# Optimize dataset performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Data augmentation for better generalization
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Build lightweight CNN model
print("Building CNN model...")
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    data_augmentation,
    layers.Rescaling(1./255),
    
    # Convolutional blocks
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Dense layers
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks for efficient training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint(
        os.path.join(MODEL_DIR, 'pancreas_image_model.keras'),
        save_best_only=True,
        monitor='val_accuracy'
    )
]

# Train the model
print("\nStarting training...")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Evaluate the model
print("\n" + "=" * 60)
print("Model Evaluation")
print("=" * 60)
train_loss, train_acc = model.evaluate(train_ds, verbose=0)
val_loss, val_acc = model.evaluate(val_ds, verbose=0)

print(f"Training Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Training Loss: {train_loss:.4f}")
print(f"Validation Loss: {val_loss:.4f}")

# Save training metadata
training_metadata = {
    "model_type": "CNN for Pancreas Image Detection",
    "library": "TensorFlow/Keras",
    "tensorflow_version": tf.__version__,
    "image_size": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs_trained": len(history.history['loss']),
    "classes": class_names,
    "training_accuracy": float(train_acc),
    "validation_accuracy": float(val_acc),
    "training_loss": float(train_loss),
    "validation_loss": float(val_loss),
    "training_date": datetime.now().isoformat(),
    "model_path": "pancreas_image_model.keras"
}

metadata_path = os.path.join(MODEL_DIR, "pancreas_image_metadata.json")
with open(metadata_path, "w") as f:
    json.dump(training_metadata, f, indent=2)

print(f"\nModel saved to: {os.path.join(MODEL_DIR, 'pancreas_image_model.keras')}")
print(f"Metadata saved to: {metadata_path}")
print("\nTraining complete!")
