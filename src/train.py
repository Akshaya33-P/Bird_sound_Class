"""
Training Pipeline for Bird Sound Classification.

Trains the CNN+LSTM model with Mel-spectrogram features.

Supports:
- EarlyStopping, ReduceLROnPlateau, ModelCheckpoint callbacks
- Training history saving for later analysis
- Class weight balancing for imbalanced datasets
- Separate test evaluation using dataset/test/
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    MODELS_DIR, PLOTS_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    NUM_CLASSES, SEED, MODEL_CNN_LSTM,
    FEATURE_MEL, MODEL_CONFIGS,
    get_input_shape, ensure_dirs
)
from src.models.cnn_lstm_model import build_cnn_lstm_model
from src.data_loader import load_dataset, load_test_dataset, prepare_splits


def build_model(model_type, input_shape, num_classes=NUM_CLASSES):
    """
    Build and compile a model based on type specification.

    Args:
        model_type: MODEL_CNN_LSTM
        input_shape: Input tensor shape
        num_classes: Number of output classes

    Returns:
        Compiled Keras model
    """
    if model_type == MODEL_CNN_LSTM:
        model = build_cnn_lstm_model(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def get_callbacks(model_name):
    """
    Create training callbacks.

    Args:
        model_name: Name for checkpoint file

    Returns:
        List of Keras callbacks
    """
    ensure_dirs()

    checkpoint_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
    ]
    return callbacks


def train_model(model, X_train, y_train, X_val, y_val,
                model_name, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    Train a single model and save results.

    Args:
        model: Compiled Keras model
        X_train, y_train: Training data
        X_val, y_val: Validation data
        model_name: Name for saving artifacts
        epochs: Number of training epochs
        batch_size: Training batch size

    Returns:
        history: Keras training history object
    """
    ensure_dirs()

    # Convert labels to one-hot
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_val_cat = to_categorical(y_val, NUM_CLASSES)

    # Compute class weights for imbalanced data
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))

    # Callbacks
    callbacks = get_callbacks(model_name)

    print(f"\n{'='*60}")
    print(f"🚀 Training: {model_name}")
    print(f"{'='*60}")
    model.summary()

    # Train
    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )

    # Save final model
    model_path = os.path.join(MODELS_DIR, f"{model_name}_final.keras")
    model.save(model_path)
    print(f"✅ Model saved: {model_path}")

    # Save training history
    history_path = os.path.join(MODELS_DIR, f"{model_name}_history.json")
    hist_dict = {}
    for key, values in history.history.items():
        hist_dict[key] = [float(v) for v in values]
    with open(history_path, 'w') as f:
        json.dump(hist_dict, f, indent=2)
    print(f"✅ History saved: {history_path}")

    return history


def train_all_models(augment=True, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    Train the CNN+LSTM model configuration.

    Uses dataset/audio/ for training+validation (80/20 split).
    Saves test data from dataset/test/ for later evaluation.

    Args:
        augment: Whether to augment training data
        epochs: Number of training epochs
        batch_size: Training batch size

    Returns:
        Dict mapping model_name -> training history
    """
    # Set random seeds
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    histories = {}

    for config in MODEL_CONFIGS:
        model_type = config["model_type"]
        feature_type = config["feature_type"]
        model_name = config["name"]

        print(f"\n{'#'*60}")
        print(f"# Model: {model_name}")
        print(f"# Architecture: {model_type} | Features: {feature_type}")
        print(f"{'#'*60}")

        # Load training dataset with specified features
        X, y, _ = load_dataset(feature_type, augment=augment)

        # Split into train/val (test comes from dataset/test/)
        (X_train, y_train), (X_val, y_val) = prepare_splits(X, y)

        # Also load and save test data from dataset/test/ for evaluation
        print(f"\n📥 Loading test data from dataset/test/...")
        X_test, y_test, test_paths = load_test_dataset(feature_type)
        test_save_path = os.path.join(MODELS_DIR, f"{model_name}_test_data.npz")
        np.savez(test_save_path, X_test=X_test, y_test=y_test)
        print(f"✅ Test data saved: {test_save_path} ({X_test.shape[0]} samples)")

        # Build model
        input_shape = get_input_shape(feature_type)
        model = build_model(model_type, input_shape)

        # Train
        history = train_model(
            model, X_train, y_train, X_val, y_val,
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size
        )

        histories[model_name] = history.history

    print(f"\n{'='*60}")
    print(f"✅ All models trained successfully!")
    print(f"{'='*60}")

    return histories


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train bird classification models")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    train_all_models(
        augment=not args.no_augment,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
