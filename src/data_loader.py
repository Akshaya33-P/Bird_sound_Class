"""
Data Loading Module for Bird Sound Classification.

Handles:
- Walking the training audio dataset directory (dataset/audio/)
- Walking the test audio dataset directory (dataset/test/)
- Extracting features for all files
- Splitting training data into train/validation sets
- Optional data augmentation
- Caching features to disk for faster reloading
"""

import os
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.config import (
    AUDIO_DIR, TEST_DIR, FEATURES_DIR, CLASS_NAMES, NUM_CLASSES,
    TRAIN_RATIO, VAL_RATIO, SEED, SAMPLE_RATE, DURATION,
    FEATURE_MEL, ensure_dirs
)
from src.preprocessing import (
    extract_features, load_audio, trim_silence,
    extract_mel_spectrogram, normalize_features,
    augment_audio
)


def load_dataset(feature_type, augment=False, use_cache=True):
    """
    Load the training dataset from dataset/audio/ and extract features.

    Args:
        feature_type: FEATURE_MEL
        augment: Whether to apply data augmentation to training samples
        use_cache: Whether to use cached features if available

    Returns:
        X: Feature array, shape (n_samples, N_MELS, MAX_TIME_STEPS, 1)
        y: Label array, shape (n_samples,)
        class_names: List of class names
    """
    ensure_dirs()

    # Check for cached features
    cache_suffix = f"{'aug_' if augment else ''}{feature_type}"
    cache_x = os.path.join(FEATURES_DIR, f"X_{cache_suffix}.npy")
    cache_y = os.path.join(FEATURES_DIR, f"y_{cache_suffix}.npy")

    if use_cache and os.path.exists(cache_x) and os.path.exists(cache_y):
        print(f"Loading cached features: {cache_suffix}")
        X = np.load(cache_x)
        y = np.load(cache_y)
        return X, y, CLASS_NAMES

    print(f"Extracting {feature_type} features from training audio files...")

    X_list = []
    y_list = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(AUDIO_DIR, class_name)
        if not os.path.isdir(class_dir):
            print(f"Directory not found: {class_dir}")
            continue

        audio_files = [
            f for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))
        ]

        print(f"{class_name}: {len(audio_files)} files")

        for fname in tqdm(audio_files, desc=f"  {class_name}", leave=False):
            file_path = os.path.join(class_dir, fname)
            try:
                # Extract features from original audio
                features = extract_features(file_path, feature_type)
                X_list.append(features)
                y_list.append(class_idx)

                # Apply augmentation
                if augment:
                    y_wav, sr = load_audio(file_path)
                    y_wav = trim_silence(y_wav)
                    target_length = int(sr * DURATION)
                    if len(y_wav) < target_length:
                        y_wav = np.pad(y_wav, (0, target_length - len(y_wav)))
                    else:
                        y_wav = y_wav[:target_length]

                    aug_waveforms = augment_audio(y_wav, sr)
                    for aug_y in aug_waveforms:
                        if feature_type == FEATURE_MEL:
                            aug_feat = extract_mel_spectrogram(aug_y, sr)
                        else:
                            raise ValueError(f"Unknown feature type: {feature_type}")
                        aug_feat = normalize_features(aug_feat)
                        X_list.append(aug_feat)
                        y_list.append(class_idx)

            except Exception as e:
                print(f"Error processing {fname}: {e}")
                continue

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    # Add channel dimension for CNN: (n, freq, time) -> (n, freq, time, 1)
    X = X[..., np.newaxis]

    # Cache to disk
    np.save(cache_x, X)
    np.save(cache_y, y)
    print(f"Features cached: X={X.shape}, y={y.shape}")

    return X, y, CLASS_NAMES


def load_test_dataset(feature_type=FEATURE_MEL):
    """
    Load the test dataset from dataset/test/ and extract features.

    The test directory contains species subfolders, each with audio files.

    Args:
        feature_type: FEATURE_MEL

    Returns:
        X_test: Feature array, shape (n_samples, N_MELS, MAX_TIME_STEPS, 1)
        y_test: Label array, shape (n_samples,)
        file_paths: List of file paths for each sample
    """
    ensure_dirs()

    # Check cache
    cache_x = os.path.join(FEATURES_DIR, f"X_test_{feature_type}.npy")
    cache_y = os.path.join(FEATURES_DIR, f"y_test_{feature_type}.npy")

    if os.path.exists(cache_x) and os.path.exists(cache_y):
        print(f"Loading cached test features")
        X = np.load(cache_x)
        y = np.load(cache_y)
        # Reconstruct file paths (not cached, but we still return them)
        file_paths = _get_test_file_paths()
        return X, y, file_paths

    print(f"Extracting {feature_type} features from test audio files...")

    X_list = []
    y_list = []
    file_paths = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(class_dir):
            print(f"Test directory not found: {class_dir}")
            continue

        audio_files = [
            f for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))
        ]

        print(f"{class_name}: {len(audio_files)} test files")

        for fname in tqdm(audio_files, desc=f"  {class_name}", leave=False):
            file_path = os.path.join(class_dir, fname)
            try:
                features = extract_features(file_path, feature_type)
                X_list.append(features)
                y_list.append(class_idx)
                file_paths.append(file_path)
            except Exception as e:
                print(f"Error processing test file {fname}: {e}")
                continue

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    # Add channel dimension
    X = X[..., np.newaxis]

    # Cache
    np.save(cache_x, X)
    np.save(cache_y, y)
    print(f"Test features cached: X={X.shape}, y={y.shape}")

    return X, y, file_paths


def _get_test_file_paths():
    """Get ordered list of test file paths (for cache reload)."""
    file_paths = []
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        audio_files = [
            f for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))
        ]
        for fname in audio_files:
            file_paths.append(os.path.join(class_dir, fname))
    return file_paths


def prepare_splits(X, y, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=SEED):
    """
    Split dataset into train and validation sets (stratified by class).

    Test data comes separately from dataset/test/, so we only split
    training data into train + validation.

    Args:
        X: Features array
        y: Labels array
        train_ratio: Fraction for training (default 0.80)
        val_ratio: Fraction for validation (default 0.20)
        seed: Random seed for reproducibility

    Returns:
        (X_train, y_train), (X_val, y_val)
    """
    assert abs(train_ratio + val_ratio - 1.0) < 1e-6, \
        "Train + val ratios must sum to 1.0"

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=val_ratio,
        random_state=seed,
        stratify=y
    )

    print(f"Dataset split:")
    print(f"   Train: {X_train.shape[0]} samples ({train_ratio*100:.0f}%)")
    print(f"   Val:   {X_val.shape[0]} samples ({val_ratio*100:.0f}%)")

    return (X_train, y_train), (X_val, y_val)


def get_class_distribution(y, class_names=CLASS_NAMES):
    """
    Get the class distribution of a label array.

    Returns:
        Dict mapping class_name -> count
    """
    unique, counts = np.unique(y, return_counts=True)
    dist = {}
    for idx, count in zip(unique, counts):
        dist[class_names[idx]] = int(count)
    return dist
