"""
Prediction Module for Bird Sound Classification.

Supports:
- Single audio file prediction with top-k results
- Real-time microphone input prediction
- Batch prediction on test directory
- Bird image mapping
"""

import os
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import load_model

from src.config import (
    MODELS_DIR, IMAGES_DIR, CLASS_NAMES, CLASS_DISPLAY_NAMES,
    BIRD_IMAGES, NUM_CLASSES, SAMPLE_RATE, DURATION,
    FEATURE_MEL, MODEL_CONFIGS,
    get_input_shape
)
from src.preprocessing import extract_features, load_audio, trim_silence


def get_model_path(model_name):
    """Get the path to a trained model file."""
    best_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")
    final_path = os.path.join(MODELS_DIR, f"{model_name}_final.keras")

    if os.path.exists(best_path):
        return best_path
    elif os.path.exists(final_path):
        return final_path
    else:
        return None


def load_trained_model(model_name):
    """
    Load a trained model by name.

    Args:
        model_name: 'cnn_lstm_mel'

    Returns:
        Loaded Keras model
    """
    model_path = get_model_path(model_name)
    if model_path is None:
        raise FileNotFoundError(
            f"No trained model found for '{model_name}'. "
            f"Expected at {MODELS_DIR}/{model_name}_best.keras"
        )
    return load_model(model_path)


def get_feature_type_for_model(model_name):
    """Determine the feature type from model name."""
    for config in MODEL_CONFIGS:
        if config['name'] == model_name:
            return config['feature_type']
    return FEATURE_MEL

def predict_from_file(file_path, model_name='cnn_lstm_mel', top_k=3):

    # Load model automatically
    model = load_trained_model(model_name)

    # Feature type
    feature_type = get_feature_type_for_model(model_name)

    # Extract features
    features = extract_features(file_path, feature_type)

    # Prepare input
    X = features[np.newaxis, ..., np.newaxis]

    # Predict
    proba = model.predict(X, verbose=0)[0]

    # Top-k
    top_indices = np.argsort(proba)[::-1][:top_k]

    predictions = []
    for idx in top_indices:
        species = CLASS_NAMES[idx]
        display_name = CLASS_DISPLAY_NAMES.get(species, species)
        confidence = float(proba[idx])
        predictions.append((species, display_name, confidence))

    # Load waveform
    y, sr = load_audio(file_path)

    return {
        'predictions': predictions,
        'spectrogram': features,
        'waveform': y,
        'sample_rate': sr,
        'all_probabilities': {
            CLASS_NAMES[i]: float(proba[i]) for i in range(NUM_CLASSES)
        },
    }

def predict_from_audio_array(audio_array, sr=SAMPLE_RATE, model_name='cnn_lstm_mel', top_k=3):
    """
    Predict bird species from a raw audio numpy array.
    Used for real-time microphone input.

    Args:
        audio_array: 1D numpy array of audio samples
        sr: Sample rate of the audio
        model_name: Name of the trained model
        top_k: Number of top predictions

    Returns:
        Same format as predict_from_file
    """
    from src.preprocessing import (
        extract_mel_spectrogram,
        normalize_features, trim_silence
    )

    model = load_trained_model(model_name)
    feature_type = get_feature_type_for_model(model_name)

    # Ensure correct length
    target_length = int(sr * DURATION)
    if len(audio_array) < target_length:
        audio_array = np.pad(audio_array, (0, target_length - len(audio_array)))
    else:
        audio_array = audio_array[:target_length]

    # Trim silence
    audio_array = trim_silence(audio_array)
    if len(audio_array) < target_length:
        audio_array = np.pad(audio_array, (0, target_length - len(audio_array)))
    else:
        audio_array = audio_array[:target_length]

    if feature_type == FEATURE_MEL:
        features = extract_mel_spectrogram(audio_array, sr)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    features = normalize_features(features)

    # Predict
    X = features[np.newaxis, ..., np.newaxis]
    proba = model.predict(X, verbose=0)[0]

    top_indices = np.argsort(proba)[::-1][:top_k]
    predictions = []
    for idx in top_indices:
        species = CLASS_NAMES[idx]
        display_name = CLASS_DISPLAY_NAMES.get(species, species)
        confidence = float(proba[idx])
        predictions.append((species, display_name, confidence))

    return {
        'predictions': predictions,
        'spectrogram': features,
        'waveform': audio_array,
        'sample_rate': sr,
        'all_probabilities': {CLASS_NAMES[i]: float(proba[i]) for i in range(NUM_CLASSES)},
    }


def get_bird_image_path(species_name):
    """
    Get the image file path for a given species.

    Args:
        species_name: Internal species name (e.g., 'asian_koel')

    Returns:
        Absolute path to the bird image, or None if not found
    """
    image_name = BIRD_IMAGES.get(species_name)
    if image_name is None:
        return None

    image_path = os.path.join(IMAGES_DIR, image_name)
    if os.path.exists(image_path):
        return image_path
    return None


def get_available_models():
    """
    Get list of available (trained) models.

    Returns:
        List of model name strings that have saved weights
    """
    available = []
    for config in MODEL_CONFIGS:
        name = config['name']
        if get_model_path(name) is not None:
            available.append(name)
    return available


def get_model_display_name(model_name):
    """Get a human-readable name for a model."""
    display = {
        'cnn_lstm_mel': 'CNN+LSTM + Mel-Spectrogram',
    }
    return display.get(model_name, model_name)
