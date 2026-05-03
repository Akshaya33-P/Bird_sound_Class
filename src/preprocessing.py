"""
Audio Preprocessing Module for Bird Sound Classification.

Handles:
- Audio loading and normalization to uniform format
- Silence trimming
- Feature extraction (Mel-spectrogram)
- Audio augmentation (noise injection, time shifting, time stretch, pitch shift)
- Spectrogram visualization
"""

import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    SAMPLE_RATE, DURATION, N_MELS, N_FFT,
    HOP_LENGTH, MAX_TIME_STEPS, FEATURE_MEL
)


# ============================================================================
# AUDIO LOADING
# ============================================================================

def load_audio(file_path, sr=SAMPLE_RATE, duration=DURATION):
    """
    Load an audio file and return the waveform as a numpy array.
    Pads or truncates to ensure uniform length.

    Supports WAV, MP3, FLAC, OGG, and M4A formats via librosa/soundfile.

    Args:
        file_path: Path to the audio file
        sr: Target sample rate (default: 22050 Hz)
        duration: Target duration in seconds (default: 5)

    Returns:
        y: Audio waveform as numpy array (float32)
        sr: Sample rate
    """
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {file_path}. Error: {e}")

    target_length = int(sr * duration)

    # Pad if too short
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        y = y[:target_length]

    return y.astype(np.float32), sr


def trim_silence(y, top_db=25):
    """
    Trim leading and trailing silence from audio signal.

    Args:
        y: Audio waveform
        top_db: Threshold in dB below reference to consider as silence

    Returns:
        Trimmed audio waveform
    """
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return y_trimmed


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_mel_spectrogram(y, sr=SAMPLE_RATE):
    """
    Extract Mel-spectrogram from audio waveform.

    The Mel scale converts frequency using: Mel(f) = 2595 × log10(1 + f/700)
    This mimics the human auditory system's perception of pitch.

    Args:
        y: Audio waveform
        sr: Sample rate

    Returns:
        Mel-spectrogram in dB scale, shape (N_MELS, MAX_TIME_STEPS)
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or truncate time axis to fixed length
    if mel_db.shape[1] < MAX_TIME_STEPS:
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, MAX_TIME_STEPS - mel_db.shape[1])),
            mode='constant'
        )
    else:
        mel_db = mel_db[:, :MAX_TIME_STEPS]

    return mel_db


def normalize_features(features):
    """
    Normalize features to zero mean and unit variance.

    Args:
        features: Feature array (2D)

    Returns:
        Normalized feature array
    """
    mean = np.mean(features)
    std = np.std(features)
    if std < 1e-8:
        return features - mean
    return (features - mean) / std


def extract_features(file_path, feature_type=FEATURE_MEL):
    """
    Complete feature extraction pipeline for a single audio file.

    Steps:
    1. Load audio at 22050 Hz, 5 seconds
    2. Trim silence
    3. Re-pad to fixed length
    4. Extract features (Mel-spectrogram)
    5. Normalize

    Args:
        file_path: Path to audio file
        feature_type: FEATURE_MEL

    Returns:
        Normalized feature array, shape (N_MELS, MAX_TIME_STEPS)
    """
    # Load audio
    y, sr = load_audio(file_path)

    # Trim silence
    y = trim_silence(y)

    # Re-pad after trimming to ensure consistent length
    target_length = int(sr * DURATION)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        y = y[:target_length]

    # Extract features based on type
    if feature_type == FEATURE_MEL:
        features = extract_mel_spectrogram(y, sr)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

    # Normalize
    features = normalize_features(features)

    return features


# ============================================================================
# AUDIO AUGMENTATION
# ============================================================================

def augment_audio(y, sr=SAMPLE_RATE):
    """
    Apply data augmentation to an audio waveform.
    Returns a list of augmented versions.

    Augmentations applied:
    1. Gaussian noise injection
    2. Time shifting (circular shift)
    3. Time stretching (slightly faster)
    4. Pitch shifting (up by 2 semitones)

    Args:
        y: Original audio waveform
        sr: Sample rate

    Returns:
        List of augmented audio waveforms
    """
    target_length = len(y)
    augmented = []

    # 1. Noise injection (mild)
    noise_factor = 0.005
    noise = np.random.normal(0, noise_factor, target_length)
    y_noisy = y + noise
    augmented.append(y_noisy.astype(np.float32))

    # 2. Time shifting (circular roll by random amount)
    shift = int(np.random.uniform(-0.2, 0.2) * target_length)
    y_shifted = np.roll(y, shift)
    augmented.append(y_shifted.astype(np.float32))

    # 3. Time stretch (1.1x speed)
    try:
        y_stretch = librosa.effects.time_stretch(y, rate=1.1)
        if len(y_stretch) > target_length:
            y_stretch = y_stretch[:target_length]
        else:
            y_stretch = np.pad(y_stretch, (0, target_length - len(y_stretch)))
        augmented.append(y_stretch.astype(np.float32))
    except Exception:
        pass  # Skip if augmentation fails

    # 4. Pitch shift (+2 semitones)
    try:
        y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
        if len(y_pitch) > target_length:
            y_pitch = y_pitch[:target_length]
        else:
            y_pitch = np.pad(y_pitch, (0, target_length - len(y_pitch)))
        augmented.append(y_pitch.astype(np.float32))
    except Exception:
        pass  # Skip if augmentation fails

    return augmented


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def get_waveform(file_path, sr=SAMPLE_RATE, duration=DURATION):
    """Load audio and return waveform for visualization."""
    y, sr = load_audio(file_path, sr=sr, duration=duration)
    return y, sr


def get_spectrogram_image(file_path, feature_type=FEATURE_MEL):
    """Extract features and return as a 2D array for visualization."""
    return extract_features(file_path, feature_type)
