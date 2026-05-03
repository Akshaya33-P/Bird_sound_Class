"""
CNN+LSTM Hybrid Model for Bird Sound Classification.

Architecture:
    CNN feature extractor (3 Conv blocks with L2 regularization)
    → Reshape to time-series
    → Bidirectional LSTM (2 layers: 128 + 64 units)
    → Dense → Dropout → Softmax

The CNN blocks extract spatial features from the spectrogram,
then the LSTM captures temporal dependencies across time frames.
Bidirectional processing allows the model to leverage both past
and future context in the audio sequence.
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, BatchNormalization,
    Dense, Dropout, Reshape, LSTM, Bidirectional,
    SpatialDropout2D
)
from tensorflow.keras.regularizers import l2

from src.config import NUM_CLASSES, DROPOUT_RATE, LSTM_UNITS


def build_cnn_lstm_model(input_shape, num_classes=NUM_CLASSES,
                         dropout_rate=DROPOUT_RATE, lstm_units=LSTM_UNITS):
    """
    Build a CNN+LSTM hybrid model for audio classification.

    The CNN extracts spatial features from the spectrogram, then the
    output is reshaped into a time-series and processed by a bidirectional
    LSTM to capture temporal patterns in bird calls.

    Architecture diagram:
        Input (128, 216, 1)
          → [Conv2D(32) → BN → Conv2D(32) → BN → MaxPool] × 1
          → [Conv2D(64) → BN → Conv2D(64) → BN → MaxPool] × 1
          → [Conv2D(128) → BN → Conv2D(128) → BN → MaxPool] × 1
          → SpatialDropout2D
          → Permute + Reshape → (time_steps, features)
          → BiLSTM(128) → BiLSTM(64)
          → Dense(128) → Dropout → Dense(64) → Dropout → Softmax(10)

    Args:
        input_shape: Tuple (freq_bins, time_steps, channels)
                     e.g., (128, 216, 1) for Mel spectrogram
        num_classes: Number of output classes (default: 10)
        dropout_rate: Dropout rate for regularization (default: 0.4)
        lstm_units: Number of LSTM units (default: 128)

    Returns:
        Uncompiled Keras Model
    """
    reg = l2(1e-4)
    inputs = Input(shape=input_shape, name='audio_input')

    # ---- CNN Feature Extractor ----

    # Block 1: 32 filters
    x = Conv2D(32, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv1a')(inputs)
    x = BatchNormalization(name='bn1a')(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv1b')(x)
    x = BatchNormalization(name='bn1b')(x)
    x = MaxPooling2D((2, 2), name='pool1')(x)

    # Block 2: 64 filters
    x = Conv2D(64, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv2a')(x)
    x = BatchNormalization(name='bn2a')(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv2b')(x)
    x = BatchNormalization(name='bn2b')(x)
    x = MaxPooling2D((2, 2), name='pool2')(x)

    # Block 3: 128 filters
    x = Conv2D(128, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv3a')(x)
    x = BatchNormalization(name='bn3a')(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same',
               kernel_regularizer=reg, name='conv3b')(x)
    x = BatchNormalization(name='bn3b')(x)
    x = MaxPooling2D((2, 2), name='pool3')(x)

    # Spatial dropout after CNN feature extraction
    x = SpatialDropout2D(0.2, name='spatial_dropout')(x)

    # ---- Reshape for LSTM ----
    # After 3 pooling layers with stride 2:
    #   freq: input_freq // 8
    #   time: input_time // 8
    # Reshape to (time_steps, features) for LSTM
    conv_shape = x.shape
    # Time dimension is axis 2, Features = freq_reduced * num_filters
    time_steps = conv_shape[2]   # reduced time dimension
    features = conv_shape[1] * conv_shape[3]  # freq_reduced * num_filters

    x = tf.keras.layers.Permute((2, 1, 3), name='permute')(x)  # (batch, time, freq, filters)
    x = Reshape((time_steps, features), name='reshape_to_seq')(x)

    # ---- Bidirectional LSTM ----
    x = Bidirectional(
        LSTM(lstm_units, return_sequences=True, dropout=0.3, recurrent_dropout=0.1),
        name='bilstm1'
    )(x)
    x = Bidirectional(
        LSTM(lstm_units // 2, return_sequences=False, dropout=0.3, recurrent_dropout=0.1),
        name='bilstm2'
    )(x)

    # ---- Classification Head ----
    x = Dense(128, activation='relu', kernel_regularizer=reg, name='fc1')(x)
    x = Dropout(dropout_rate, name='dropout1')(x)
    x = Dense(64, activation='relu', kernel_regularizer=reg, name='fc2')(x)
    x = Dropout(dropout_rate * 0.5, name='dropout2')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_Bird_Classifier')
    return model
