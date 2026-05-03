# Real-Time Bird Sound Classification System

A comprehensive deep learning system for real-time bird species identification from audio recordings.

## Features

- **Real-time classification** from microphone or audio file upload
- **Model**: CNN+LSTM hybrid architecture with Mel-spectrogram features
- **Interactive Streamlit UI** with species gallery, predictions, and visualizations
- **Evaluation** with detailed metrics, confusion matrices, and charts
- **10 Indian bird species**: Asian Koel, Black Drongo, Common Myna, House Crow, Indian Peafowl, Oriental Magpie Robin, Red-vented Bulbul, Rose-ringed Parakeet, Spotted Owlet, White-throated Kingfisher

## Project Structure

```
Birds_project/
├── dataset/
│   ├── audio/                  # Bird audio recordings (10 species folders)
│   └── images/                 # Bird images for display
├── src/
│   ├── config.py               # Configuration and constants
│   └──preprocessing.py        # Audio preprocessing and feature
│   ├── data_loader.py
│   ├── models/
│   │   └── cnn_lstm_model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
extraction
│   ├── data_loader.py          # Dataset loading, splitting, caching
│   ├── models/
│   │   └── cnn_lstm_model.py   # CNN+LSTM hybrid architecture
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Evaluation methodology
│   └──predict.py              # Inference module
├── app.py                      # Streamlit web application
├── run_pipeline.py             # End-to-end pipeline runner
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── outputs/                    # Generated outputs
    ├── models/                 # Saved trained models
    ├── plots/                  # Evaluation charts and figures
    └── features/               # Cached extracted features
    
```

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models on Google Colab

Since training is GPU-intensive, we recommend using Google Colab:

1. **Upload the project** to your Google Drive
2. **Open a new Colab notebook** and mount your drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. **Install dependencies**:
   ```python
   !pip install librosa tensorflow scikit-learn tqdm seaborn
   ```
4. **Set the project path and run training**:
   ```python
   import os
   os.environ['BIRD_PROJECT_DIR'] = '/content/drive/MyDrive/Birds_project'
   os.chdir('/content/drive/MyDrive/Birds_project')

   !python run_pipeline.py --epochs 50
   ```
5. The trained models will be saved to `outputs/models/` in your Drive

### 3. Run the Streamlit App Locally

After training is complete (models saved to `outputs/models/`):

```bash
# Install local dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Usage

### Full Pipeline (Training + Evaluation)
```bash
python run_pipeline.py
```

### Skip Training (Use Pre-trained Models)
```bash
python run_pipeline.py --skip-training
```

### Evaluate Only
```bash
python run_pipeline.py --evaluate-only
```

### Custom Training Parameters
```bash
python run_pipeline.py --epochs 30 --batch-size 16 --no-augment
```

## Model Architecture

### CNN+LSTM (Hybrid)
- 3 CNN blocks for spatial feature extraction
- Reshape to time-series representation
- 2-layer bidirectional LSTM (128 + 64 units)
- Dense classification head

Evaluation metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

