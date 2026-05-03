import os

BASE_DIR = os.environ.get(
    "BIRD_PROJECT_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
TEST_DIR = os.path.join(DATASET_DIR, "test")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")

SAMPLE_RATE = 22050
DURATION = 5
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
MAX_TIME_STEPS = 216

BATCH_SIZE = 32
EPOCHS = 50

CLASS_NAMES = [
    "asian_koel", "black_drongo", "common_myna", "house_crow",
    "indian_peafowl", "oriental_magpie_robin", "red_vented_bulbul",
    "rose_ringed_parakeet", "spotted_owlet", "white_throated_kingfisher"
]

NUM_CLASSES = len(CLASS_NAMES)

FEATURE_MEL = "mel_spectrogram"

MODEL_CONFIGS = [
    {"name": "cnn_lstm_mel", "feature_type": FEATURE_MEL}
]

def ensure_dirs():
    for d in [OUTPUT_DIR, MODELS_DIR, PLOTS_DIR, FEATURES_DIR]:
        os.makedirs(d, exist_ok=True)
