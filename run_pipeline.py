import argparse
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import BASE_DIR, OUTPUT_DIR, PLOTS_DIR, MODELS_DIR, ensure_dirs
from src.train import train_all_models
from src.evaluate import run_full_evaluation
from src.predict import predict_from_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    start = time.time()

    print("Project directory:", BASE_DIR)

    if args.test_only:
        print("Running test prediction")
        predict_from_file("sample.wav")
        return

    if args.evaluate_only:
        run_full_evaluation()
        return

    if not args.skip_training:
        train_all_models()
    else:
        print("Skipping training")

    run_full_evaluation()

    end = time.time()
    print("Pipeline complete")
    print("Time:", round(end - start, 2), "seconds")
    print("Models:", MODELS_DIR)
    print("Plots:", PLOTS_DIR)


if __name__ == "__main__":
    main()
