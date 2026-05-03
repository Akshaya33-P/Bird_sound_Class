import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.models import load_model

from src.config import MODELS_DIR, PLOTS_DIR, CLASS_NAMES, MODEL_CONFIGS, ensure_dirs
from src.data_loader import load_test_dataset


def evaluate_single_model(model_name):
    model_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")
    model = load_model(model_path)

    X_test, y_test, _ = load_test_dataset()

    preds = model.predict(X_test)
    y_pred = np.argmax(preds, axis=1)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average='weighted'),
        "recall": recall_score(y_test, y_pred, average='weighted'),
        "f1": f1_score(y_test, y_pred, average='weighted'),
        "y_true": y_test,
        "y_pred": y_pred
    }


def plot_confusion(y_true, y_pred, model_name):
    ensure_dirs()
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True)
    plt.title("Confusion Matrix")

    path = os.path.join(PLOTS_DIR, f"{model_name}_cm.png")
    plt.savefig(path)
    plt.close()


def run_full_evaluation():
    results = {}

    for config in MODEL_CONFIGS:
        name = config["name"]
        print("Evaluating:", name)

        res = evaluate_single_model(name)
        results[name] = res

        print("Accuracy:", res["accuracy"])

        plot_confusion(res["y_true"], res["y_pred"], name)

    return results
