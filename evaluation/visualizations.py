from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve


def save_training_history(history: dict, output_dir: str | Path, model_name: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="validation")
    axes[1].set_title("Loss")
    axes[1].legend()
    fig.tight_layout()
    path = output_dir / f"{model_name}_training.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_confusion_matrix(matrix: list, output_dir: str | Path, model_name: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} Confusion Matrix")
    fig.tight_layout()
    path = output_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_roc_curve(y_true: np.ndarray, y_score: np.ndarray, output_dir: str | Path, model_name: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"{model_name} ROC Curve")
    fig.tight_layout()
    path = output_dir / f"{model_name}_roc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
