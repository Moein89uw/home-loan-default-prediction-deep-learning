from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


def plot_target_distribution(target_counts, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    target_counts.sort_index().plot(kind="bar")
    plt.title("TARGET distribution")
    plt.xlabel("TARGET (0 = non-default, 1 = default)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_roc_curve(y_true, y_prob, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    score = auc(fpr, tpr)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_training_history(history, path_prefix: str | Path) -> None:
    prefix = Path(path_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    hist = history.history

    if "loss" in hist:
        plt.figure(figsize=(6, 4))
        plt.plot(hist.get("loss", []), label="train_loss")
        plt.plot(hist.get("val_loss", []), label="val_loss")
        plt.title("Loss over epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(prefix.with_name(prefix.name + "_loss.png"), dpi=160)
        plt.close()

    auc_key = "auc" if "auc" in hist else None
    val_auc_key = "val_auc" if "val_auc" in hist else None
    if auc_key:
        plt.figure(figsize=(6, 4))
        plt.plot(hist.get(auc_key, []), label="train_auc")
        if val_auc_key:
            plt.plot(hist.get(val_auc_key, []), label="val_auc")
        plt.title("AUC over epochs")
        plt.xlabel("Epoch")
        plt.ylabel("AUC")
        plt.legend()
        plt.tight_layout()
        plt.savefig(prefix.with_name(prefix.name + "_auc.png"), dpi=160)
        plt.close()
