"""
Plotting utilities for training/validation loss curves.
"""
import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from typing import List, Dict, Optional


def plot_losses(
    train_losses: List[float],
    val_losses: List[float],
    val_epochs: List[int],
    save_path: str,
    title: str = "Training & Validation Loss",
):
    """
    Plot training loss (every epoch) and validation loss (every N epochs).

    Args:
        train_losses: Training loss per epoch.
        val_losses: Validation loss at validation checkpoints.
        val_epochs: Epoch numbers where validation was performed.
        save_path: Path to save the figure.
        title: Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    epochs = list(range(1, len(train_losses) + 1))
    ax.plot(epochs, train_losses, "b-", label="Train Loss", linewidth=1.5)
    ax.plot(val_epochs, val_losses, "ro-", label="Val Loss", linewidth=1.5, markersize=6)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Loss plot saved to {save_path}")


def plot_detailed_losses(
    train_loss_history: List[Dict[str, float]],
    val_loss_history: List[Dict[str, float]],
    val_epochs: List[int],
    save_path: str,
    model_name: str = "Model",
):
    """
    Plot detailed component losses (for YOLO: obj, box, cls).

    Args:
        train_loss_history: List of dicts with loss components per epoch.
        val_loss_history: List of dicts at validation checkpoints.
        val_epochs: Epoch numbers where validation occurred.
        save_path: Path to save figure.
        model_name: Model name for title.
    """
    # Extract common keys (exclude 'loss_total')
    if not train_loss_history:
        return
    keys = [k for k in train_loss_history[0].keys() if k != "loss_total"]
    if not keys:
        return

    n_plots = len(keys) + 1  # +1 for total loss
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    epochs = list(range(1, len(train_loss_history) + 1))

    # Total loss
    train_total = [d.get("loss_total", sum(d.values())) for d in train_loss_history]
    val_total = [d.get("loss_total", sum(d.values())) for d in val_loss_history]
    axes[0].plot(epochs, train_total, "b-", label="Train")
    axes[0].plot(val_epochs, val_total, "ro-", label="Val")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for i, key in enumerate(keys):
        ax = axes[i + 1]
        train_vals = [d.get(key, 0) for d in train_loss_history]
        val_vals = [d.get(key, 0) for d in val_loss_history]
        ax.plot(epochs, train_vals, "b-", label="Train")
        ax.plot(val_epochs, val_vals, "ro-", label="Val")
        ax.set_title(key.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{model_name} - Loss Components", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Detailed loss plot saved to {save_path}")


def plot_metrics(
    metrics_history: List[Dict],
    val_epochs: List[int],
    save_path: str,
    model_name: str = "Model",
):
    """
    Plot mAP, Precision, F1 over validation epochs.
    """
    if not metrics_history:
        return

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    metric_keys = ["mAP", "mean_IoU", "precision", "f1"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    titles = ["mAP@0.5", "Mean IoU", "Precision", "F1 Score"]

    for ax, key, color, title in zip(axes, metric_keys, colors, titles):
        vals = [m.get(key, 0) for m in metrics_history]
        ax.plot(val_epochs, vals, "o-", color=color, linewidth=2, markersize=6)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    fig.suptitle(f"{model_name} - Validation Metrics", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Metrics plot saved to {save_path}")
