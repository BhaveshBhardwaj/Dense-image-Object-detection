"""Grounding evaluation metrics, size-bucket breakdown, and metric export."""

import csv
import json
import os
from typing import Any

import matplotlib.pyplot as plt
import torch


def compute_grounding_metrics(
    ious: torch.Tensor, gt_boxes_cxcywh: torch.Tensor
) -> dict[str, float]:
    """Compute IoU, multi-threshold accuracy, and dense/size-bucketed Acc@0.5."""
    total = int(ious.numel())
    if total == 0:
        return {
            "mean_iou": 0.0,
            "acc@0.25": 0.0,
            "acc@0.5": 0.0,
            "acc@0.75": 0.0,
            "acc@0.5_small": 0.0,
            "acc@0.5_medium": 0.0,
            "acc@0.5_large": 0.0,
        }

    areas = gt_boxes_cxcywh[:, 2] * gt_boxes_cxcywh[:, 3]
    small_mask = areas < 0.04
    medium_mask = (areas >= 0.04) & (areas < 0.16)
    large_mask = areas >= 0.16

    def _bucket_acc(mask: torch.Tensor) -> float:
        count = int(mask.sum().item())
        if count == 0:
            return 0.0
        return float((ious[mask] > 0.5).float().mean().item())

    return {
        "mean_iou": float(ious.mean().item()),
        "acc@0.25": float((ious > 0.25).float().mean().item()),
        "acc@0.5": float((ious > 0.5).float().mean().item()),
        "acc@0.75": float((ious > 0.75).float().mean().item()),
        "acc@0.5_small": _bucket_acc(small_mask),
        "acc@0.5_medium": _bucket_acc(medium_mask),
        "acc@0.5_large": _bucket_acc(large_mask),
    }


def export_metrics(
    history: list[dict[str, Any]],
    json_path: str = "outputs/metrics.json",
    csv_path: str | None = "outputs/metrics.csv",
    plot_path: str | None = "outputs/training_curves.png",
) -> None:
    """Save training/validation metrics to JSON, CSV, and a summary plot."""
    if not history:
        return

    for path in (json_path, csv_path, plot_path):
        if path:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if csv_path:
        fieldnames = list(history[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    if plot_path:
        steps = list(range(1, len(history) + 1))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(steps, [row["train_loss"] for row in history], marker="o")
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(
            steps, [row["mean_iou"] for row in history], marker="o", label="Mean IoU"
        )
        axes[1].plot(
            steps, [row["acc@0.5"] for row in history], marker="s", label="Acc@0.5"
        )
        axes[1].plot(
            steps,
            [row["acc@0.5_small"] for row in history],
            marker="^",
            label="Acc@0.5 (Small)",
        )
        axes[1].set_title("Validation Grounding Metrics")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
