"""
visualization.py
================

Plotting utilities. All figures are written to disk (no interactive backend)
so the experiment runs headless on any laptop or CI machine.

Figures produced:
    1. tempo_curve.png      : a single piece's latent tempo curve with notes
                              coloured by ground-truth label.
    2. method_comparison.png: grouped bar chart of metrics for both methods.
    3. confusion_matrices.png: side-by-side confusion matrices.
"""

from __future__ import annotations

import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_generator import LABELS

_LABEL_COLORS = {"mechanical": "#9aa0a6", "stretch": "#d1495b", "compress": "#2e7d8c"}


def plot_tempo_curve(notes: pd.DataFrame, piece_id: int, out_path: str) -> None:
    """Plot one piece's performed tempo with notes coloured by label."""
    piece = notes[notes["piece_id"] == piece_id].sort_values("perf_onset_sec")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        piece["perf_onset_sec"], piece["local_tempo_bpm"],
        color="#444", lw=1.2, alpha=0.6, label="latent tempo (BPM)",
    )
    for lab in LABELS:
        sub = piece[piece["label"] == lab]
        ax.scatter(
            sub["perf_onset_sec"], sub["local_tempo_bpm"],
            s=28, color=_LABEL_COLORS[lab], label=lab, edgecolor="white", lw=0.4,
        )
    ax.set_xlabel("performance time (s)")
    ax.set_ylabel("local tempo (BPM)")
    ax.set_title(f"Expressive timing — piece {piece_id}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_method_comparison(comparison: pd.DataFrame, out_path: str) -> None:
    """Grouped bar chart of headline metrics per method."""
    metrics = ["accuracy", "macro_f1", "expressive_f1"]
    methods = comparison.index.tolist()
    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, method in enumerate(methods):
        vals = [comparison.loc[method, m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=method)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Baseline vs. context-aware model")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrices(
    confusions: Dict[str, pd.DataFrame], out_path: str
) -> None:
    """Side-by-side confusion matrices for each method."""
    n = len(confusions)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4))
    if n == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, confusions.items()):
        im = ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(LABELS, fontsize=8)
        ax.set_title(name)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm.values[i, j]), ha="center", va="center",
                        color="black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Confusion matrices")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    from data_generator import GenConfig, generate_dataset

    os.makedirs("results", exist_ok=True)
    df = generate_dataset(GenConfig(n_pieces=3, seed=7))
    plot_tempo_curve(df, piece_id=0, out_path="results/tempo_curve_demo.png")
    print("Wrote results/tempo_curve_demo.png")
