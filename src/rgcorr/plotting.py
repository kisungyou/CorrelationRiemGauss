"""Small plotting utilities shared by the notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def set_notebook_style() -> None:
    """Use a restrained journal-style theme without requiring a TeX install."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.titlelocation": "left",
            "legend.frameon": False,
        }
    )


def matrix_heatmap(ax, matrix: np.ndarray, title: str, labels=None, vlim: float = 1.0):
    """Draw a compact correlation-matrix heatmap."""
    image = ax.imshow(matrix, vmin=-vlim, vmax=vlim, cmap="coolwarm")
    ax.set_title(title, pad=8)
    ticks = np.arange(matrix.shape[0])
    ax.set_xticks(ticks, labels if labels is not None else ticks + 1)
    ax.set_yticks(ticks, labels if labels is not None else ticks + 1)
    for i in ticks:
        for j in ticks:
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    return image
