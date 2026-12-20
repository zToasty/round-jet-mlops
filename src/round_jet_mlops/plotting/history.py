"""Графики истории обучения MultiTaskJetMLP."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round_jet_mlops.plotting.style import COLORS, save_figure, setup_style


def plot_training_history(
    run_dir: Path,
    output_dir: Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Строит графики train/validation loss по шагам оптимизатора.

    Args:
        run_dir: Каталог запуска с ``training_history.csv``.
        output_dir: Каталог сохранения рисунков.
        formats: Форматы сохранения.
        dpi: Разрешение PNG.

    Returns:
        Список путей к сохранённым файлам.
    """

    history_path = run_dir / "training_history.csv"
    if not history_path.is_file():
        raise FileNotFoundError(f"Training history not found: {history_path}")

    history = pd.read_csv(history_path)
    required_columns = [
        "step",
        "train_total",
        "val_total",
        "train_mean",
        "val_mean",
        "train_rms",
        "val_rms",
    ]
    missing = [column for column in required_columns if column not in history.columns]
    if missing:
        raise ValueError(f"Training history lacks columns: {missing}")

    setup_style()

    best_index = history["val_total"].idxmin()
    best_step = int(history.loc[best_index, "step"])

    panels = [
        ("total", "Total loss"),
        ("mean", "Mean loss"),
        ("rms", "RMS loss"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    for ax, (name, title) in zip(axes, panels, strict=True):
        train_values = history[f"train_{name}"].to_numpy(dtype=float)
        val_values = history[f"val_{name}"].to_numpy(dtype=float)
        steps = history["step"].to_numpy(dtype=float)

        ax.plot(
            steps,
            train_values,
            color=COLORS["train"],
            linewidth=1.8,
            label="Train",
        )
        ax.plot(
            steps,
            val_values,
            color=COLORS["validation"],
            linewidth=1.8,
            label="Validation",
        )
        ax.axvline(
            best_step,
            color=COLORS["best"],
            linestyle="--",
            linewidth=1.2,
            label=f"Best val step ({best_step})",
        )

        if np.all(train_values > 0) and np.all(val_values > 0):
            ax.set_yscale("log")

        ax.set_title(title)
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, which="major", alpha=0.5)

    fig.suptitle("MultiTaskMLP training history", fontsize=14, y=1.02)
    fig.tight_layout()
    return save_figure(
        fig=fig,
        output_dir=output_dir,
        filename="training_history",
        formats=formats,
        dpi=dpi,
    )
