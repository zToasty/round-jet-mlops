"""Визуализация профилей средней скорости и пульсаций MultiTaskJetMLP."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from round_jet_mlops.data import load_data
from round_jet_mlops.evaluate import compute_regression_metrics
from round_jet_mlops.plotting.style import (
    COLORS,
    COMPONENT_LABELS,
    COMPONENT_TITLES,
    VALIDATION_FACE_COLOR,
    save_figure,
    setup_style,
)
from round_jet_mlops.predict import (
    COMPONENTS,
    generate_grid,
    predict_dataframe,
    warn_out_of_training_range,
)


def _section_kind(h_mm: float, data_cfg: DictConfig) -> str:
    """Определяет принадлежность сечения к Train или Validation."""
    h_value = float(h_mm)
    train_h = {float(value) for value in data_cfg.train_h_mm}
    val_h = {float(value) for value in data_cfg.val_h_mm}

    if h_value in train_h:
        return "Train"

    if h_value in val_h:
        return "Validation"

    return "Other"


def _section_title(h_mm: float, data_cfg: DictConfig) -> str:
    """Формирует заголовок сечения с указанием split."""
    return f"$h = {float(h_mm):g}$ mm ({_section_kind(h_mm, data_cfg)})"


def _select_section(
    experimental_df: pd.DataFrame,
    re: int,
    h_mm: float,
) -> pd.DataFrame:
    """Возвращает экспериментальные строки для заданных Re и h_mm."""
    mask = (experimental_df["Re"].astype(int) == int(re)) & np.isclose(
        experimental_df["h_mm"].astype(float), float(h_mm)
    )
    return experimental_df[mask].sort_values("x_D").copy()


def compute_train_section_bounds(
    experimental_df: pd.DataFrame,
    data_cfg: DictConfig,
    re: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Вычисляет левую и правую границы x/D по обучающим сечениям одного Re."""
    train_h_values = sorted(float(value) for value in data_cfg.train_h_mm)
    h_present: list[float] = []
    left_bounds: list[float] = []
    right_bounds: list[float] = []

    for h_mm in train_h_values:
        subset = _select_section(experimental_df, re, h_mm)
        if subset.empty:
            continue

        h_present.append(h_mm)
        left_bounds.append(float(subset["x_D"].min()))
        right_bounds.append(float(subset["x_D"].max()))

    if not h_present:
        raise ValueError(f"No training sections found for Re={re}")

    return (
        np.asarray(h_present, dtype=float),
        np.asarray(left_bounds, dtype=float),
        np.asarray(right_bounds, dtype=float),
    )


def interpolate_train_bounds(
    experimental_df: pd.DataFrame,
    data_cfg: DictConfig,
    re: int,
    h_mm: float,
) -> tuple[float, float]:
    """Интерполирует границы x/D между соседними обучающими сечениями."""
    h_values, left_bounds, right_bounds = compute_train_section_bounds(
        experimental_df,
        data_cfg,
        re,
    )
    left = float(np.interp(float(h_mm), h_values, left_bounds))
    right = float(np.interp(float(h_mm), h_values, right_bounds))
    return left, right


def plot_profiles(
    module: object,
    data_cfg: DictConfig,
    experimental_df: pd.DataFrame,
    output_dir: Path,
    n_points: int = 300,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Строит 8 рисунков профилей 2×4: Re × компонента."""
    setup_style()

    reynolds = sorted(int(value) for value in data_cfg.reynolds)
    sections = sorted({float(value) for value in (*data_cfg.train_h_mm, *data_cfg.val_h_mm)})

    grid_frames = []
    for re in reynolds:
        for h_mm in sections:
            subset = _select_section(experimental_df, re, h_mm)
            if subset.empty:
                continue

            grid_frames.append(
                generate_grid(
                    re=re,
                    h_mm_values=[h_mm],
                    x_D_min=float(subset["x_D"].min()),
                    x_D_max=float(subset["x_D"].max()),
                    n_points=n_points,
                )
            )

    if not grid_frames:
        raise ValueError("No experimental sections available for profile plotting")

    dense_grid = pd.concat(grid_frames, ignore_index=True)
    dense_predictions = predict_dataframe(module, dense_grid, data_cfg)

    saved_paths: list[Path] = []

    for re in reynolds:
        for component in COMPONENTS:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))

            for ax, h_mm in zip(axes.flat, sections, strict=True):
                subset = _select_section(experimental_df, re, h_mm)
                if subset.empty:
                    ax.set_visible(False)
                    continue

                dense = dense_predictions[
                    (dense_predictions["Re"].astype(int) == re)
                    & np.isclose(dense_predictions["h_mm"].astype(float), h_mm)
                ].sort_values("x_D")

                ax.scatter(
                    subset["x_D"],
                    subset[component],
                    s=18,
                    color=COLORS["experiment"],
                    marker="o",
                    label="Experiment (LDA)",
                    zorder=3,
                )
                ax.plot(
                    dense["x_D"],
                    dense[f"{component}_pred"],
                    color=COLORS["model"],
                    linewidth=1.8,
                    label="MultiTaskMLP",
                    zorder=2,
                )

                is_validation = _section_kind(h_mm, data_cfg) == "Validation"
                ax.set_title(
                    _section_title(h_mm, data_cfg),
                    color=COLORS["validation"] if is_validation else "#1A1A1A",
                    fontweight="bold" if is_validation else "normal",
                )
                if is_validation:
                    ax.set_facecolor(VALIDATION_FACE_COLOR)

                ax.set_xlabel("$x/D$")
                ax.set_ylabel(COMPONENT_LABELS[component])
                ax.grid(True, alpha=0.5)

            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=2,
                bbox_to_anchor=(0.5, 0.965),
            )
            fig.suptitle(
                f"Predicted profiles ({COMPONENT_TITLES[component]}), $Re = {re}$",
                fontsize=15,
                y=0.995,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=1.4, w_pad=1.2)
            saved_paths.extend(
                save_figure(
                    fig=fig,
                    output_dir=output_dir,
                    filename=f"profiles_{component}_Re{re}",
                    formats=formats,
                    dpi=dpi,
                )
            )

    return saved_paths


def plot_validation_profiles(
    module: object,
    data_cfg: DictConfig,
    experimental_df: pd.DataFrame,
    output_dir: Path,
    n_points: int = 300,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Строит компактные валидационные профили 2×2 с MAE и RMSE."""
    setup_style()

    reynolds = sorted(int(value) for value in data_cfg.reynolds)
    val_sections = sorted(float(value) for value in data_cfg.val_h_mm)
    groups = [
        ("mean", ("U", "V")),
        ("rms", ("RMSU", "RMSV")),
    ]

    saved_paths: list[Path] = []

    for re in reynolds:
        for group_name, components in groups:
            fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))

            for row, component in enumerate(components):
                for col, h_mm in enumerate(val_sections):
                    ax = axes[row, col]
                    subset = _select_section(experimental_df, re, h_mm)
                    if subset.empty:
                        ax.set_visible(False)
                        continue

                    dense_grid = generate_grid(
                        re=re,
                        h_mm_values=[h_mm],
                        x_D_min=float(subset["x_D"].min()),
                        x_D_max=float(subset["x_D"].max()),
                        n_points=n_points,
                    )
                    dense_prediction = predict_dataframe(module, dense_grid, data_cfg)

                    point_coordinates = subset[["Re", "h_mm", "x_D"]].copy()
                    point_prediction = predict_dataframe(module, point_coordinates, data_cfg)
                    metrics = compute_regression_metrics(
                        subset[component].to_numpy(dtype=float),
                        point_prediction[f"{component}_pred"].to_numpy(dtype=float),
                    )

                    ax.scatter(
                        subset["x_D"],
                        subset[component],
                        s=20,
                        color=COLORS["experiment"],
                        marker="o",
                        label="Experiment (LDA)",
                        zorder=3,
                    )
                    ax.plot(
                        dense_prediction["x_D"],
                        dense_prediction[f"{component}_pred"],
                        color=COLORS["model"],
                        linewidth=1.9,
                        label="MultiTaskMLP",
                        zorder=2,
                    )
                    ax.set_facecolor(VALIDATION_FACE_COLOR)
                    ax.set_title(
                        f"{COMPONENT_TITLES[component]}, $h = {h_mm:g}$ mm (Validation)",
                        color=COLORS["validation"],
                        fontweight="bold",
                    )
                    ax.set_xlabel("$x/D$")
                    ax.set_ylabel(COMPONENT_LABELS[component])
                    ax.grid(True, alpha=0.5)
                    ax.text(
                        0.04,
                        0.96,
                        f"MAE = {metrics['MAE']:.3f} m/s\nRMSE = {metrics['RMSE']:.3f} m/s",
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=9.5,
                        bbox={
                            "boxstyle": "round,pad=0.3",
                            "facecolor": "white",
                            "edgecolor": "#CCCCCC",
                            "alpha": 0.95,
                        },
                    )

            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=2,
                bbox_to_anchor=(0.5, 0.965),
            )
            title_group = "Mean velocity" if group_name == "mean" else "RMS fluctuations"
            fig.suptitle(
                f"Validation profiles: {title_group}, $Re = {re}$",
                fontsize=15,
                y=0.995,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=1.6, w_pad=1.4)
            saved_paths.extend(
                save_figure(
                    fig=fig,
                    output_dir=output_dir,
                    filename=f"validation_{group_name}_Re{re}",
                    formats=formats,
                    dpi=dpi,
                )
            )

    return saved_paths


def plot_custom_profile(
    module: object,
    data_cfg: DictConfig,
    output_dir: Path,
    re: int = 5500,
    h_mm: float = 75.0,
    n_points: int = 300,
    x_D_min: float | None = None,
    x_D_max: float | None = None,
    experimental_df: pd.DataFrame | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Строит 2×2 профили модели для произвольного сечения без experimental точек."""
    setup_style()

    if x_D_min is None or x_D_max is None:
        if experimental_df is None:
            experimental_df = load_data(data_cfg)
        left_default, right_default = interpolate_train_bounds(
            experimental_df,
            data_cfg,
            re,
            h_mm,
        )
        x_min = left_default if x_D_min is None else float(x_D_min)
        x_max = right_default if x_D_max is None else float(x_D_max)
    else:
        x_min = float(x_D_min)
        x_max = float(x_D_max)

    grid = generate_grid(
        re=re,
        h_mm_values=[h_mm],
        x_D_min=x_min,
        x_D_max=x_max,
        n_points=n_points,
    )
    warn_out_of_training_range(grid, data_cfg)
    predictions = predict_dataframe(module, grid, data_cfg)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    for ax, component in zip(axes.flat, COMPONENTS, strict=True):
        ax.plot(
            predictions["x_D"],
            predictions[f"{component}_pred"],
            color=COLORS["model"],
            linewidth=1.9,
            label="MultiTaskMLP prediction",
        )
        ax.set_title(COMPONENT_TITLES[component])
        ax.set_xlabel("$x/D$")
        ax.set_ylabel(COMPONENT_LABELS[component])
        ax.grid(True, alpha=0.5)
        ax.legend()

    fig.suptitle(
        f"Custom section prediction, $Re = {int(re)}$, $h = {float(h_mm):g}$ mm",
        fontsize=15,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.4, w_pad=1.4)
    filename = f"custom_profile_Re{int(re)}_h{float(h_mm):g}"
    return save_figure(
        fig=fig,
        output_dir=output_dir,
        filename=filename,
        formats=formats,
        dpi=dpi,
    )
