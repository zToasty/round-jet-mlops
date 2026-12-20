"""Двумерные карты предсказанных полей MultiTaskJetMLP."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from omegaconf import DictConfig

from round_jet_mlops.plotting.profiles import compute_train_section_bounds
from round_jet_mlops.plotting.style import (
    COLORS,
    COMPONENT_LABELS,
    COMPONENT_TITLES,
    save_figure,
    setup_style,
)
from round_jet_mlops.predict import COMPONENTS, predict_dataframe


def _predict_field_batches(
    module: object,
    data_cfg: DictConfig,
    re: int,
    h_values: np.ndarray,
    x_values: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Вычисляет предсказанные поля на двумерной сетке батчами."""
    h_grid, x_grid = np.meshgrid(h_values, x_values)
    h_flat = h_grid.ravel()
    x_flat = x_grid.ravel()
    total = h_flat.size

    arrays = {component: np.empty(total, dtype=float) for component in COMPONENTS}

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = pd.DataFrame(
            {
                "Re": np.full(end - start, int(re), dtype=int),
                "h_mm": h_flat[start:end],
                "x_D": x_flat[start:end],
            }
        )
        predictions = predict_dataframe(module, batch, data_cfg)
        for component in COMPONENTS:
            arrays[component][start:end] = predictions[f"{component}_pred"].to_numpy(dtype=float)

    fields = {component: values.reshape(h_grid.shape) for component, values in arrays.items()}
    return fields, h_grid, x_grid


def plot_fields(
    module: object,
    data_cfg: DictConfig,
    experimental_df: pd.DataFrame,
    output_dir: Path,
    n_h: int = 500,
    n_x: int = 300,
    batch_size: int = 20000,
    h_min_mm: float = 2.0,
    h_max_mm: float = 240.0,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Строит для каждого Re карту предсказанных полей 2×2 с маскированием."""
    if n_h < 2 or n_x < 2:
        raise ValueError("Field grid must contain at least two points per axis")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if float(h_min_mm) >= float(h_max_mm):
        raise ValueError("h_min_mm must be less than h_max_mm")

    setup_style()

    reynolds = sorted(int(value) for value in data_cfg.reynolds)
    diameter_mm = float(data_cfg.diameter_mm)
    measured_sections = sorted(float(value) for value in experimental_df["h_mm"].unique())
    saved_paths: list[Path] = []

    for re in reynolds:
        h_train, left_train, right_train = compute_train_section_bounds(
            experimental_df,
            data_cfg,
            re,
        )
        h_values = np.linspace(float(h_min_mm), float(h_max_mm), int(n_h))
        left_bounds = np.interp(h_values, h_train, left_train)
        right_bounds = np.interp(h_values, h_train, right_train)

        if np.any(left_bounds > right_bounds):
            raise ValueError(f"Invalid measured bounds for Re={re}")

        x_values = np.linspace(
            float(left_bounds.min()),
            float(right_bounds.max()),
            int(n_x),
        )
        fields, _, _ = _predict_field_batches(
            module=module,
            data_cfg=data_cfg,
            re=re,
            h_values=h_values,
            x_values=x_values,
            batch_size=int(batch_size),
        )
        inside = (x_values[:, None] >= left_bounds[None, :]) & (
            x_values[:, None] <= right_bounds[None, :]
        )

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
        h_D_values = h_values / diameter_mm

        for ax, component in zip(axes.flat, COMPONENTS, strict=True):
            field = fields[component]
            masked_field = np.ma.masked_where(~inside, field)

            if component == "V":
                finite_abs = np.abs(field[inside])
                limit = float(np.max(finite_abs)) if finite_abs.size else 1.0
                if limit <= 0.0:
                    limit = 1.0
                norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
                mesh = ax.pcolormesh(
                    h_D_values,
                    x_values,
                    masked_field,
                    shading="auto",
                    cmap="RdBu_r",
                    norm=norm,
                )
            else:
                mesh = ax.pcolormesh(
                    h_D_values,
                    x_values,
                    masked_field,
                    shading="auto",
                    cmap="viridis",
                )

            for index, section_h in enumerate(measured_sections):
                ax.axvline(
                    section_h / diameter_mm,
                    color=COLORS["section_line"],
                    linewidth=0.6,
                    alpha=0.45,
                    label="Experimental sections" if index == 0 else None,
                )

            ax.set_title(COMPONENT_TITLES[component])
            ax.set_xlabel("$h/D$")
            ax.set_ylabel("$x/D$")
            ax.grid(False)
            ax.legend(loc="upper right", fontsize=8.5)

            colorbar = fig.colorbar(mesh, ax=ax, pad=0.02)
            colorbar.set_label(COMPONENT_LABELS[component])

        fig.suptitle(
            f"Predicted fields (MultiTaskMLP), $Re = {re}$",
            fontsize=15,
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.6, w_pad=1.4)
        saved_paths.extend(
            save_figure(
                fig=fig,
                output_dir=output_dir,
                filename=f"fields_Re{re}",
                formats=formats,
                dpi=dpi,
            )
        )

    return saved_paths
