"""Общий научный стиль графиков и сохранение рисунков."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

COLORS = {
    "experiment": "#1A1A1A",
    "model": "#2166AC",
    "train": "#2166AC",
    "validation": "#D55E00",
    "best": "#009E73",
    "grid": "#D9D9D9",
    "section_line": "#404040",
}

VALIDATION_FACE_COLOR = "#FFF6EA"

COMPONENT_LABELS = {
    "U": r"$U$, m/s",
    "V": r"$V$, m/s",
    "RMSU": r"$u'_{\mathrm{rms}}$, m/s",
    "RMSV": r"$v'_{\mathrm{rms}}$, m/s",
}

COMPONENT_TITLES = {
    "U": r"$U$",
    "V": r"$V$",
    "RMSU": r"$u'_{\mathrm{rms}}$",
    "RMSV": r"$v'_{\mathrm{rms}}$",
}


def _ensure_agg_backend() -> None:
    """Переключает Matplotlib на неинтерактивный backend Agg."""
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)


def setup_style() -> None:
    """Настраивает единый стиль Matplotlib для технических отчётов."""
    _ensure_agg_backend()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": COLORS["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.6,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#CCCCCC",
            "lines.linewidth": 1.8,
            "lines.markersize": 4.0,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "pdf.fonttype": 42,
        }
    )


def save_figure(
    fig: Figure,
    output_dir: Path,
    filename: str,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Сохраняет рисунок в заданных форматах и закрывает фигуру.

    Args:
        fig: Объект рисунка Matplotlib.
        output_dir: Каталог сохранения.
        filename: Имя файла без расширения.
        formats: Форматы сохранения (``png`` и/или ``pdf``).
        dpi: Разрешение PNG.

    Returns:
        Список путей к сохранённым файлам.
    """

    _ensure_agg_backend()
    normalized_formats = [str(fmt).lower().lstrip(".") for fmt in formats]
    if not normalized_formats:
        raise ValueError("At least one figure format must be specified")

    unsupported = [fmt for fmt in normalized_formats if fmt not in ("png", "pdf")]
    if unsupported:
        raise ValueError(f"Unsupported figure formats: {unsupported}")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for fmt in normalized_formats:
        path = output_dir / f"{filename}.{fmt}"
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        saved_paths.append(path)

    plt.close(fig)
    return saved_paths
