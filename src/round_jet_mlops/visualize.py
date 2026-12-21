"""Генерация графиков обучения и инференса MultiTaskJetMLP."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.data import load_data
from round_jet_mlops.plotting.fields import plot_fields
from round_jet_mlops.plotting.history import plot_training_history
from round_jet_mlops.plotting.profiles import (
    plot_custom_profile,
    plot_profiles,
    plot_validation_profiles,
)
from round_jet_mlops.plotting.style import setup_style
from round_jet_mlops.predict import (
    load_checkpoint_module,
    resolve_checkpoint_path,
    resolve_project_path,
)


def generate_visualizations(
    run_dir: str | Path,
    checkpoint: str | Path = "best",
    checkpoint_path: str | Path | None = None,
    device: str = "auto",
    visualization_cfg: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Генерирует выбранные категории графиков для существующего запуска.

    Args:
        run_dir: Директория обучения с checkpoint и историей.
        checkpoint: Имя checkpoint (``best``/``last``) или путь.
        checkpoint_path: Явный путь к checkpoint.
        device: Устройство инференса (``auto``/``cpu``/``cuda``).
        visualization_cfg: Конфигурация визуализации.

    Returns:
        Список путей к сохранённым файлам.
    """

    config = dict(visualization_cfg or {})
    run_path = Path(run_dir)
    resolved_checkpoint = resolve_checkpoint_path(
        run_dir=run_path,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
    )
    module, data_cfg, _ = load_checkpoint_module(
        resolved_checkpoint,
        device=device,
    )

    setup_style()

    formats = tuple(str(fmt) for fmt in config.get("formats", ["png"]))
    dpi = int(config.get("dpi", 200))
    figures_root = run_path / "figures"
    saved_paths: list[Path] = []

    plot_profiles_enabled = bool(config.get("plot_profiles", True))
    plot_validation_enabled = bool(config.get("plot_validation", True))
    plot_fields_enabled = bool(config.get("plot_fields", True))
    plot_custom_enabled = bool(config.get("plot_custom_profile", True))

    experimental_df = (
        load_data(data_cfg)
        if plot_profiles_enabled or plot_validation_enabled or plot_fields_enabled
        else None
    )

    if bool(config.get("plot_history", True)):
        saved_paths.extend(
            plot_training_history(
                run_dir=run_path,
                output_dir=figures_root / "history",
                formats=formats,
                dpi=dpi,
            )
        )

    if plot_profiles_enabled:
        if experimental_df is None:
            raise RuntimeError("Experimental data is required for profile plotting")
        profiles_cfg = config.get("profiles", {}) or {}
        saved_paths.extend(
            plot_profiles(
                module=module,
                data_cfg=data_cfg,
                experimental_df=experimental_df,
                output_dir=figures_root / "profiles",
                n_points=int(profiles_cfg.get("n_points", 300)),
                formats=formats,
                dpi=dpi,
            )
        )

    if plot_validation_enabled:
        if experimental_df is None:
            raise RuntimeError("Experimental data is required for validation plotting")
        validation_cfg = config.get("validation", {}) or {}
        saved_paths.extend(
            plot_validation_profiles(
                module=module,
                data_cfg=data_cfg,
                experimental_df=experimental_df,
                output_dir=figures_root / "validation",
                n_points=int(validation_cfg.get("n_points", 300)),
                formats=formats,
                dpi=dpi,
            )
        )

    if plot_fields_enabled:
        if experimental_df is None:
            raise RuntimeError("Experimental data is required for field plotting")
        fields_cfg = config.get("fields", {}) or {}
        saved_paths.extend(
            plot_fields(
                module=module,
                data_cfg=data_cfg,
                experimental_df=experimental_df,
                output_dir=figures_root / "fields",
                n_h=int(fields_cfg.get("n_h", 500)),
                n_x=int(fields_cfg.get("n_x", 300)),
                batch_size=int(fields_cfg.get("batch_size", 20000)),
                h_min_mm=float(fields_cfg.get("h_min_mm", 2.0)),
                h_max_mm=float(fields_cfg.get("h_max_mm", 240.0)),
                formats=formats,
                dpi=dpi,
            )
        )

    if plot_custom_enabled:
        custom_cfg = config.get("custom_profile", {}) or {}
        saved_paths.extend(
            plot_custom_profile(
                module=module,
                data_cfg=data_cfg,
                output_dir=figures_root / "custom",
                re=int(custom_cfg.get("re", 5500)),
                h_mm=float(custom_cfg.get("h_mm", 75.0)),
                n_points=int(custom_cfg.get("n_points", 300)),
                x_D_min=custom_cfg.get("x_D_min"),
                x_D_max=custom_cfg.get("x_D_max"),
                experimental_df=experimental_df,
                formats=formats,
                dpi=dpi,
            )
        )

    return saved_paths


def _resolve_run_directory(cfg: DictConfig) -> Path:
    """Определяет директорию запуска для самостоятельной визуализации."""
    inference_cfg = cfg.inference
    run_dir = inference_cfg.get("run_dir")
    if run_dir is not None:
        return resolve_project_path(run_dir)

    resolved_checkpoint = resolve_checkpoint_path(
        run_dir=None,
        checkpoint=str(cfg.visualization.get("checkpoint", "best")),
        checkpoint_path=inference_cfg.get("checkpoint_path"),
    )
    return resolved_checkpoint.parent


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="visualize",
)
def main(cfg: DictConfig) -> None:
    """CLI-точка входа визуализации по существующему запуску."""
    run_dir = _resolve_run_directory(cfg)
    visualization_cfg = OmegaConf.to_container(cfg.visualization, resolve=True)
    if not isinstance(visualization_cfg, dict):
        raise TypeError("Expected dictionary visualization configuration")

    figure_paths = generate_visualizations(
        run_dir=run_dir,
        checkpoint=str(cfg.visualization.get("checkpoint", "best")),
        checkpoint_path=cfg.inference.get("checkpoint_path"),
        device=str(cfg.inference.device),
        visualization_cfg=visualization_cfg,
    )

    print(f"Figures saved: {len(figure_paths)}")
    for path in figure_paths:
        print(path)


if __name__ == "__main__":
    main()
