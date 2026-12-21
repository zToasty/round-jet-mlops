"""Тесты научной визуализации результатов MultiTaskJetMLP."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from hydra import compose, initialize_config_dir
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig

from round_jet_mlops.plotting.history import plot_training_history
from round_jet_mlops.plotting.style import setup_style
from round_jet_mlops.train import run_training
from round_jet_mlops.visualize import generate_visualizations

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENT_NAME = "round-jet-multitask-viz-test"


def _compose_cfg(overrides: list[str] | None = None) -> DictConfig:
    """Собирает конфигурацию Hydra для тестов визуализации."""
    base_overrides = [
        "training.accelerator=cpu",
        "training.precision=64-true",
        "training.seed=42",
        "evaluation.device=cpu",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[*base_overrides, *(overrides or [])],
        )


def _configure_small_visualization(cfg: DictConfig) -> None:
    """Уменьшает сетки визуализации для быстрых тестов."""
    cfg.visualization.profiles.n_points = 25
    cfg.visualization.validation.n_points = 25
    cfg.visualization.fields.n_h = 20
    cfg.visualization.fields.n_x = 16
    cfg.visualization.fields.batch_size = 100
    cfg.visualization.custom_profile.n_points = 25


def _small_visualization_cfg() -> dict[str, object]:
    """Возвращает конфигурацию визуализации с малыми сетками."""
    return {
        "enabled": True,
        "checkpoint": "best",
        "dpi": 150,
        "formats": ["png"],
        "log_artifacts": True,
        "plot_history": True,
        "plot_profiles": True,
        "plot_validation": True,
        "plot_fields": True,
        "plot_custom_profile": True,
        "profiles": {"n_points": 25},
        "validation": {"n_points": 25},
        "fields": {
            "n_h": 20,
            "n_x": 16,
            "batch_size": 100,
            "h_min_mm": 2.0,
            "h_max_mm": 240.0,
        },
        "custom_profile": {
            "re": 5500,
            "h_mm": 75.0,
            "n_points": 25,
            "x_D_min": None,
            "x_D_max": None,
        },
    }


def _train_small_checkpoint(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    *,
    data_path: Path | None = None,
) -> Path:
    """Обучает короткий checkpoint без MLflow и визуализации."""
    if data_path is None:
        data_path = tmp_path / "profile_statistics.csv"
        sample_df.to_csv(data_path, index=False)

    cfg = _compose_cfg(
        overrides=[
            "training.n_steps=2",
            "training.log_every=100",
            "tracking.enabled=false",
            "evaluation.enabled=false",
            "visualization.enabled=false",
        ]
    )
    cfg.data.dataset_path = str(data_path)
    run_dir = tmp_path / "run"
    run_training(cfg, run_dir)
    return run_dir


def test_generate_all_visualizations_and_style(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет генерацию всех категорий рисунков, стиль и закрытие фигур."""
    run_dir = _train_small_checkpoint(tmp_path, sample_df)
    setup_style()
    assert matplotlib.get_backend().lower() == "agg"

    figure_paths = generate_visualizations(
        run_dir=run_dir,
        checkpoint="best",
        device="cpu",
        visualization_cfg=_small_visualization_cfg(),
    )

    figures_root = run_dir / "figures"
    relative_paths = {path.relative_to(figures_root).as_posix() for path in figure_paths}

    expected_profiles = {
        f"profiles/profiles_{component}_Re{re}.png"
        for re in (5500, 11000)
        for component in ("U", "V", "RMSU", "RMSV")
    }
    expected_validation = {
        f"validation/validation_{group}_Re{re}.png"
        for re in (5500, 11000)
        for group in ("mean", "rms")
    }
    expected_fields = {f"fields/fields_Re{re}.png" for re in (5500, 11000)}
    expected = {
        "history/training_history.png",
        "custom/custom_profile_Re5500_h75.png",
        *expected_profiles,
        *expected_validation,
        *expected_fields,
    }
    assert relative_paths == expected
    assert all(path.is_file() and path.stat().st_size > 0 for path in figure_paths)
    assert plt.get_fignums() == []
    assert not list(figures_root.rglob("*.csv"))

    selected_paths = generate_visualizations(
        run_dir=run_dir,
        checkpoint="last",
        device="cpu",
        visualization_cfg={
            "formats": ["png", "pdf"],
            "dpi": 150,
            "plot_history": True,
            "plot_profiles": False,
            "plot_validation": False,
            "plot_fields": False,
            "plot_custom_profile": False,
        },
    )
    assert {path.name for path in selected_paths} == {
        "training_history.png",
        "training_history.pdf",
    }

    pdf_dir = tmp_path / "history_pdf"
    pdf_paths = plot_training_history(
        run_dir=run_dir,
        output_dir=pdf_dir,
        formats=("png", "pdf"),
        dpi=150,
    )
    assert {path.suffix for path in pdf_paths} == {".png", ".pdf"}


def test_visualization_disabled_and_auto_mlflow_artifacts(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет отключение визуализации и автозагрузку графиков в MLflow."""
    data_path = tmp_path / "profile_statistics.csv"
    sample_df.to_csv(data_path, index=False)
    db_path = tmp_path / "mlruns" / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    disabled_cfg = _compose_cfg(
        overrides=[
            "training.n_steps=1",
            "training.log_every=100",
            "tracking.enabled=false",
            "evaluation.enabled=false",
            "visualization.enabled=false",
        ]
    )
    disabled_cfg.data.dataset_path = str(data_path)
    disabled_run = tmp_path / "disabled_run"
    run_training(disabled_cfg, disabled_run)
    assert not (disabled_run / "figures").exists()

    auto_cfg = _compose_cfg(
        overrides=[
            "training.n_steps=2",
            "training.log_every=100",
            "tracking.enabled=true",
            f"tracking.experiment_name={EXPERIMENT_NAME}",
            "tracking.run_name=auto_viz_run",
            "evaluation.enabled=true",
            "visualization.enabled=true",
        ]
    )
    auto_cfg.data.dataset_path = str(data_path)
    auto_cfg.tracking.tracking_uri = tracking_uri
    _configure_small_visualization(auto_cfg)
    auto_run = tmp_path / "auto_run"

    run_training(auto_cfg, auto_run)

    assert (auto_run / "figures" / "history" / "training_history.png").is_file()
    assert (auto_run / "figures" / "profiles" / "profiles_U_Re5500.png").is_file()
    assert (auto_run / "figures" / "validation" / "validation_mean_Re5500.png").is_file()
    assert (auto_run / "figures" / "fields" / "fields_Re5500.png").is_file()
    assert (auto_run / "figures" / "custom" / "custom_profile_Re5500_h75.png").is_file()

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"

    def list_all_artifacts(run_id: str, path: str | None = None) -> list[str]:
        paths: list[str] = []
        for info in client.list_artifacts(run_id, path):
            if info.is_dir:
                paths.extend(list_all_artifacts(run_id, info.path))
            else:
                paths.append(info.path.replace("\\", "/"))
        return paths

    artifacts = set(list_all_artifacts(run.info.run_id))
    assert "figures/history/training_history.png" in artifacts
    assert "figures/profiles/profiles_U_Re5500.png" in artifacts
    assert "figures/validation/validation_mean_Re5500.png" in artifacts
    assert "figures/fields/fields_Re5500.png" in artifacts
    assert "figures/custom/custom_profile_Re5500_h75.png" in artifacts
    assert "metrics.csv" in artifacts
    assert "metrics_summary.csv" in artifacts
    assert "predictions.csv" not in artifacts
    assert not any("profile_statistics" in name for name in artifacts)
    assert plt.get_fignums() == []


def test_history_only_visualization_does_not_require_dataset(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет, что график истории строится без исходного CSV и DVC."""
    run_dir = _train_small_checkpoint(tmp_path, sample_df)
    dataset_path = tmp_path / "profile_statistics.csv"
    dataset_path.unlink()
    assert not dataset_path.exists()

    figure_paths = generate_visualizations(
        run_dir=run_dir,
        checkpoint="best",
        device="cpu",
        visualization_cfg={
            "formats": ["png"],
            "dpi": 150,
            "plot_history": True,
            "plot_profiles": False,
            "plot_validation": False,
            "plot_fields": False,
            "plot_custom_profile": False,
        },
    )

    assert {path.name for path in figure_paths} == {"training_history.png"}
    assert figure_paths[0].is_file()
    assert not dataset_path.exists()
