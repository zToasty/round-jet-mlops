"""Тесты UX обучения: progress bar, сводка и сообщения checkpoint."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from round_jet_mlops import callbacks as callbacks_module
from round_jet_mlops.train import format_training_summary, run_training

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _compose_training_cfg(n_steps: int = 2, log_every: int = 1) -> DictConfig:
    """Собирает короткую CPU-конфигурацию без tracking/evaluation/visualization."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[
                "training.accelerator=cpu",
                "training.precision=64-true",
                "training.seed=42",
                f"training.n_steps={n_steps}",
                f"training.log_every={log_every}",
                "tracking.enabled=false",
                "evaluation.enabled=false",
                "visualization.enabled=false",
            ],
        )


class _FakeTqdm:
    """Фейковый progress bar для проверки обновлений без вывода в stderr."""

    instances: list["_FakeTqdm"] = []

    def __init__(self, total: int, **kwargs: object) -> None:
        self.total = total
        self.kwargs = kwargs
        self.n = 0
        self.postfix_history: list[str] = []
        self.closed = False
        type(self).instances.append(self)

    def update(self, n: int = 1) -> None:
        self.n += n

    def set_postfix_str(self, postfix: str, refresh: bool = True) -> None:
        self.postfix_history.append(postfix)

    def close(self) -> None:
        self.closed = True


def test_training_progress_bar_and_checkpoint_messages(
    sample_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Проверяет tqdm-прогресс и отсутствие предупреждений weights_only."""
    _FakeTqdm.instances = []
    monkeypatch.setattr(callbacks_module, "tqdm", _FakeTqdm)

    data_path = tmp_path / "profile_statistics.csv"
    sample_df.to_csv(data_path, index=False)
    cfg = _compose_training_cfg(n_steps=2, log_every=1)
    cfg.data.dataset_path = str(data_path)
    run_dir = tmp_path / "run"

    with caplog.at_level(
        logging.INFO,
        logger="lightning.pytorch.trainer.connectors.checkpoint_connector",
    ):
        run_training(cfg, run_dir)

    assert len(_FakeTqdm.instances) == 1
    progress = _FakeTqdm.instances[0]
    assert progress.total == 2
    assert progress.n == 2
    assert progress.closed is True
    assert "{n_fmt}/{total_fmt}" in str(progress.kwargs["bar_format"])
    assert "{remaining}" in str(progress.kwargs["bar_format"])
    assert progress.postfix_history
    assert "train=" in progress.postfix_history[-1]
    assert "val=" in progress.postfix_history[-1]
    assert "best_val=" in progress.postfix_history[-1]
    assert "`weights_only` was not set" not in caplog.text


def test_training_summary_values(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет содержание краткой сводки после обучения."""
    data_path = tmp_path / "profile_statistics.csv"
    sample_df.to_csv(data_path, index=False)
    cfg = _compose_training_cfg(n_steps=2, log_every=1)
    cfg.data.dataset_path = str(data_path)
    run_dir = tmp_path / "run_summary"

    run_training(cfg, run_dir)
    history = pd.read_csv(run_dir / "training_history.csv")
    best_row = history.loc[history["val_total"].idxmin()]
    summary = format_training_summary(run_dir)

    assert f"Best step: {int(best_row['step'])}" in summary
    assert f"Best validation loss: {float(best_row['val_total']):.6f}" in summary
    assert f"Training time: {float(history['time_s'].iloc[-1]):.2f} s" in summary
    assert f"Run directory: {run_dir}" in summary
