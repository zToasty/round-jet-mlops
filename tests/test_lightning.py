"""Тесты LightningDataModule, LightningModule и обучения через Trainer."""

from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch import Trainer
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.callbacks import HISTORY_COLUMNS, HistoryCheckpointCallback
from round_jet_mlops.data import JetDataModule
from round_jet_mlops.model import MultiTaskLitModule
from round_jet_mlops.train import _resolve_run_dir, run_training

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REAL_DATA_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "1jet" / "profile_statistics.csv"
)


def _compose_cfg(**overrides: str) -> DictConfig:
    """Собирает конфигурацию Hydra с переопределениями для CPU-тестов."""
    base_overrides = [
        "training.accelerator=cpu",
        "training.precision=64-true",
        "training.seed=42",
        "tracking.enabled=false",
        "evaluation.enabled=false",
        "visualization.enabled=false",
    ]
    extra_overrides = [f"training.{key}={value}" for key, value in overrides.items()]

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[*base_overrides, *extra_overrides],
        )


def _write_synthetic_dataset(
    path: Path,
    sample_df: pd.DataFrame,
) -> None:
    """Сохраняет синтетический датасет во временный CSV."""
    sample_df.to_csv(path, index=False)


def test_datamodule_full_batches_without_shuffling(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет полные батчи, группировку по Re и num_workers=0."""
    data_path = tmp_path / "profile_statistics.csv"
    _write_synthetic_dataset(data_path, sample_df)
    cfg = _compose_cfg(n_steps="3", log_every="100")
    cfg.data.dataset_path = str(data_path)

    datamodule = JetDataModule(cfg.data, steps_per_epoch=3)
    datamodule.setup("fit")

    train_batch = datamodule.train_batch
    val_batch = datamodule.val_batch

    assert list(train_batch.keys()) == [5500, 11000]
    assert list(val_batch.keys()) == [5500, 11000]
    assert sum(int(data["X"].shape[0]) for data in train_batch.values()) == 60
    assert sum(int(data["X"].shape[0]) for data in val_batch.values()) == 20
    assert all(data["X"].dtype == torch.float64 for data in train_batch.values())
    assert set(datamodule.scales.keys()) == {5500, 11000}

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    assert train_loader.num_workers == 0
    assert val_loader.num_workers == 0

    train_batches = list(train_loader)
    val_batches = list(val_loader)
    assert len(train_batches) == 3
    assert len(val_batches) == 1

    for batch in train_batches:
        for re in (5500, 11000):
            for key in ("X", "mean", "rms"):
                assert torch.equal(batch[re][key], train_batch[re][key])
                assert batch[re][key].shape[0] == train_batch[re][key].shape[0]


@pytest.mark.skipif(not REAL_DATA_PATH.is_file(), reason="Реальный CSV с данными отсутствует")
def test_datamodule_real_data_full_batch_sizes(data_cfg: DictConfig) -> None:
    """Проверяет размеры полных батчей на реальном датасете: 900 и 211 точек."""
    datamodule = JetDataModule(data_cfg, steps_per_epoch=1)
    datamodule.setup("fit")

    train_points = sum(int(data["X"].shape[0]) for data in datamodule.train_batch.values())
    val_points = sum(int(data["X"].shape[0]) for data in datamodule.val_batch.values())
    assert train_points == 900
    assert val_points == 211


def test_validation_step_logs_expected_metrics(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет работу validation_step через Trainer.validate."""
    data_path = tmp_path / "profile_statistics.csv"
    _write_synthetic_dataset(data_path, sample_df)
    cfg = _compose_cfg(n_steps="2", log_every="100")
    cfg.data.dataset_path = str(data_path)

    datamodule = JetDataModule(cfg.data, steps_per_epoch=1)
    datamodule.setup("fit")
    pl.seed_everything(42, workers=True)
    module = MultiTaskLitModule(
        model_cfg=cfg.model,
        loss_cfg=cfg.loss,
        scales=datamodule.scales,
        experiment_cfg=OmegaConf.to_container(cfg, resolve=True),
        dtype=str(cfg.training.dtype),
        optimizer=str(cfg.training.optimizer),
        learning_rate=float(cfg.training.learning_rate),
    )
    expected = module.evaluate_losses(datamodule.val_batch)

    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        precision="64-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=1,
    )
    metrics = trainer.validate(module, datamodule=datamodule, verbose=False)

    assert len(metrics) == 1
    for name in ("mean", "rms", "total"):
        assert metrics[0][f"val_{name}"] == pytest.approx(expected[name], rel=0.0, abs=1e-12)


def test_training_history_schedule_and_checkpoint_restore(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет шаги логирования, best/last чекпоинты и восстановление модели."""
    data_path = tmp_path / "profile_statistics.csv"
    _write_synthetic_dataset(data_path, sample_df)
    cfg = _compose_cfg(n_steps="5", log_every="2")
    cfg.data.dataset_path = str(data_path)
    run_dir = tmp_path / "run"

    module, trainer = run_training(cfg, run_dir)

    assert trainer.global_step == 5
    history = pd.read_csv(run_dir / "training_history.csv")
    assert list(history.columns) == HISTORY_COLUMNS
    assert history["step"].tolist() == [0, 2, 4, 5]
    assert history["time_s"].is_monotonic_increasing
    assert np.isfinite(
        history[["train_total", "val_total", "train_mean", "train_rms"]].to_numpy()
    ).all()

    best_path = run_dir / "best.ckpt"
    last_path = run_dir / "last.ckpt"
    assert best_path.is_file()
    assert last_path.is_file()

    last_checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
    assert last_checkpoint["global_step"] == 5
    assert "config" in last_checkpoint
    assert "scales" in last_checkpoint
    assert set(last_checkpoint["scales"].keys()) == {5500, 11000}
    assert "scale_values" in last_checkpoint["state_dict"]

    expected_best_step = 0
    best_value = float("inf")
    for row in history.itertuples(index=False):
        value = float(row.val_total)
        if value < best_value:
            best_value = value
            expected_best_step = int(row.step)

    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    assert best_checkpoint["global_step"] == expected_best_step

    restored_last = MultiTaskLitModule.load_from_checkpoint(last_path, map_location="cpu")
    restored_best = MultiTaskLitModule.load_from_checkpoint(best_path, map_location="cpu")

    x = torch.randn(9, 3, dtype=torch.float64)
    module.eval()
    restored_last.eval()
    restored_best.eval()
    with torch.no_grad():
        original_outputs = module(x)
        restored_last_outputs = restored_last(x)
        restored_best_outputs = restored_best(x)

    for name in ("mean", "rms"):
        assert restored_last_outputs[name].dtype == torch.float64
        assert torch.equal(original_outputs[name], restored_last_outputs[name])
        assert restored_best_outputs[name].shape == (9, 2)
        assert torch.isfinite(restored_best_outputs[name]).all()


def test_best_checkpoint_considers_initial_step(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет, что при отсутствии улучшений best.ckpt соответствует step=0."""
    data_path = tmp_path / "profile_statistics.csv"
    _write_synthetic_dataset(data_path, sample_df)
    cfg = _compose_cfg(n_steps="2", log_every="100", learning_rate="0.0")
    cfg.data.dataset_path = str(data_path)
    run_dir = tmp_path / "run"

    _, trainer = run_training(cfg, run_dir)
    history = pd.read_csv(run_dir / "training_history.csv")

    assert trainer.global_step == 2
    assert history["step"].tolist() == [0, 2]

    best_checkpoint = torch.load(run_dir / "best.ckpt", map_location="cpu", weights_only=False)
    last_checkpoint = torch.load(run_dir / "last.ckpt", map_location="cpu", weights_only=False)
    assert best_checkpoint["global_step"] == 0
    assert last_checkpoint["global_step"] == 2

    restored_best = MultiTaskLitModule.load_from_checkpoint(
        run_dir / "best.ckpt",
        map_location="cpu",
    )
    datamodule = JetDataModule(cfg.data, steps_per_epoch=1)
    datamodule.setup("fit")
    restored_losses = restored_best.evaluate_losses(datamodule.val_batch)

    assert restored_losses["total"] == pytest.approx(
        float(history.loc[history["step"] == 0, "val_total"].iloc[0]),
        rel=0.0,
        abs=1e-12,
    )


def test_resolve_run_dir_does_not_overwrite_previous_run(tmp_path: Path) -> None:
    """Проверяет создание отдельного каталога при совпадении имени запуска."""
    base_dir = tmp_path / "run"
    first = _resolve_run_dir(base_dir)
    (first / "best.ckpt").write_text("checkpoint", encoding="utf-8")

    second = _resolve_run_dir(base_dir)
    third = _resolve_run_dir(base_dir)

    assert first == base_dir
    assert second == tmp_path / "run_1"
    assert third == tmp_path / "run_2"
    assert second != third


def test_hydra_config_overrides() -> None:
    """Проверяет переопределение параметров обучения и модели через Hydra."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[
                "training.n_steps=7",
                "training.log_every=3",
                "training.optimizer=adamw",
                "model.input_dims=[8,32]",
                "data.reynolds=[5500]",
            ],
        )

    assert cfg.training.n_steps == 7
    assert cfg.training.log_every == 3
    assert cfg.training.optimizer == "adamw"
    assert list(cfg.model.input_dims) == [8, 32]
    assert list(cfg.data.reynolds) == [5500]


def test_history_callback_validates_arguments(tmp_path: Path) -> None:
    """Проверяет валидацию параметров callback."""
    with pytest.raises(ValueError, match="log_every"):
        HistoryCheckpointCallback(run_dir=tmp_path, log_every=0, max_steps=10)

    with pytest.raises(ValueError, match="monitor"):
        HistoryCheckpointCallback(run_dir=tmp_path, log_every=10, max_steps=10, monitor="bad")
