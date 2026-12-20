"""Обучение MultiTaskJetMLP через PyTorch Lightning и Hydra."""

from pathlib import Path

import hydra
import lightning.pytorch as pl
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch import Callback, Trainer
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.callbacks import HistoryCheckpointCallback
from round_jet_mlops.data import JetDataModule
from round_jet_mlops.model import MultiTaskLitModule
from round_jet_mlops.tracking import build_tracking_params, create_mlflow_logger


def _resolve_run_dir(base_dir: Path) -> Path:
    """Возвращает каталог запуска, не перезаписывая результаты прошлых запусков."""
    artifact_names = ("training_history.csv", "best.ckpt", "last.ckpt")
    candidate = base_dir
    suffix = 0

    while True:
        has_artifacts = any((candidate / name).exists() for name in artifact_names)
        conflict = has_artifacts or (suffix > 0 and candidate.exists())
        if not conflict:
            break
        suffix += 1
        candidate = base_dir.with_name(f"{base_dir.name}_{suffix}")

    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def run_training(
    cfg: DictConfig,
    run_dir: Path,
    extra_callbacks: list[Callback] | None = None,
) -> tuple[MultiTaskLitModule, Trainer]:
    """Запускает обучение MultiTaskLitModule в Lightning Trainer.

    Args:
        cfg: Полная конфигурация эксперимента Hydra.
        run_dir: Каталог для истории обучения и чекпоинтов.
        extra_callbacks: Дополнительные Lightning callbacks.

    Returns:
        Обученный LightningModule и экземпляр Trainer.
    """
    n_steps = (
        int(cfg.training.max_steps) if "max_steps" in cfg.training else int(cfg.training.n_steps)
    )
    log_every = int(cfg.training.log_every)

    if n_steps < 0 or log_every <= 0:
        raise ValueError("max_steps must be non-negative and log_every must be positive")

    datamodule = JetDataModule(cfg.data, steps_per_epoch=max(1, n_steps))
    datamodule.setup("fit")

    pl.seed_everything(int(cfg.training.seed), workers=True)

    experiment_cfg = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(experiment_cfg, dict):
        raise TypeError("Expected dictionary configuration")

    module = MultiTaskLitModule(
        model_cfg=cfg.model,
        loss_cfg=cfg.loss,
        scales=datamodule.scales,
        experiment_cfg=experiment_cfg,
        dtype=str(cfg.training.dtype),
        optimizer=str(cfg.training.optimizer),
        learning_rate=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.get("weight_decay", 0.01)),
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(
        config=OmegaConf.create(experiment_cfg),
        f=str(run_dir / "config.yaml"),
        resolve=True,
    )
    (run_dir / "model_architecture.txt").write_text(
        str(module.model),
        encoding="utf-8",
    )

    tracking = cfg.get("tracking")
    tracking_enabled = bool(tracking.enabled) if tracking is not None else False
    mlflow_logger = create_mlflow_logger(cfg) if tracking_enabled else None
    tracking_params = (
        build_tracking_params(cfg, module, datamodule) if mlflow_logger is not None else None
    )

    evaluation = cfg.get("evaluation")
    evaluation_enabled = bool(evaluation.enabled) if evaluation is not None else False
    evaluation_device = str(evaluation.device) if evaluation is not None else "auto"

    visualization = cfg.get("visualization")
    visualization_enabled = bool(visualization.enabled) if visualization is not None else False
    visualization_cfg = (
        OmegaConf.to_container(visualization, resolve=True) if visualization is not None else None
    )
    if visualization_cfg is not None and not isinstance(visualization_cfg, dict):
        raise TypeError("Expected dictionary visualization configuration")

    history_callback = HistoryCheckpointCallback(
        run_dir=run_dir,
        log_every=log_every,
        max_steps=n_steps,
        monitor=str(cfg.training.get("monitor", "total")),
        save_best=bool(cfg.training.get("save_best", True)),
        save_last=bool(cfg.training.get("save_last", True)),
        tracking_params=tracking_params,
        log_artifacts=bool(tracking.get("log_artifacts", True)) if tracking is not None else True,
        log_checkpoints=bool(tracking.get("log_checkpoints", True))
        if tracking is not None
        else True,
        evaluation_enabled=evaluation_enabled,
        evaluation_device=evaluation_device,
        visualization_enabled=visualization_enabled,
        visualization_cfg=visualization_cfg,
    )

    callbacks: list[Callback] = [history_callback]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    trainer = Trainer(
        max_steps=n_steps,
        max_epochs=1,
        accelerator=str(cfg.training.accelerator),
        devices=cfg.training.devices,
        precision=str(cfg.training.precision),
        logger=mlflow_logger if mlflow_logger is not None else False,
        enable_autolog_hparams=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=callbacks,
        default_root_dir=str(run_dir),
    )

    trainer.fit(module, datamodule=datamodule)
    return module, trainer


def format_training_summary(run_dir: Path) -> str:
    """Формирует краткую сводку по завершённому обучению."""
    history_path = Path(run_dir) / "training_history.csv"
    history = pd.read_csv(history_path)
    best_index = history["val_total"].idxmin()
    best_step = int(history.loc[best_index, "step"])
    best_val_total = float(history.loc[best_index, "val_total"])
    training_time = float(history["time_s"].iloc[-1])

    return "\n".join(
        [
            "Training completed",
            f"  Best step: {best_step}",
            f"  Best validation loss: {best_val_total:.6f}",
            f"  Training time: {training_time:.2f} s",
            f"  Run directory: {Path(run_dir)}",
        ]
    )


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Точка входа Hydra для обучения MultiTaskJetMLP."""
    base_run_dir = Path(HydraConfig.get().runtime.output_dir)
    run_dir = _resolve_run_dir(base_run_dir)
    run_training(cfg, run_dir)
    print(format_training_summary(run_dir))


if __name__ == "__main__":
    main()
