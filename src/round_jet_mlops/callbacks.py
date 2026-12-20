"""Callback для истории обучения и сохранения чекпоинтов MultiTaskJetMLP."""

from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import torch
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import MLFlowLogger
from tqdm.auto import tqdm

from round_jet_mlops.data import JetDataModule
from round_jet_mlops.model import MultiTaskLitModule

HISTORY_COLUMNS = [
    "step",
    "time_s",
    "train_mean",
    "train_rms",
    "train_total",
    "val_mean",
    "val_rms",
    "val_total",
]

MLFLOW_METRIC_KEYS = (
    "train_total",
    "train_mean",
    "train_rms",
    "val_total",
    "val_mean",
    "val_rms",
    "time_s",
)

TRAINING_PROGRESS_FORMAT = (
    "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
)


class HistoryCheckpointCallback(Callback):
    """Сохраняет историю обучения, чекпоинты и метрики/артефакты MLflow.

    Оценка train и validation выполняется на одном и том же состоянии
    весов: до первого шага оптимизации (step=0), каждые ``log_every``
    шагов и на последнем шаге обучения.

    Args:
        run_dir: Каталог текущего эксперимента.
        log_every: Период контрольной оценки в шагах оптимизатора.
        max_steps: Максимальное число шагов оптимизатора.
        monitor: Название составляющей loss для выбора best.ckpt.
        save_best: Сохранять ли лучший чекпоинт.
        save_last: Сохранять ли последний чекпоинт.
        tracking_params: Параметры эксперимента для MLflow.
        log_artifacts: Загружать ли конфигурацию, историю и архитектуру в MLflow.
        log_checkpoints: Загружать ли чекпоинты в MLflow.
    """

    def __init__(
        self,
        run_dir: Path,
        log_every: int,
        max_steps: int,
        monitor: str = "total",
        save_best: bool = True,
        save_last: bool = True,
        tracking_params: Mapping[str, Any] | None = None,
        log_artifacts: bool = True,
        log_checkpoints: bool = True,
        evaluation_enabled: bool = False,
        evaluation_device: str = "auto",
        visualization_enabled: bool = False,
        visualization_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if log_every <= 0:
            raise ValueError("log_every must be positive")

        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")

        if monitor not in ("mean", "rms", "total"):
            raise ValueError(f"Unknown monitor: {monitor}")

        self.run_dir = Path(run_dir)
        self.log_every = log_every
        self.max_steps = max_steps
        self.monitor = monitor
        self.save_best = save_best
        self.save_last = save_last
        self.tracking_params = dict(tracking_params) if tracking_params is not None else None
        self.log_artifacts = log_artifacts
        self.log_checkpoints = log_checkpoints
        self.evaluation_enabled = evaluation_enabled
        self.evaluation_device = evaluation_device
        self.evaluation_metrics: dict[str, float] | None = None
        self.visualization_enabled = visualization_enabled
        self.visualization_cfg = dict(visualization_cfg) if visualization_cfg is not None else None
        self.figure_paths: list[Path] = []

        self.history_path = self.run_dir / "training_history.csv"
        self.best_path = self.run_dir / "best.ckpt"
        self.last_path = self.run_dir / "last.ckpt"
        self.history: list[dict[str, int | float]] = []

        self._start_time = 0.0
        self._best_value = float("inf")
        self._best_step: int | None = None
        self._current_train_loss: float | None = None
        self._current_val_loss: float | None = None
        self._progress: tqdm | None = None

    @property
    def best_step(self) -> int | None:
        """Возвращает шаг лучшего чекпоинта."""
        return self._best_step

    @property
    def best_value(self) -> float:
        """Возвращает лучшее значение отслеживаемой validation-метрики."""
        return self._best_value

    @staticmethod
    def _get_mlflow_logger(trainer: Trainer) -> MLFlowLogger | None:
        """Возвращает активный MLFlowLogger или None."""
        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                return logger
        return None

    @staticmethod
    def _extract_train_loss(outputs: object) -> float | None:
        """Извлекает значение train loss из результата training_step."""
        if isinstance(outputs, torch.Tensor):
            return float(outputs.detach().cpu())

        if isinstance(outputs, Mapping):
            for key in ("total", "loss"):
                value = outputs.get(key)
                if isinstance(value, torch.Tensor):
                    return float(value.detach().cpu())

        return None

    def _update_progress(self) -> None:
        """Обновляет postfix tqdm-прогресса текущими потерями."""
        if self._progress is None:
            return

        train_text = (
            f"{self._current_train_loss:.4g}" if self._current_train_loss is not None else "n/a"
        )
        val_text = f"{self._current_val_loss:.4g}" if self._current_val_loss is not None else "n/a"
        best_text = f"{self._best_value:.4g}" if self._best_step is not None else "n/a"
        self._progress.set_postfix_str(
            f"train={train_text} val={val_text} best_val={best_text}",
            refresh=False,
        )

    def _close_progress(self) -> None:
        """Закрывает progress bar, если он был создан."""
        if self._progress is not None:
            self._progress.close()
            self._progress = None

    def _record(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
        step: int,
    ) -> None:
        """Вычисляет train/val loss на текущих весах и обновляет чекпоинты."""
        datamodule = trainer.datamodule
        if not isinstance(datamodule, JetDataModule):
            raise TypeError("Expected JetDataModule")

        train_losses = pl_module.evaluate_losses(datamodule.train_batch)
        val_losses = pl_module.evaluate_losses(datamodule.val_batch)

        record: dict[str, int | float] = {
            "step": step,
            "time_s": perf_counter() - self._start_time,
            "train_mean": train_losses["mean"],
            "train_rms": train_losses["rms"],
            "train_total": train_losses["total"],
            "val_mean": val_losses["mean"],
            "val_rms": val_losses["rms"],
            "val_total": val_losses["total"],
        }
        self.history.append(record)
        pd.DataFrame(self.history, columns=HISTORY_COLUMNS).to_csv(
            self.history_path,
            index=False,
        )

        monitored_key = f"val_{self.monitor}"
        current_value = float(record[monitored_key])

        self._current_train_loss = train_losses["total"]
        self._current_val_loss = val_losses["total"]

        if current_value < self._best_value:
            self._best_value = current_value
            self._best_step = step
            if self.save_best:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                trainer.save_checkpoint(self.best_path, weights_only=False)

        logger = self._get_mlflow_logger(trainer)
        if logger is not None:
            metrics = {key: float(record[key]) for key in MLFLOW_METRIC_KEYS}
            metrics["learning_rate"] = float(pl_module.learning_rate)
            logger.log_metrics(metrics, step=step)

    def _log_summary(self, logger: MLFlowLogger, step: int) -> None:
        """Логирует итоговые метрики обучения в MLflow."""
        if not self.history:
            return

        best_record = min(self.history, key=lambda item: float(item["val_total"]))
        final_record = self.history[-1]

        summary = {
            "best_step": float(best_record["step"]),
            "best_val_total": float(best_record["val_total"]),
            "final_train_total": float(final_record["train_total"]),
            "final_val_total": float(final_record["val_total"]),
            "training_time_s": perf_counter() - self._start_time,
        }
        logger.log_metrics(summary, step=step)

    def _log_artifacts(self, logger: MLFlowLogger) -> None:
        """Загружает разрешённую конфигурацию, историю, архитектуру и чекпоинты."""
        run_id = logger.run_id
        if run_id is None:
            return

        client = logger.experiment

        if self.log_artifacts:
            for filename in (
                "config.yaml",
                "training_history.csv",
                "model_architecture.txt",
            ):
                path = self.run_dir / filename
                if path.is_file():
                    client.log_artifact(run_id, str(path))

        if self.log_checkpoints:
            for filename in ("best.ckpt", "last.ckpt"):
                path = self.run_dir / filename
                if path.is_file():
                    client.log_artifact(run_id, str(path))

    def on_train_start(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
    ) -> None:
        """Выполняет оценку начального состояния до первого шага оптимизации."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._start_time = perf_counter()
        self._best_value = float("inf")
        self._best_step = None
        self._current_train_loss = None
        self._current_val_loss = None
        self.history = []

        self._progress = tqdm(
            total=self.max_steps,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            bar_format=TRAINING_PROGRESS_FORMAT,
        )

        logger = self._get_mlflow_logger(trainer)
        if logger is not None and self.tracking_params is not None:
            params = dict(self.tracking_params)
            params["runtime.device"] = str(trainer.strategy.root_device)
            params["runtime.dtype"] = str(pl_module.scale_values.dtype)
            logger.log_hyperparams(params)

        self._record(trainer, pl_module, step=0)
        self._update_progress()

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Выполняет контрольную оценку и обновляет progress bar на каждом шаге."""
        step = int(trainer.global_step)

        if step > 0 and (step % self.log_every == 0 or step == self.max_steps):
            self._record(trainer, pl_module, step=step)
        else:
            train_loss = self._extract_train_loss(outputs)
            if train_loss is not None:
                self._current_train_loss = train_loss

        if self._progress is not None:
            self._progress.update(1)
            self._update_progress()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
        exception: BaseException,
    ) -> None:
        """Закрывает progress bar при ошибке обучения."""
        self._close_progress()

    def on_train_end(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
    ) -> None:
        """Фиксирует финальное состояние, сохраняет last.ckpt и артефакты MLflow."""
        step = int(trainer.global_step)

        if not self.history or self.history[-1]["step"] != step:
            self._record(trainer, pl_module, step=step)

        pd.DataFrame(self.history, columns=HISTORY_COLUMNS).to_csv(
            self.history_path,
            index=False,
        )

        if self.save_last:
            trainer.save_checkpoint(self.last_path, weights_only=False)

        if self._progress is not None:
            remaining_updates = self.max_steps - int(self._progress.n)
            if remaining_updates > 0:
                self._progress.update(remaining_updates)
            self._update_progress()
        self._close_progress()

        logger = self._get_mlflow_logger(trainer)

        if self.evaluation_enabled:
            from round_jet_mlops.evaluate import auto_evaluate_best_checkpoint

            eval_metrics, artifact_paths, _ = auto_evaluate_best_checkpoint(
                self.run_dir,
                device=self.evaluation_device,
            )
            self.evaluation_metrics = eval_metrics

            if logger is not None and eval_metrics:
                logger.log_metrics(eval_metrics, step=step)

                run_id = logger.run_id
                client = logger.experiment
                if run_id is not None:
                    for artifact_path in artifact_paths:
                        if artifact_path.is_file():
                            client.log_artifact(run_id, str(artifact_path))

        if self.visualization_enabled:
            from round_jet_mlops.visualize import generate_visualizations

            viz_cfg = dict(self.visualization_cfg or {})
            self.figure_paths = generate_visualizations(
                run_dir=self.run_dir,
                checkpoint=str(viz_cfg.get("checkpoint", "best")),
                device=self.evaluation_device,
                visualization_cfg=viz_cfg,
            )

            if (
                logger is not None
                and bool(viz_cfg.get("log_artifacts", True))
                and self.figure_paths
            ):
                run_id = logger.run_id
                client = logger.experiment
                if run_id is not None:
                    for figure_path in self.figure_paths:
                        if not figure_path.is_file():
                            continue
                        relative_parent = figure_path.parent.relative_to(self.run_dir).as_posix()
                        client.log_artifact(
                            run_id,
                            str(figure_path),
                            artifact_path=relative_parent,
                        )

        if logger is not None:
            self._log_summary(logger, step)
            self._log_artifacts(logger)
