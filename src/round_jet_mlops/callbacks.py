"""Callback для истории обучения и сохранения чекпоинтов MultiTaskJetMLP."""

from pathlib import Path
from time import perf_counter

import pandas as pd
from lightning.pytorch import Callback, Trainer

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


class HistoryCheckpointCallback(Callback):
    """Сохраняет историю обучения и лучший/последний чекпоинты.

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
    """

    def __init__(
        self,
        run_dir: Path,
        log_every: int,
        max_steps: int,
        monitor: str = "total",
        save_best: bool = True,
        save_last: bool = True,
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

        self.history_path = self.run_dir / "training_history.csv"
        self.best_path = self.run_dir / "best.ckpt"
        self.last_path = self.run_dir / "last.ckpt"
        self.history: list[dict[str, int | float]] = []

        self._start_time = 0.0
        self._best_value = float("inf")
        self._best_step: int | None = None

    @property
    def best_step(self) -> int | None:
        """Возвращает шаг лучшего чекпоинта."""
        return self._best_step

    @property
    def best_value(self) -> float:
        """Возвращает лучшее значение отслеживаемой validation-метрики."""
        return self._best_value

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

        if self.save_best and current_value < self._best_value:
            self._best_value = current_value
            self._best_step = step
            self.run_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(self.best_path)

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
        self.history = []
        self._record(trainer, pl_module, step=0)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Выполняет контрольную оценку каждые log_every шагов и на последнем шаге."""
        step = int(trainer.global_step)

        if step > 0 and (step % self.log_every == 0 or step == self.max_steps):
            self._record(trainer, pl_module, step=step)

    def on_train_end(
        self,
        trainer: Trainer,
        pl_module: MultiTaskLitModule,
    ) -> None:
        """Фиксирует финальное состояние и сохраняет last.ckpt."""
        step = int(trainer.global_step)

        if not self.history or self.history[-1]["step"] != step:
            self._record(trainer, pl_module, step=step)

        pd.DataFrame(self.history, columns=HISTORY_COLUMNS).to_csv(
            self.history_path,
            index=False,
        )

        if self.save_last:
            trainer.save_checkpoint(self.last_path)
