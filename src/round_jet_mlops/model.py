"""Многозадачная полносвязная модель MultiTaskJetMLP."""

from collections.abc import Mapping
from typing import Any

import lightning.pytorch as pl
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn import functional as F

from round_jet_mlops.losses import compute_loss


def get_activation(name: str) -> nn.Module:
    """Создаёт функцию активации по её названию.

    Args:
        name: Название функции активации.

    Returns:
        Экземпляр функции активации PyTorch.

    Raises:
        ValueError: Если функция активации не поддерживается.
    """

    activations = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
        "softplus": nn.Softplus,
    }

    name = name.lower()

    if name not in activations:
        raise ValueError(f"Unknown activation function: {name}")

    return activations[name]()


class MLPBlock(nn.Module):
    """Полносвязный блок с настраиваемым количеством скрытых слоёв.

    Args:
        input_dim: Размерность входного вектора.
        hidden_dims: Список размерностей скрытых слоёв.
        activation: Название функции активации скрытых слоёв.

    Shape:
        Input: (N, input_dim)
        Output: (N, hidden_dims[-1]) для непустого hidden_dims.
                При пустом списке размерность входа сохраняется.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        activation: str = "tanh",
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(get_activation(activation))

            input_dim = hidden_dim

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ResidualBlock(nn.Module):
    """Полносвязный блок с опциональной остаточной связью.

    При включённой остаточной связи реализует преобразование
    y = x + F(x), где F(x) задаётся блоком MLPBlock.
    При отключённой связи возвращает F(x).

    Args:
        input_dim: Размерность входного вектора.
        hidden_dims: Список размерностей скрытых слоёв.
        use_residual: Использовать ли остаточную связь.
        activation: Название функции активации скрытых слоёв.

    Raises:
        ValueError: Если список слоёв пуст или при включённой
                    остаточной связи размерности входа и выхода
                    блока не совпадают.

    Shape:
        Input: (N, input_dim).
        Output: (N, hidden_dims[-1]).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        use_residual: bool = True,
        activation: str = "tanh",
    ) -> None:
        super().__init__()

        if not hidden_dims:
            raise ValueError("Residual block requires at least one hidden layer")

        self.use_residual = use_residual

        if use_residual and input_dim != hidden_dims[-1]:
            raise ValueError("Residual connection requires equal input and output dimensions")

        self.block = MLPBlock(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)

        if self.use_residual:
            out = out + x

        return out


class PredictionHead(nn.Module):
    """Выходная голова для прогнозирования группы физических величин.

    Преобразует общее скрытое представление нейросети в прогнозы
    заданной размерности. Поддерживает ограничение положительности
    выходных значений с помощью функции Softplus.

    Args:
        input_dim: Размерность входного скрытого представления.
        hidden_dims: Список размерностей скрытых слоёв головы.
        output_dim: Количество предсказываемых величин.
        positive: Ограничивать ли выходные значения
                  положительной областью.
        activation: Название функции активации скрытых слоёв.

    Shape:
        Input: (N, input_dim).
        Output: (N, output_dim).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        positive: bool = False,
        activation: str = "tanh",
    ) -> None:
        super().__init__()

        self.block = MLPBlock(
            input_dim,
            hidden_dims,
            activation,
        )

        last_dim = hidden_dims[-1] if hidden_dims else input_dim

        self.output_layer = nn.Linear(last_dim, output_dim)

        self.output_activation = nn.Softplus() if positive else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        x = self.output_layer(x)
        x = self.output_activation(x)

        return x


class MultiTaskJetMLP(nn.Module):
    """Многозадачная полносвязная сеть для характеристик свободной круглой струи.

    Поддерживает общее и раздельное прогнозирование средних
    скоростей и среднеквадратичных пульсаций, настраиваемую
    архитектуру скрытых слоёв и остаточные связи.

    Args:
        cfg: Конфигурация архитектуры нейронной сети.

    Raises:
        ValueError: Если не выбрана ни одна группа
            предсказываемых величин или пуст входной блок.

    Shape:
        Input: (N, 3).
        Output: Словарь прогнозов с тензорами формы (N, 2)
            для каждой включённой группы величин.
    """

    def __init__(
        self,
        cfg: DictConfig,
    ) -> None:
        super().__init__()

        if not cfg.predict_mean and not cfg.predict_rms:
            raise ValueError("At least one prediction group must be enabled")

        if not cfg.input_dims:
            raise ValueError("Input block must not be empty")

        self.predict_mean = cfg.predict_mean
        self.predict_rms = cfg.predict_rms
        self.use_separate_heads = cfg.use_separate_heads

        self.input_block = MLPBlock(
            input_dim=3,
            hidden_dims=list(cfg.input_dims),
            activation=cfg.activation,
        )

        self.residual_block = ResidualBlock(
            input_dim=cfg.input_dims[-1],
            hidden_dims=list(cfg.residual_dims),
            use_residual=cfg.use_residual,
            activation=cfg.activation,
        )

        backbone_dim = cfg.residual_dims[-1]

        self.heads = nn.ModuleDict()

        if self.use_separate_heads:
            # Голова средних скоростей
            if self.predict_mean:
                self.heads["mean"] = PredictionHead(
                    input_dim=backbone_dim,
                    hidden_dims=list(cfg.head_dims),
                    output_dim=2,
                    positive=False,
                    activation=cfg.activation,
                )

            # Голова среднеквадратичных пульсаций
            if self.predict_rms:
                self.heads["rms"] = PredictionHead(
                    input_dim=backbone_dim,
                    hidden_dims=list(cfg.head_dims),
                    output_dim=2,
                    positive=True,
                    activation=cfg.activation,
                )

        else:
            output_dim = 2 * (int(self.predict_mean) + int(self.predict_rms))

            self.heads["shared"] = PredictionHead(
                input_dim=backbone_dim,
                hidden_dims=list(cfg.head_dims),
                output_dim=output_dim,
                positive=False,
                activation=cfg.activation,
            )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.input_block(x)
        x = self.residual_block(x)

        outputs: dict[str, torch.Tensor] = {}

        if self.use_separate_heads:
            for name, head in self.heads.items():
                outputs[name] = head(x)

        else:
            prediction = self.heads["shared"](x)

            offset = 0

            if self.predict_mean:
                outputs["mean"] = prediction[:, offset : offset + 2]
                offset += 2

            if self.predict_rms:
                outputs["rms"] = F.softplus(prediction[:, offset : offset + 2])

        return outputs


def _to_plain_dict(
    cfg: DictConfig | Mapping[str, Any],
) -> dict[str, Any]:
    """Преобразует конфигурацию в обычный словарь для сохранения в checkpoint."""
    if isinstance(cfg, DictConfig):
        container = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(container, dict):
            raise TypeError("Expected mapping configuration")
        return container
    return dict(cfg)


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Преобразует строковое имя dtype в объект ``torch.dtype``."""
    if isinstance(dtype, torch.dtype):
        return dtype

    resolved = getattr(torch, dtype, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unknown dtype: {dtype}")
    return resolved


class MultiTaskLitModule(pl.LightningModule):
    """LightningModule для обучения MultiTaskJetMLP с полнобатчевым loss.

    Args:
        model_cfg: Конфигурация архитектуры MultiTaskJetMLP.
        loss_cfg: Конфигурация многозадачной функции потерь.
        scales: Дисперсии целевых величин по train для каждого Re.
        reynolds: Порядок чисел Рейнольдса при восстановлении из checkpoint.
        experiment_cfg: Полная конфигурация эксперимента для checkpoint.
        dtype: Строковое имя dtype модели (по умолчанию ``float64``).
        optimizer: Название оптимизатора (``adam`` или ``adamw``).
        learning_rate: Скорость обучения.
        weight_decay: Weight decay для ``adamw``.
    """

    def __init__(
        self,
        model_cfg: DictConfig | Mapping[str, Any],
        loss_cfg: DictConfig | Mapping[str, Any],
        scales: dict[int, dict[str, torch.Tensor]] | None = None,
        reynolds: list[int] | None = None,
        experiment_cfg: Mapping[str, Any] | None = None,
        dtype: str = "float64",
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__()

        self.model_cfg = _to_plain_dict(model_cfg)
        self.loss_cfg = _to_plain_dict(loss_cfg)
        self.experiment_cfg = _to_plain_dict(experiment_cfg) if experiment_cfg is not None else None
        self.dtype_name = dtype
        self.optimizer_name = str(optimizer).lower()
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)

        torch_dtype = _resolve_dtype(dtype)

        if scales is not None:
            self.reynolds = [int(re) for re in sorted(scales)]
        elif reynolds is not None:
            self.reynolds = [int(re) for re in reynolds]
        else:
            raise ValueError("Either scales or reynolds must be provided")

        if len(set(self.reynolds)) != len(self.reynolds):
            raise ValueError("Reynolds numbers must be unique")

        if scales is not None:
            scale_values = torch.stack(
                [
                    torch.stack(
                        [
                            scales[re]["mean"],
                            scales[re]["rms"],
                        ]
                    )
                    for re in self.reynolds
                ]
            )
            scale_values = scale_values.detach().clone().to(dtype=torch_dtype, device="cpu")
        else:
            scale_values = torch.zeros(
                (len(self.reynolds), 2, 2),
                dtype=torch_dtype,
            )

        self.register_buffer("scale_values", scale_values)
        self.model = MultiTaskJetMLP(OmegaConf.create(self.model_cfg)).to(dtype=torch_dtype)
        self._loss_cfg = OmegaConf.create(self.loss_cfg)
        self._re_to_index = {re: index for index, re in enumerate(self.reynolds)}

        self.save_hyperparameters(
            {
                "model_cfg": self.model_cfg,
                "loss_cfg": self.loss_cfg,
                "reynolds": self.reynolds,
                "experiment_cfg": self.experiment_cfg,
                "dtype": self.dtype_name,
                "optimizer": self.optimizer_name,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Выполняет прямой проход через MultiTaskJetMLP."""
        return self.model(x)

    def _scales_dict(self) -> dict[int, dict[str, torch.Tensor]]:
        """Возвращает нормировки на устройстве модуля в формате compute_loss."""
        return {
            re: {
                "mean": self.scale_values[index, 0],
                "rms": self.scale_values[index, 1],
            }
            for re, index in self._re_to_index.items()
        }

    def _move_data_to_device(
        self,
        data_by_re: Mapping[int, Mapping[str, torch.Tensor]],
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Переносит входные данные модели на устройство и dtype модуля."""
        device = self.device
        dtype = self.scale_values.dtype
        return {
            int(re): {
                name: tensor.to(device=device, dtype=dtype) for name, tensor in tensors.items()
            }
            for re, tensors in data_by_re.items()
        }

    def evaluate_losses(
        self,
        data_by_re: Mapping[int, Mapping[str, torch.Tensor]],
    ) -> dict[str, float]:
        """Вычисляет составляющие loss без градиентов на текущем состоянии весов."""
        was_training = self.training
        self.eval()

        try:
            with torch.no_grad():
                losses = compute_loss(
                    model=self.model,
                    data_by_re=self._move_data_to_device(data_by_re),
                    scales=self._scales_dict(),
                    cfg=self._loss_cfg,
                )
        finally:
            self.train(was_training)

        return {name: float(value.detach().cpu()) for name, value in losses.items()}

    def training_step(
        self,
        batch: Mapping[int, Mapping[str, torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        """Вычисляет полнобатчевый многозадачный loss для одного шага оптимизации."""
        losses = compute_loss(
            model=self.model,
            data_by_re=self._move_data_to_device(batch),
            scales=self._scales_dict(),
            cfg=self._loss_cfg,
        )
        return losses["total"]

    def validation_step(
        self,
        batch: Mapping[int, Mapping[str, torch.Tensor]],
        batch_idx: int,
    ) -> dict[str, float]:
        """Вычисляет и логирует validation-составляющие loss."""
        losses = self.evaluate_losses(batch)
        batch_size = sum(int(tensors["X"].shape[0]) for tensors in batch.values())
        self.log_dict(
            {f"val_{name}": value for name, value in losses.items()},
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        return losses

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Создаёт оптимизатор из конфигурации обучения."""
        if self.optimizer_name == "adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
            )

        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Добавляет конфигурацию и параметры нормализации в checkpoint."""
        checkpoint["config"] = self.experiment_cfg
        checkpoint["scales"] = {
            re: {
                "mean": self.scale_values[index, 0].detach().cpu().tolist(),
                "rms": self.scale_values[index, 1].detach().cpu().tolist(),
            }
            for re, index in self._re_to_index.items()
        }
