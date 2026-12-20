"""Многозадачная полносвязная модель MultiTaskJetMLP."""

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F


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
