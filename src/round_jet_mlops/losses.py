"""Многозадачная функция потерь для MultiTaskJetMLP."""

from math import isfinite

import torch
from omegaconf import DictConfig
from torch import nn

SUPPORTED_TASKS = ("mean", "rms")


def normalized_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    variance: torch.Tensor,
) -> torch.Tensor:
    """Вычисляет нормированную MSE отдельно для двух компонент.

    Args:
        prediction: Безразмерные прогнозы формы (N, 2).
        target: Безразмерные измерения формы (N, 2).
        variance: Дисперсии целевых величин формы (2,),
            рассчитанные по обучающей выборке.

    Returns:
        Тензор формы (2,) с нормированными ошибками компонент.

    Raises:
        ValueError: Если размеры несовместимы или выборка пуста.
    """

    if prediction.ndim != 2 or prediction.shape[1] != 2 or prediction.shape[0] == 0:
        raise ValueError("Expected a non-empty prediction of shape (N, 2)")

    if target.shape != prediction.shape or variance.shape != (2,):
        raise ValueError("Expected matching targets and two training variances")

    mse = (prediction - target).square().mean(dim=0)

    return mse / variance


def validate_loss_weights(cfg: DictConfig) -> dict[str, float]:
    """Проверяет все веса задач и возвращает их словарь.

    Args:
        cfg: Конфигурация функции потерь.

    Returns:
        Словарь проверенных весов задач.

    Raises:
        ValueError: Если указан неизвестный задача, вес не является
            конечным неотрицательным числом или все веса нулевые.
    """

    weights: dict[str, float] = {}

    for name, raw_weight in dict(cfg.weights).items():
        if name not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported loss task: {name}")

        try:
            weight = float(raw_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid loss weight for {name}: {raw_weight}") from exc

        if not isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid loss weight for {name}: {raw_weight}")

        weights[name] = weight

    if not weights:
        raise ValueError("At least one loss weight must be specified")

    if not any(weight > 0 for weight in weights.values()):
        raise ValueError("At least one loss weight must be positive")

    return weights


def compute_loss(
    model: nn.Module,
    data_by_re: dict[int, dict[str, torch.Tensor]],
    scales: dict[int, dict[str, torch.Tensor]],
    cfg: DictConfig,
) -> dict[str, torch.Tensor]:
    """Вычисляет многозадачную функцию потерь нейронной сети.

    Ошибки нормируются на дисперсии соответствующих величин
    и усредняются по числам Рейнольдса.

    Args:
        model: Нейронная сеть с конфигурируемыми выходами.
        data_by_re: Тензоры данных по числам Рейнольдса.
        scales: Дисперсии, рассчитанные по обучающей выборке.
        cfg: Конфигурация функции потерь.

    Returns:
        Словарь общей функции потерь и отдельных активных
        составляющих до применения весовых коэффициентов.

    Raises:
        ValueError: Если данные пусты, конфигурация не поддерживается,
            веса некорректны или отсутствуют активные составляющие.
    """

    if not data_by_re:
        raise ValueError("Expected at least one Reynolds number")

    if cfg.normalization != "variance":
        raise ValueError("Only variance normalization is implemented")

    weights = validate_loss_weights(cfg)

    terms: dict[str, list[torch.Tensor]] = {}

    for re, data in data_by_re.items():
        outputs = model(data["X"])

        for name, prediction in outputs.items():
            if name not in weights:
                raise ValueError(f"Missing loss weight for task: {name}")

            if weights[name] == 0:
                continue

            errors = normalized_mse(
                prediction,
                data[name],
                scales[re][name],
            )

            terms.setdefault(name, []).append(errors.sum())

    if not terms:
        raise ValueError("Enable at least one output with a positive loss weight")

    losses = {name: torch.stack(values).mean() for name, values in terms.items()}
    losses["total"] = sum(weights[name] * loss for name, loss in losses.items())

    return losses
