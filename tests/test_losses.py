"""Тесты многозадачной функции потерь."""

import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.data import compute_loss_scales, normalize_data, prepare_tensors, split_data
from round_jet_mlops.losses import compute_loss, normalized_mse, validate_loss_weights
from round_jet_mlops.model import MultiTaskJetMLP


def _reference_loss(
    model: torch.nn.Module,
    data_by_re: dict[int, dict[str, torch.Tensor]],
    scales: dict[int, dict[str, torch.Tensor]],
    weights: dict[str, float],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Независимо повторяет исходную математическую формулу loss."""
    group_losses: dict[str, torch.Tensor] = {}

    for task in ("mean", "rms"):
        if weights[task] == 0:
            continue

        values = []
        for re, data in data_by_re.items():
            prediction = model(data["X"])[task]
            mse = (prediction - data[task]).square().mean(dim=0)
            errors = mse / scales[re][task]
            values.append(errors.sum())

        group_losses[task] = torch.stack(values).mean()

    total = sum(weights[task] * loss for task, loss in group_losses.items())
    return group_losses, total


def _build_problem(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> tuple[
    MultiTaskJetMLP,
    dict[int, dict[str, torch.Tensor]],
    dict[int, dict[str, torch.Tensor]],
]:
    train_df, _ = split_data(sample_df, data_cfg)
    train_data = prepare_tensors(normalize_data(train_df, data_cfg), dtype=torch.float64)
    scales = compute_loss_scales(train_data)

    torch.manual_seed(42)
    model = MultiTaskJetMLP(model_cfg).to(dtype=torch.float64)
    return model, train_data, scales


@pytest.mark.parametrize(
    ("weights", "expected_keys"),
    [
        ({"mean": 1.0, "rms": 1.0}, {"mean", "rms", "total"}),
        ({"mean": 1.0, "rms": 0.0}, {"mean", "total"}),
        ({"mean": 0.0, "rms": 1.0}, {"rms", "total"}),
        ({"mean": 1.0, "rms": 0.5}, {"mean", "rms", "total"}),
    ],
)
def test_compute_loss_matches_manual_formula(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
    weights: dict[str, float],
    expected_keys: set[str],
) -> None:
    """Сравнивает compute_loss с независимым ручным расчётом."""
    model, train_data, scales = _build_problem(data_cfg, model_cfg, sample_df)
    cfg = OmegaConf.create({"normalization": "variance", "weights": weights})

    losses = compute_loss(model, train_data, scales, cfg)

    with torch.no_grad():
        reference_groups, reference_total = _reference_loss(model, train_data, scales, weights)

    assert set(losses) == expected_keys

    for task, reference_value in reference_groups.items():
        torch.testing.assert_close(losses[task], reference_value, rtol=0.0, atol=1e-12)

    torch.testing.assert_close(losses["total"], reference_total, rtol=0.0, atol=1e-12)


def test_compute_loss_independent_of_valid_weight_order(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет, что порядок ключей не меняет loss при корректных весах."""
    model, train_data, scales = _build_problem(data_cfg, model_cfg, sample_df)
    cfg_mean_first = OmegaConf.create(
        {"normalization": "variance", "weights": {"mean": 1.0, "rms": 0.5}}
    )
    cfg_rms_first = OmegaConf.create(
        {"normalization": "variance", "weights": {"rms": 0.5, "mean": 1.0}}
    )

    losses_mean_first = compute_loss(model, train_data, scales, cfg_mean_first)
    losses_rms_first = compute_loss(model, train_data, scales, cfg_rms_first)

    for name in ("mean", "rms", "total"):
        torch.testing.assert_close(
            losses_mean_first[name],
            losses_rms_first[name],
            rtol=0.0,
            atol=0.0,
        )


def test_zero_weight_head_gets_no_gradients(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет, что при нулевом весе задачи её голова не обучается."""
    model, train_data, scales = _build_problem(data_cfg, model_cfg, sample_df)
    cfg = OmegaConf.create({"normalization": "variance", "weights": {"mean": 1.0, "rms": 0.0}})

    losses = compute_loss(model, train_data, scales, cfg)
    losses["total"].backward()

    assert set(losses) == {"mean", "total"}
    assert all(parameter.grad is None for parameter in model.heads["rms"].parameters())
    assert all(parameter.grad is not None for parameter in model.heads["mean"].parameters())
    assert any(parameter.grad is not None for parameter in model.input_block.parameters())


@pytest.mark.parametrize(
    "weights",
    [
        {"mean": 1.0, "rms": -1.0},
        {"mean": 1.0, "rms": float("nan")},
        {"mean": 1.0, "rms": float("inf")},
        {"mean": 1.0, "rms": 0.0, "tke": 0.5},
        {"mean": 1.0, "rms": 1.0, "tke": 0.0},
    ],
)
def test_invalid_weights_rejected(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
    weights: dict[str, float],
) -> None:
    """Проверяет валидацию всех весов до вычисления loss."""
    model, train_data, scales = _build_problem(data_cfg, model_cfg, sample_df)
    cfg = OmegaConf.create({"normalization": "variance", "weights": weights})

    with pytest.raises(ValueError):
        compute_loss(model, train_data, scales, cfg)


def test_all_zero_weights_rejected(loss_cfg: DictConfig) -> None:
    """Отклоняет конфигурацию со всеми нулевыми весами."""
    cfg = OmegaConf.merge(loss_cfg, {"weights": {"mean": 0.0, "rms": 0.0}})

    with pytest.raises(ValueError, match="positive"):
        validate_loss_weights(cfg)


def test_missing_weight_for_model_output_rejected(
    data_cfg: DictConfig,
    model_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Отклоняет веса, в которых отсутствует выход модели."""
    model, train_data, scales = _build_problem(data_cfg, model_cfg, sample_df)
    cfg = OmegaConf.create({"normalization": "variance", "weights": {"mean": 1.0}})

    with pytest.raises(ValueError, match="Missing loss weight for task: rms"):
        compute_loss(model, train_data, scales, cfg)


def test_normalized_mse_shape_validation() -> None:
    """Проверяет валидацию форм в normalized_mse."""
    target = torch.zeros(4, 2, dtype=torch.float64)
    variance = torch.ones(2, dtype=torch.float64)

    with pytest.raises(ValueError, match="shape"):
        normalized_mse(torch.zeros(4, 3, dtype=torch.float64), target, variance)
