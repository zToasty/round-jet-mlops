"""Тесты архитектуры MultiTaskJetMLP."""

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.model import MultiTaskJetMLP


def test_output_shapes_and_rms_non_negativity(model_cfg: DictConfig) -> None:
    """Проверяет формы выходов, dtype и неотрицательность RMS."""
    torch.manual_seed(42)
    model = MultiTaskJetMLP(model_cfg).to(dtype=torch.float64)
    x = torch.randn(11, 3, dtype=torch.float64)

    with torch.no_grad():
        outputs = model(x)

    assert set(outputs) == {"mean", "rms"}
    assert outputs["mean"].shape == (11, 2)
    assert outputs["rms"].shape == (11, 2)
    assert outputs["mean"].dtype == torch.float64
    assert outputs["rms"].dtype == torch.float64
    assert torch.all(outputs["rms"] >= 0)


def test_state_dict_roundtrip_and_key_names(model_cfg: DictConfig) -> None:
    """Проверяет совместимость ключей state_dict и восстановление модели."""
    torch.manual_seed(42)
    source_model = MultiTaskJetMLP(model_cfg).to(dtype=torch.float64)
    state_dict = source_model.state_dict()

    expected_keys = {
        "input_block.layers.0.weight",
        "input_block.layers.2.weight",
        "residual_block.block.layers.0.weight",
        "residual_block.block.layers.2.weight",
        "heads.mean.block.layers.0.weight",
        "heads.mean.output_layer.weight",
        "heads.rms.block.layers.0.weight",
        "heads.rms.output_layer.weight",
    }
    assert expected_keys.issubset(state_dict.keys())

    restored_model = MultiTaskJetMLP(model_cfg).to(dtype=torch.float64)
    restored_model.load_state_dict(state_dict)

    x = torch.randn(5, 3, dtype=torch.float64)
    with torch.no_grad():
        source_outputs = source_model(x)
        restored_outputs = restored_model(x)

    for name in ("mean", "rms"):
        torch.testing.assert_close(source_outputs[name], restored_outputs[name], rtol=0.0, atol=0.0)


def test_invalid_activation_rejected(model_cfg: DictConfig) -> None:
    """Проверяет ошибку при неизвестной функции активации."""
    cfg = OmegaConf.merge(model_cfg, {"activation": "unknown"})

    with pytest.raises(ValueError, match="Unknown activation"):
        MultiTaskJetMLP(cfg)
