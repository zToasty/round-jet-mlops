"""Общие фикстуры для тестов."""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def data_cfg() -> DictConfig:
    """Возвращает конфигурацию экспериментальных данных."""
    return OmegaConf.load(CONFIG_ROOT / "data" / "round_jet.yaml")


@pytest.fixture
def model_cfg() -> DictConfig:
    """Возвращает конфигурацию модели MultiTaskJetMLP."""
    return OmegaConf.load(CONFIG_ROOT / "model" / "multitask.yaml")


@pytest.fixture
def loss_cfg() -> DictConfig:
    """Возвращает конфигурацию функции потерь."""
    return OmegaConf.load(CONFIG_ROOT / "loss" / "normalized.yaml")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Создаёт синтетический DataFrame со всеми экспериментальными сечениями."""
    rows = []
    index = 0

    for re in (5500, 11000):
        for h_mm in (2, 10, 20, 50, 100, 150, 200, 240):
            for x_D in (-1.0, -0.5, 0.0, 0.5, 1.0):
                index += 1
                rows.append(
                    {
                        "Re": re,
                        "h_mm": h_mm,
                        "x_D": x_D,
                        "U": 1.0 + 0.1 * index + 0.05 * x_D,
                        "V": -0.2 + 0.01 * index - 0.03 * x_D,
                        "RMSU": 0.3 + 0.002 * index + 0.01 * abs(x_D),
                        "RMSV": 0.2 + 0.001 * index + 0.02 * abs(x_D),
                    }
                )

    return pd.DataFrame(rows)
