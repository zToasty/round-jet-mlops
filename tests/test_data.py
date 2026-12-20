"""Тесты загрузки, разделения и подготовки данных."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.data import (
    compute_loss_scales,
    load_data,
    normalize_data,
    prepare_tensors,
    split_data,
)


def test_load_data_reads_csv_and_filters_reynolds(
    tmp_path: Path,
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет загрузку CSV и фильтрацию по заданным числам Рейнольдса."""
    extra = sample_df.iloc[[0]].copy()
    extra["Re"] = 3000
    path = tmp_path / "profile_statistics.csv"
    pd.concat([sample_df, extra], ignore_index=True).to_csv(path, index=False)

    cfg = OmegaConf.merge(data_cfg, {"dataset_path": str(path)})
    loaded = load_data(cfg)

    assert len(loaded) == len(sample_df)
    assert set(loaded["Re"]) == {5500, 11000}
    assert list(loaded.columns) == list(sample_df.columns)


@pytest.mark.parametrize("column", ["Re", "h_mm", "x_D", "U", "V", "RMSU", "RMSV"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_load_data_rejects_non_finite_values(
    tmp_path: Path,
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
    column: str,
    bad_value: float,
) -> None:
    """Отклоняет NaN и Inf во всех используемых величинах."""
    df = sample_df.copy()
    df[column] = df[column].astype(float)
    df.loc[0, column] = bad_value
    path = tmp_path / "profile_statistics.csv"
    df.to_csv(path, index=False)

    cfg = OmegaConf.merge(data_cfg, {"dataset_path": str(path)})

    with pytest.raises(ValueError, match="Non-finite values"):
        load_data(cfg)


def test_load_data_rejects_negative_rms(
    tmp_path: Path,
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Отклоняет отрицательные значения пульсаций."""
    df = sample_df.copy()
    df.loc[0, "RMSU"] = -0.1
    path = tmp_path / "profile_statistics.csv"
    df.to_csv(path, index=False)

    cfg = OmegaConf.merge(data_cfg, {"dataset_path": str(path)})

    with pytest.raises(ValueError, match="non-negative"):
        load_data(cfg)


def test_load_data_rejects_duplicate_coordinates(
    tmp_path: Path,
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Отклоняет дублирующиеся координаты измерений."""
    df = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    path = tmp_path / "profile_statistics.csv"
    df.to_csv(path, index=False)

    cfg = OmegaConf.merge(data_cfg, {"dataset_path": str(path)})

    with pytest.raises(ValueError, match="Duplicate"):
        load_data(cfg)


def test_split_data_by_sections(data_cfg: DictConfig, sample_df: pd.DataFrame) -> None:
    """Проверяет групповое разделение по сечениям без пересечений."""
    train_df, val_df = split_data(sample_df, data_cfg)

    assert set(train_df["h_mm"]) == set(data_cfg.train_h_mm)
    assert set(val_df["h_mm"]) == set(data_cfg.val_h_mm)
    assert set(train_df["h_mm"]).isdisjoint(set(val_df["h_mm"]))
    assert len(train_df) + len(val_df) == len(sample_df)
    assert set(train_df["Re"]) == {5500, 11000}
    assert set(val_df["Re"]) == {5500, 11000}


def test_split_data_rejects_overlap(data_cfg: DictConfig, sample_df: pd.DataFrame) -> None:
    """Отклоняет пересекающиеся train и validation сечения."""
    cfg = OmegaConf.merge(data_cfg, {"val_h_mm": [2, 10]})

    with pytest.raises(ValueError, match="overlap"):
        split_data(sample_df, cfg)


def test_split_data_rejects_missing_sections(
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Отклоняет конфигурацию с отсутствующим сечением."""
    cfg = OmegaConf.merge(data_cfg, {"val_h_mm": [10, 999]})

    with pytest.raises(ValueError, match="Missing sections"):
        split_data(sample_df, cfg)


def test_normalize_data_uses_original_scales(
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет формулы обезразмеривания и сохранение исходных колонок."""
    normalized = normalize_data(sample_df, data_cfg)

    np.testing.assert_allclose(normalized["X"], sample_df["x_D"])
    np.testing.assert_allclose(normalized["Z"], sample_df["h_mm"] / 9.5)
    np.testing.assert_allclose(normalized["R"], sample_df["Re"] / 5500.0)
    np.testing.assert_allclose(normalized["u"], sample_df["U"] / 10.0)
    np.testing.assert_allclose(normalized["v"], sample_df["V"] / 10.0)
    np.testing.assert_allclose(normalized["rms_u"], sample_df["RMSU"] / 10.0)
    np.testing.assert_allclose(normalized["rms_v"], sample_df["RMSV"] / 10.0)
    assert "U" in normalized.columns
    assert "RMSV" in normalized.columns


def test_prepare_tensors_shapes_and_dtype(
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет формы, dtype и группировку тензоров по Re."""
    train_df, _ = split_data(sample_df, data_cfg)
    normalized = normalize_data(train_df, data_cfg)
    tensors = prepare_tensors(normalized)

    assert set(tensors) == {5500, 11000}

    for re, data in tensors.items():
        expected_rows = int((normalized["Re"] == re).sum())
        assert data["X"].shape == (expected_rows, 3)
        assert data["mean"].shape == (expected_rows, 2)
        assert data["rms"].shape == (expected_rows, 2)
        assert data["X"].dtype == torch.float64
        assert data["mean"].dtype == torch.float64
        assert data["rms"].dtype == torch.float64
        assert data["X"].device.type == "cpu"


def test_compute_loss_scales_uses_only_train(
    data_cfg: DictConfig,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет расчёт дисперсий по train с делителем N."""
    train_df, val_df = split_data(sample_df, data_cfg)
    train_data = prepare_tensors(normalize_data(train_df, data_cfg), dtype=torch.float64)
    val_data = prepare_tensors(normalize_data(val_df, data_cfg), dtype=torch.float64)

    scales = compute_loss_scales(train_data)

    for re, data in train_data.items():
        for group in ("mean", "rms"):
            expected = torch.var(data[group], dim=0, correction=0)
            torch.testing.assert_close(scales[re][group], expected, rtol=0.0, atol=0.0)

    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_data = prepare_tensors(normalize_data(combined_df, data_cfg), dtype=torch.float64)
    combined_scales = compute_loss_scales(combined_data)

    for re in train_data:
        for group in ("mean", "rms"):
            assert not torch.allclose(scales[re][group], combined_scales[re][group])

    modified_val_data = {re: {k: v.clone() for k, v in d.items()} for re, d in val_data.items()}
    for data in modified_val_data.values():
        data["mean"] = data["mean"] * 100.0
        data["rms"] = data["rms"] + 50.0
    scales_with_modified_val = compute_loss_scales(train_data)

    for re in scales:
        for group in ("mean", "rms"):
            torch.testing.assert_close(
                scales_with_modified_val[re][group],
                scales[re][group],
                rtol=0.0,
                atol=0.0,
            )


def test_compute_loss_scales_rejects_constant_targets() -> None:
    """Отклоняет нулевую дисперсию целевых величин."""
    data = {
        5500: {
            "X": torch.zeros(4, 3, dtype=torch.float64),
            "mean": torch.ones(4, 2, dtype=torch.float64),
            "rms": torch.stack(
                [torch.ones(4, dtype=torch.float64), torch.arange(4, dtype=torch.float64)],
                dim=1,
            ),
        }
    }

    with pytest.raises(ValueError, match="Invalid variance"):
        compute_loss_scales(data)
