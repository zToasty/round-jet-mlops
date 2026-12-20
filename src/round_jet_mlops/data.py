"""Загрузка и подготовка экспериментальных данных ЛДА."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_COLUMNS = {"Re", "h_mm", "x_D", "U", "V", "RMSU", "RMSV"}
COORDINATE_COLUMNS = ("Re", "h_mm", "x_D")
TARGET_COLUMNS = ("U", "V", "RMSU", "RMSV")


def load_data(cfg: DictConfig) -> pd.DataFrame:
    """Загружает и проверяет экспериментальные данные свободной круглой струи.

    Args:
        cfg: Конфигурация экспериментальных данных.

    Returns:
        DataFrame с данными для выбранных чисел Рейнольдса.

    Raises:
        FileNotFoundError: Если файл с данными не найден.
        ValueError: Если отсутствуют обязательные столбцы, заданные режимы,
            обнаружены нечисловые или бесконечные значения, дубликаты координат
            либо отрицательные пульсации.
    """

    path = PROJECT_ROOT / cfg.dataset_path

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    used_columns = (*COORDINATE_COLUMNS, *TARGET_COLUMNS)
    non_finite_columns = [
        column for column in used_columns if not np.isfinite(df[column].to_numpy(dtype=float)).all()
    ]
    if non_finite_columns:
        raise ValueError(f"Non-finite values in columns: {non_finite_columns}")

    missing_re = set(cfg.reynolds) - set(df["Re"].unique())
    if missing_re:
        raise ValueError(f"Missing Reynolds numbers: {missing_re}")

    df = df[df["Re"].isin(cfg.reynolds)].copy()

    if df.duplicated(subset=list(COORDINATE_COLUMNS)).any():
        raise ValueError("Duplicate measurement coordinates")

    if (df[["RMSU", "RMSV"]] < 0).any().any():
        raise ValueError("RMS values must be non-negative")

    return df.reset_index(drop=True)


def split_data(
    df: pd.DataFrame,
    cfg: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяет экспериментальные данные по расстоянию от сопла.

    Каждое поперечное сечение целиком включается в обучающую
    или проверочную выборку для всех чисел Рейнольдса.

    Args:
        df: DataFrame с экспериментальными данными.
        cfg: Конфигурация экспериментальных данных.

    Returns:
        Обучающая и проверочная выборки.

    Raises:
        ValueError: Если выборки пересекаются или отсутствуют
            заданные сечения.
    """

    train_h = set(cfg.train_h_mm)
    val_h = set(cfg.val_h_mm)

    if train_h & val_h:
        raise ValueError("Training and validation sections overlap")

    for re in cfg.reynolds:
        available_h = set(df.loc[df["Re"] == re, "h_mm"])
        missing_h = (train_h | val_h) - available_h

        if missing_h:
            raise ValueError(f"Missing sections for Re={re}: {missing_h}")

    train_df = df[df["h_mm"].isin(train_h)].copy()
    val_df = df[df["h_mm"].isin(val_h)].copy()

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
    )


def normalize_data(
    df: pd.DataFrame,
    cfg: DictConfig,
) -> pd.DataFrame:
    """Выполняет обезразмеривание координат и характеристик скорости.

    Исходные столбцы сохраняются для последующего расчёта
    метрик и визуализации результатов в физических единицах.

    Args:
        df: DataFrame с экспериментальными данными.
        cfg: Конфигурация экспериментальных данных.

    Returns:
        DataFrame с дополнительными безразмерными столбцами.
    """

    df = df.copy()

    df["X"] = df["x_D"]
    df["Z"] = df["h_mm"] / cfg.diameter_mm
    df["R"] = df["Re"] / cfg.re_ref

    df["u"] = df["U"] / cfg.velocity_scale
    df["v"] = df["V"] / cfg.velocity_scale

    df["rms_u"] = df["RMSU"] / cfg.velocity_scale
    df["rms_v"] = df["RMSV"] / cfg.velocity_scale

    return df


def prepare_tensors(
    df: pd.DataFrame,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> dict[int, dict[str, torch.Tensor]]:
    """Формирует тензоры входных признаков и целевых величин по числам Рейнольдса.

    Args:
        df: DataFrame с безразмерными данными.
        dtype: Тип данных тензоров PyTorch.
        device: Устройство размещения тензоров.

    Returns:
        Словарь, ключами которого являются числа Рейнольдса.
        Для каждого режима сохраняются входные признаки,
        средние скорости и среднеквадратичные пульсации.
    """

    data: dict[int, dict[str, torch.Tensor]] = {}

    for re, group in df.groupby("Re"):
        data[int(re)] = {
            "X": torch.tensor(
                group[["X", "Z", "R"]].to_numpy(),
                dtype=dtype,
                device=device,
            ),
            "mean": torch.tensor(
                group[["u", "v"]].to_numpy(),
                dtype=dtype,
                device=device,
            ),
            "rms": torch.tensor(
                group[["rms_u", "rms_v"]].to_numpy(),
                dtype=dtype,
                device=device,
            ),
        }

    return data


def compute_loss_scales(
    train_data: dict[int, dict[str, torch.Tensor]],
) -> dict[int, dict[str, torch.Tensor]]:
    """Вычисляет дисперсии целевых величин для нормировки функции потерь.

    Дисперсии рассчитываются исключительно по обучающей выборке
    с использованием делителя N.

    Args:
        train_data: Тензоры обучающей выборки.

    Returns:
        Словарь дисперсий для каждой группы целевых величин
        и каждого числа Рейнольдса.

    Raises:
        ValueError: Если дисперсия некорректна или равна нулю.
    """

    scales: dict[int, dict[str, torch.Tensor]] = {}

    for re, data in train_data.items():
        scales[re] = {}

        for name in ("mean", "rms"):
            variance = torch.var(
                data[name],
                dim=0,
                correction=0,
            )

            if not torch.isfinite(variance).all() or (variance <= 0).any():
                raise ValueError(f"Invalid variance for Re={re}, group={name}")

            scales[re][name] = variance

    return scales
