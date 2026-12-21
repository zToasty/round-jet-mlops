"""Загрузка и подготовка экспериментальных данных ЛДА."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_COLUMNS = {"Re", "h_mm", "x_D", "U", "V", "RMSU", "RMSV"}
COORDINATE_COLUMNS = ("Re", "h_mm", "x_D")
TARGET_COLUMNS = ("U", "V", "RMSU", "RMSV")

DATASET_RECOVERY_INSTRUCTIONS = (
    "Проверьте, что файл датасета доступен локально или указан корректный путь "
    "через Hydra (data.dataset_path=...) либо inference.dataset_path=... .\n"
    "Для восстановления из DVC убедитесь, что:\n"
    "  1) рядом с датасетом есть DVC-метаданные (файл *.dvc);\n"
    "  2) настроен локальный DVC remote: "
    "uv run --no-sync dvc remote add --local -d local-storage path/to/dvc-storage;\n"
    "  3) хранилище доступно: uv run --no-sync dvc status -c;\n"
    "  4) после настройки повторите команду либо выполните "
    "uv run --no-sync dvc pull <path-to-dataset>.dvc."
)


class DatasetDownloadError(FileNotFoundError):
    """Ошибка восстановления отсутствующего датасета через DVC."""


def resolve_dataset_path(
    dataset_path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Разрешает путь к датасету относительно корня проекта."""
    path = Path(dataset_path).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def download_data(
    dataset_path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Возвращает существующий датасет или восстанавливает его через DVC.

    Если файл уже существует, он не перезаписывается и DVC не вызывается.
    При отсутствии файла выполняется ``dvc pull`` через Python API DVC для
    соответствующего ``*.dvc``-файла.

    Args:
        dataset_path: Путь к CSV-файлу датасета (абсолютный или относительно
            корня проекта).
        project_root: Корень DVC-репозитория проекта.

    Returns:
        Абсолютный путь к существующему файлу датасета.

    Raises:
        DatasetDownloadError: Если файл отсутствует, DVC-метаданные не найдены,
            remote не настроен или хранилище недоступно.
    """
    root = Path(project_root).resolve()
    path = resolve_dataset_path(dataset_path, root)

    if path.is_file():
        return path

    metadata_path = Path(f"{path}.dvc")
    if not metadata_path.is_file():
        raise DatasetDownloadError(
            f"Датасет не найден: {path}. DVC-метаданные также отсутствуют: {metadata_path}.\n"
            f"{DATASET_RECOVERY_INSTRUCTIONS}"
        )

    try:
        from dvc.repo import Repo

        repo = Repo(root_dir=str(root))
    except Exception as exc:
        raise DatasetDownloadError(
            f"Не удалось открыть DVC-репозиторий для восстановления датасета {path}: {exc}\n"
            f"{DATASET_RECOVERY_INSTRUCTIONS}"
        ) from exc

    try:
        core_config = repo.config.get("core", {})
        remote_configs = repo.config.get("remote", {})
        default_remote = core_config.get("remote")

        if not remote_configs:
            raise DatasetDownloadError(
                f"DVC remote не настроен, поэтому датасет {path} нельзя восстановить.\n"
                f"{DATASET_RECOVERY_INSTRUCTIONS}"
            )

        if not default_remote:
            raise DatasetDownloadError(
                f"В конфигурации DVC не задан remote по умолчанию (core.remote), "
                f"поэтому датасет {path} нельзя восстановить.\n"
                f"{DATASET_RECOVERY_INSTRUCTIONS}"
            )

        if default_remote not in remote_configs:
            raise DatasetDownloadError(
                f"DVC remote '{default_remote}' не найден в конфигурации, "
                f"поэтому датасет {path} нельзя восстановить.\n"
                f"{DATASET_RECOVERY_INSTRUCTIONS}"
            )

        try:
            repo.pull(targets=[str(metadata_path)])
        except Exception as exc:
            raise DatasetDownloadError(
                f"Не удалось восстановить датасет {path} через DVC из remote "
                f"'{default_remote}': {exc}\n"
                f"{DATASET_RECOVERY_INSTRUCTIONS}"
            ) from exc
    finally:
        close_repo = getattr(repo, "close", None)
        if callable(close_repo):
            close_repo()

    if not path.is_file():
        raise DatasetDownloadError(
            f"После выполнения dvc pull файл датасета не появился: {path}.\n"
            f"{DATASET_RECOVERY_INSTRUCTIONS}"
        )

    return path


def load_data(cfg: DictConfig) -> pd.DataFrame:
    """Загружает и проверяет экспериментальные данные свободной круглой струи.

    При отсутствии CSV-файла автоматически пытается восстановить его через DVC.

    Args:
        cfg: Конфигурация экспериментальных данных.

    Returns:
        DataFrame с данными для выбранных чисел Рейнольдса.

    Raises:
        DatasetDownloadError: Если файл с данными отсутствует и не может быть
            восстановлен через DVC.
        ValueError: Если отсутствуют обязательные столбцы, заданные режимы,
            обнаружены нечисловые или бесконечные значения, дубликаты координат
            либо отрицательные пульсации.
    """

    path = download_data(cfg.dataset_path, PROJECT_ROOT)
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


def normalize_inputs(
    df: pd.DataFrame,
    cfg: DictConfig,
) -> pd.DataFrame:
    """Выполняет обезразмеривание входных координат модели.

    Args:
        df: DataFrame с колонками ``Re``, ``h_mm``, ``x_D``.
        cfg: Конфигурация экспериментальных данных.

    Returns:
        DataFrame с дополнительными безразмерными признаками X, Z, R.
    """

    df = df.copy()

    df["X"] = df["x_D"]
    df["Z"] = df["h_mm"] / cfg.diameter_mm
    df["R"] = df["Re"] / cfg.re_ref

    return df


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

    df = normalize_inputs(df, cfg)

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


class _FullBatchDataset(Dataset[dict[int, dict[str, torch.Tensor]]]):
    """Повторяет один полный батч без перемешивания и изменения состава."""

    def __init__(
        self,
        batch: dict[int, dict[str, torch.Tensor]],
        length: int,
    ) -> None:
        if length <= 0:
            raise ValueError("length must be positive")

        self._batch = batch
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[int, dict[str, torch.Tensor]]:
        return self._batch


class JetDataModule(LightningDataModule):
    """LightningDataModule с полнобатчевой подачей данных по числам Рейнольдса.

    Один батч содержит все точки соответствующей выборки, сгруппированные
    по Re. Перемешивание отсутствует, поэтому относительный вклад режимов
    и один шаг оптимизатора совпадают с исходной реализацией.

    Args:
        cfg: Конфигурация экспериментальных данных.
        steps_per_epoch: Количество полных батчей в одной эпохе.
    """

    def __init__(
        self,
        cfg: DictConfig,
        steps_per_epoch: int = 1,
    ) -> None:
        super().__init__()

        if steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")

        self.cfg = cfg
        self.steps_per_epoch = steps_per_epoch

        self._train_data: dict[int, dict[str, torch.Tensor]] | None = None
        self._val_data: dict[int, dict[str, torch.Tensor]] | None = None
        self._scales: dict[int, dict[str, torch.Tensor]] | None = None

    def setup(self, stage: str | None = None) -> None:
        """Загружает данные один раз и вычисляет дисперсии только по train."""
        if self._train_data is not None and self._val_data is not None and self._scales is not None:
            return

        df = load_data(self.cfg)
        train_df, val_df = split_data(df, self.cfg)

        train_df = normalize_data(train_df, self.cfg)
        val_df = normalize_data(val_df, self.cfg)

        self._train_data = prepare_tensors(train_df, dtype=torch.float64, device="cpu")
        self._val_data = prepare_tensors(val_df, dtype=torch.float64, device="cpu")
        self._scales = compute_loss_scales(self._train_data)

    def _ensure_setup(self) -> None:
        """Гарантирует, что данные и масштабы уже подготовлены."""
        if self._train_data is None or self._val_data is None or self._scales is None:
            self.setup()

    @property
    def train_batch(self) -> dict[int, dict[str, torch.Tensor]]:
        """Возвращает полный обучающий батч, сгруппированный по Re."""
        self._ensure_setup()
        if self._train_data is None:
            raise RuntimeError("Training data is not initialized")
        return self._train_data

    @property
    def val_batch(self) -> dict[int, dict[str, torch.Tensor]]:
        """Возвращает полный проверочный батч, сгруппированный по Re."""
        self._ensure_setup()
        if self._val_data is None:
            raise RuntimeError("Validation data is not initialized")
        return self._val_data

    @property
    def scales(self) -> dict[int, dict[str, torch.Tensor]]:
        """Возвращает дисперсии целевых величин, вычисленные по train."""
        self._ensure_setup()
        if self._scales is None:
            raise RuntimeError("Loss scales are not initialized")
        return self._scales

    @property
    def reynolds(self) -> tuple[int, ...]:
        """Возвращает числа Рейнольдса в порядке группировки."""
        return tuple(self.train_batch.keys())

    def train_dataloader(self) -> DataLoader:
        """Создаёт DataLoader с полным обучающим батчем на каждый шаг."""
        return DataLoader(
            _FullBatchDataset(self.train_batch, length=self.steps_per_epoch),
            batch_size=None,
            shuffle=False,
            num_workers=0,
        )

    def val_dataloader(self) -> DataLoader:
        """Создаёт DataLoader с полным проверочным батчем."""
        return DataLoader(
            _FullBatchDataset(self.val_batch, length=1),
            batch_size=None,
            shuffle=False,
            num_workers=0,
        )
