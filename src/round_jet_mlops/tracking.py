"""Утилиты MLflow Tracking для обучения MultiTaskJetMLP."""

import hashlib
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.data import PROJECT_ROOT, JetDataModule
from round_jet_mlops.model import MultiTaskLitModule

SQLITE_PREFIX = "sqlite:///"


def flatten_config(
    config: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    """Преобразует вложенную конфигурацию в плоский словарь параметров.

    Args:
        config: Вложенный словарь конфигурации.
        prefix: Префикс ключей текущего уровня вложенности.

    Returns:
        Плоский словарь с ключами, разделёнными точками.
    """

    result: dict[str, Any] = {}

    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else str(key)

        if isinstance(value, Mapping):
            result.update(flatten_config(value, prefix=name))
        elif isinstance(value, (list, tuple)):
            result[name] = str(list(value))
        elif value is None:
            result[name] = "null"
        else:
            result[name] = value

    return result


def resolve_tracking_uri(
    raw_uri: str,
    project_root: Path = PROJECT_ROOT,
) -> tuple[str, str | None]:
    """Разрешает SQLite URI и путь артефактов относительно корня проекта.

    Args:
        raw_uri: URI хранилища MLflow из конфигурации.
        project_root: Корень проекта.

    Returns:
        Разрешённый tracking URI и абсолютный путь для артефактов
        эксперимента (или ``None`` для не-SQLite хранилища, в том числе
        для удалённого HTTP/HTTPS-сервера MLflow, чтобы не передавать
        серверу клиентский локальный путь).
    """

    if raw_uri.startswith(SQLITE_PREFIX):
        raw_path = raw_uri[len(SQLITE_PREFIX) :]
        db_path = Path(raw_path)

        if not db_path.is_absolute():
            db_path = project_root / db_path

        db_path = db_path.resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)

        artifact_dir = db_path.parent / "mlartifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)

        resolved_uri = f"{SQLITE_PREFIX}{db_path.as_posix()}"
        return resolved_uri, artifact_dir.as_posix()

    return raw_uri, None


def resolve_dataset_path(
    dataset_path: str,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Возвращает абсолютный путь к используемому датасету."""
    path = Path(dataset_path)

    if not path.is_absolute():
        path = project_root / path

    return path.resolve()


def sha256_file(path: Path) -> str:
    """Вычисляет SHA-256 файла потоковым чтением."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_git_info(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, str]:
    """Возвращает сведения о текущем состоянии Git-репозитория."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=project_root,
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        return {
            "git.commit": git("rev-parse", "HEAD"),
            "git.branch": git("branch", "--show-current") or "detached",
            "git.dirty": str(bool(git("status", "--porcelain"))),
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "git.commit": "unknown",
            "git.branch": "unknown",
            "git.dirty": "unknown",
        }


def build_tracking_params(
    cfg: DictConfig,
    module: MultiTaskLitModule,
    datamodule: JetDataModule,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Формирует плоский словарь параметров эксперимента для MLflow."""
    config_container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config_container, dict):
        raise TypeError("Expected dictionary configuration")

    params: dict[str, Any] = flatten_config(config_container)

    model = module.model
    params["model.class"] = type(model).__name__
    params["model.trainable_parameters"] = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    params["model.total_parameters"] = sum(parameter.numel() for parameter in model.parameters())

    train_points_by_re = {
        re: int(tensors["X"].shape[0]) for re, tensors in datamodule.train_batch.items()
    }
    val_points_by_re = {
        re: int(tensors["X"].shape[0]) for re, tensors in datamodule.val_batch.items()
    }
    params["dataset.train_points"] = sum(train_points_by_re.values())
    params["dataset.val_points"] = sum(val_points_by_re.values())
    params["dataset.total_points"] = params["dataset.train_points"] + params["dataset.val_points"]

    for re, count in train_points_by_re.items():
        params[f"dataset.train_points.Re{re}"] = count

    for re, count in val_points_by_re.items():
        params[f"dataset.val_points.Re{re}"] = count

    dataset_path = resolve_dataset_path(str(cfg.data.dataset_path), project_root)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    params["dataset.sha256"] = sha256_file(dataset_path)

    params["python.version"] = platform.python_version()
    params["torch.version"] = torch.__version__
    params["lightning.version"] = pl.__version__
    params["training.max_steps"] = (
        int(cfg.training.max_steps) if "max_steps" in cfg.training else int(cfg.training.n_steps)
    )
    params.update(get_git_info(project_root))

    scale_values = module.scale_values.detach().cpu()
    for index, re in enumerate(module.reynolds):
        for group_index, group in enumerate(("mean", "rms")):
            for component_index in range(2):
                params[f"loss_scales.Re{re}.{group}.{component_index}"] = float(
                    scale_values[index, group_index, component_index]
                )

    return params


def build_auto_run_name(cfg: DictConfig) -> str:
    """Формирует имя MLflow run по конфигурации эксперимента."""
    activation = str(cfg.model.activation).strip().lower()
    rms_weight = float(cfg.loss.weights.rms)
    rms_label = f"{rms_weight:g}"
    seed = int(cfg.training.seed)
    return f"{activation}_rms{rms_label}_seed{seed}"


def _ensure_mlflow_stdout_compatibility() -> None:
    """Отключает печать URL MLflow, если кодировка stdout не поддерживает emoji."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "🏃".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        from mlflow.environment_variables import MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT

        MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.set(True)


def create_mlflow_logger(
    cfg: DictConfig,
    default_run_name: str | None = None,
) -> MLFlowLogger | None:
    """Создаёт MLFlowLogger при включённом tracking."""
    if not bool(cfg.tracking.enabled):
        return None

    _ensure_mlflow_stdout_compatibility()
    tracking_uri, artifact_location = resolve_tracking_uri(str(cfg.tracking.tracking_uri))
    configured_run_name = cfg.tracking.get("run_name")
    if configured_run_name not in (None, ""):
        run_name = str(configured_run_name)
    elif "model" in cfg and "loss" in cfg and "training" in cfg:
        run_name = build_auto_run_name(cfg)
    elif default_run_name is not None:
        run_name = default_run_name
    else:
        raise ValueError("Cannot determine MLflow run_name from configuration")

    return MLFlowLogger(
        experiment_name=str(cfg.tracking.experiment_name),
        run_name=run_name,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
        log_model=False,
        synchronous=True,
    )
