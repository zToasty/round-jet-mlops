"""Тесты интеграции MLflow Tracking с обучением."""

import hashlib
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch import Callback
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig

from round_jet_mlops.tracking import (
    build_auto_run_name,
    create_mlflow_logger,
    resolve_tracking_uri,
)
from round_jet_mlops.train import run_training

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENT_NAME = "round-jet-multitask-test"


def _compose_cfg(
    *,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Собирает конфигурацию Hydra для тестов tracking."""
    base_overrides = [
        "training.accelerator=cpu",
        "training.precision=64-true",
        "training.seed=42",
        f"tracking.experiment_name={EXPERIMENT_NAME}",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="config",
            overrides=[*base_overrides, *(overrides or [])],
        )


def _prepare_tracking_cfg(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    *,
    enabled: bool = True,
    n_steps: int = 4,
    log_every: int = 2,
    rms_weight: float = 0.5,
    run_name: str | None = "test_run",
    log_artifacts: bool = True,
    log_checkpoints: bool = True,
    evaluation_enabled: bool = False,
    visualization_enabled: bool = False,
) -> tuple[DictConfig, str, Path, Path]:
    """Создаёт конфигурацию с изолированным временным SQLite-хранилищем MLflow."""
    data_path = tmp_path / "profile_statistics.csv"
    sample_df.to_csv(data_path, index=False)

    db_path = tmp_path / "mlruns" / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    cfg = _compose_cfg(
        overrides=[
            f"training.n_steps={n_steps}",
            f"training.log_every={log_every}",
            f"tracking.enabled={str(enabled).lower()}",
            f"tracking.log_artifacts={str(log_artifacts).lower()}",
            f"tracking.log_checkpoints={str(log_checkpoints).lower()}",
            f"evaluation.enabled={str(evaluation_enabled).lower()}",
            "evaluation.device=cpu",
            f"visualization.enabled={str(visualization_enabled).lower()}",
            "loss.weights.mean=1.0",
            f"loss.weights.rms={rms_weight}",
        ]
    )
    cfg.data.dataset_path = str(data_path)
    cfg.tracking.tracking_uri = tracking_uri
    cfg.tracking.run_name = run_name

    return cfg, tracking_uri, db_path, data_path


def _metric_values_by_step(
    client: MlflowClient,
    run_id: str,
    metric_name: str,
) -> dict[int, float]:
    """Возвращает историю метрики в виде словаря step -> value."""
    history = client.get_metric_history(run_id, metric_name)
    return {int(metric.step): float(metric.value) for metric in history}


def test_default_tracking_config_is_portable(tmp_path: Path) -> None:
    """Проверяет параметры конфигурации MLflow и разрешение путей."""
    cfg = _compose_cfg(overrides=["tracking.experiment_name=round-jet-multitask"])

    assert cfg.tracking.enabled is True
    assert cfg.tracking.tracking_uri == "sqlite:///mlruns/mlflow.db"
    assert cfg.tracking.experiment_name == "round-jet-multitask"
    assert cfg.tracking.run_name is None
    assert cfg.tracking.log_artifacts is True
    assert cfg.tracking.log_checkpoints is True

    resolved_uri, artifact_location = resolve_tracking_uri(
        str(cfg.tracking.tracking_uri),
        project_root=tmp_path,
    )
    expected_db = (tmp_path / "mlruns" / "mlflow.db").resolve()
    assert resolved_uri == f"sqlite:///{expected_db.as_posix()}"
    assert artifact_location == (expected_db.parent / "mlartifacts").as_posix()
    assert expected_db.parent.is_dir()


def test_auto_run_name_from_configuration(tmp_path: Path) -> None:
    """Проверяет автоматическое имя MLflow run по конфигурации."""
    cfg = _compose_cfg(
        overrides=[
            "training.seed=42",
            "model.activation=tanh",
            "loss.weights.rms=1.0",
        ]
    )
    assert build_auto_run_name(cfg) == "tanh_rms1_seed42"

    cfg_softplus = _compose_cfg(
        overrides=[
            "training.seed=42",
            "model.activation=softplus",
            "loss.weights.rms=0.5",
        ]
    )
    assert build_auto_run_name(cfg_softplus) == "softplus_rms0.5_seed42"

    cfg_gelu = _compose_cfg(
        overrides=[
            "training.seed=42",
            "model.activation=gelu",
            "loss.weights.rms=1.0",
        ]
    )
    assert build_auto_run_name(cfg_gelu) == "gelu_rms1_seed42"


def test_auto_run_name_is_used_when_tracking_run_name_is_null(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет запись автоматического имени в MLflow при run_name=null."""
    cfg, tracking_uri, _, _ = _prepare_tracking_cfg(
        tmp_path,
        sample_df,
        n_steps=1,
        log_every=100,
        rms_weight=0.5,
        run_name=None,
    )
    run_dir = tmp_path / "run_auto_name"

    run_training(cfg, run_dir)

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["mlflow.runName"] == "tanh_rms0.5_seed42"


def test_mlflow_run_logs_params_metrics_and_artifacts(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет один успешный run, параметры, метрики, артефакты и статус."""
    cfg, tracking_uri, db_path, data_path = _prepare_tracking_cfg(tmp_path, sample_df)
    run_dir = tmp_path / "run"

    run_training(cfg, run_dir)

    assert db_path.is_file()
    assert not (run_dir / "mlruns").exists()
    assert not any(run_dir.rglob("mlflow.db"))

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1

    run = runs[0]
    run_id = run.info.run_id
    assert run.info.status == "FINISHED"
    assert run.data.tags["mlflow.runName"] == "test_run"

    params = run.data.params
    assert params["model.class"] == "MultiTaskJetMLP"
    assert params["model.activation"] == "tanh"
    assert "16" in params["model.input_dims"] and "64" in params["model.input_dims"]
    assert "64" in params["model.residual_dims"]
    assert "32" in params["model.head_dims"]
    assert int(params["model.trainable_parameters"]) > 0
    assert params["training.optimizer"] == "adam"
    assert float(params["training.learning_rate"]) == pytest.approx(0.001)
    assert int(params["training.seed"]) == 42
    assert int(params["training.n_steps"]) == 4
    assert int(params["training.max_steps"]) == 4
    assert float(params["loss.weights.mean"]) == pytest.approx(1.0)
    assert float(params["loss.weights.rms"]) == pytest.approx(0.5)
    assert "5500" in params["data.reynolds"] and "11000" in params["data.reynolds"]
    assert "2" in params["data.train_h_mm"]
    assert "10" in params["data.val_h_mm"]
    assert float(params["data.diameter_mm"]) == pytest.approx(9.5)
    assert float(params["data.velocity_scale"]) == pytest.approx(10.0)
    assert float(params["data.re_ref"]) == pytest.approx(5500.0)
    assert int(params["dataset.train_points"]) == 60
    assert int(params["dataset.val_points"]) == 20
    assert int(params["dataset.total_points"]) == 80
    assert params["dataset.sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert params["python.version"] == platform.python_version()
    assert params["torch.version"] == torch.__version__
    assert params["lightning.version"] == pl.__version__
    assert "git.commit" in params
    assert "git.branch" in params
    assert params["git.dirty"] in {"True", "False", "unknown"}
    assert params["runtime.device"] == "cpu"
    assert params["runtime.dtype"] == "torch.float64"
    assert "loss_scales.Re5500.mean.0" in params

    history = pd.read_csv(run_dir / "training_history.csv")
    assert history["step"].tolist() == [0, 2, 4]

    for key in (
        "train_total",
        "train_mean",
        "train_rms",
        "val_total",
        "val_mean",
        "val_rms",
        "time_s",
    ):
        metric_history = _metric_values_by_step(client, run_id, key)
        assert sorted(metric_history) == history["step"].tolist()
        for step, expected in zip(history["step"], history[key], strict=True):
            assert metric_history[int(step)] == pytest.approx(
                float(expected),
                rel=0.0,
                abs=1e-12,
            )

    lr_history = _metric_values_by_step(client, run_id, "learning_rate")
    assert sorted(lr_history) == history["step"].tolist()
    for value in lr_history.values():
        assert value == pytest.approx(0.001)

    best_row = history.loc[history["val_total"].idxmin()]
    final_row = history.iloc[-1]
    final_metrics = client.get_run(run_id).data.metrics
    assert final_metrics["best_step"] == pytest.approx(float(best_row["step"]))
    assert final_metrics["best_val_total"] == pytest.approx(float(best_row["val_total"]))
    assert final_metrics["final_train_total"] == pytest.approx(float(final_row["train_total"]))
    assert final_metrics["final_val_total"] == pytest.approx(float(final_row["val_total"]))
    assert final_metrics["training_time_s"] >= float(final_row["time_s"])

    artifact_names = {artifact.path for artifact in client.list_artifacts(run_id)}
    assert artifact_names == {
        "config.yaml",
        "training_history.csv",
        "model_architecture.txt",
        "best.ckpt",
        "last.ckpt",
    }
    assert not any("profile_statistics" in name for name in artifact_names)

    download_dir = tmp_path / "downloaded"
    config_artifact = Path(client.download_artifacts(run_id, "config.yaml", download_dir))
    config_text = config_artifact.read_text(encoding="utf-8")
    assert "n_steps: 4" in config_text
    assert "weights:" in config_text
    assert "${" not in config_text

    architecture_artifact = Path(
        client.download_artifacts(run_id, "model_architecture.txt", download_dir)
    )
    assert "MultiTaskJetMLP" in architecture_artifact.read_text(encoding="utf-8")

    history_artifact = Path(client.download_artifacts(run_id, "training_history.csv", download_dir))
    assert history_artifact.read_text(encoding="utf-8") == (
        run_dir / "training_history.csv"
    ).read_text(encoding="utf-8")

    artifact_location = Path(client.get_experiment(experiment.experiment_id).artifact_location)
    assert tmp_path.resolve() in artifact_location.resolve().parents
    assert run_dir.resolve() not in artifact_location.resolve().parents


def test_tracking_disabled_does_not_create_mlflow_storage(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет обучение с выключенным MLflow Tracking."""
    cfg, _, db_path, _ = _prepare_tracking_cfg(
        tmp_path,
        sample_df,
        enabled=False,
        n_steps=2,
        log_every=100,
    )
    run_dir = tmp_path / "run_disabled"

    _, trainer = run_training(cfg, run_dir)

    assert not db_path.exists()
    assert not db_path.parent.exists()
    assert trainer.loggers == []
    assert (run_dir / "training_history.csv").is_file()
    assert (run_dir / "best.ckpt").is_file()
    assert (run_dir / "last.ckpt").is_file()
    assert trainer.global_step == 2


def test_mlflow_logs_auto_evaluation_metrics_and_artifact_copies(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет автоматическую оценку best checkpoint после обучения."""
    cfg, tracking_uri, _, _ = _prepare_tracking_cfg(
        tmp_path,
        sample_df,
        n_steps=2,
        log_every=100,
        run_name="auto_eval_run",
        evaluation_enabled=True,
    )
    run_dir = tmp_path / "run_auto_eval"

    _, trainer = run_training(cfg, run_dir)

    assert trainer.global_step == 2
    eval_dir = run_dir / "evaluation" / "best"
    assert (eval_dir / "predictions.csv").is_file()
    assert (eval_dir / "metrics.csv").is_file()
    assert (eval_dir / "metrics_summary.csv").is_file()

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    run_id = run.info.run_id
    assert run.info.status == "FINISHED"

    artifacts = {artifact.path for artifact in client.list_artifacts(run_id)}
    assert "metrics.csv" in artifacts
    assert "metrics_summary.csv" in artifacts
    assert "predictions.csv" not in artifacts
    assert "best.ckpt" in artifacts
    assert "last.ckpt" in artifacts
    assert not any("profile_statistics" in name for name in artifacts)

    summary = pd.read_csv(eval_dir / "metrics_summary.csv")
    logged_metrics = client.get_run(run_id).data.metrics
    expected_keys = {
        f"{prefix}_{metric_name.lower()}_{component}"
        for prefix in ("train", "val")
        for metric_name in ("MAE", "RMSE", "R2")
        for component in ("U", "V", "RMSU", "RMSV")
    }
    assert expected_keys.issubset(logged_metrics)
    for row in summary.itertuples(index=False):
        prefix = "val" if row.split == "validation" else "train"
        for metric_name in ("MAE", "RMSE", "R2"):
            value = float(getattr(row, metric_name))
            if np.isfinite(value):
                key = f"{prefix}_{metric_name.lower()}_{row.component}"
                assert logged_metrics[key] == pytest.approx(value, rel=0.0, abs=1e-12)


def test_mlflow_artifact_flags_respected(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет отключение загрузки артефактов и чекпоинтов в MLflow."""
    cfg, tracking_uri, _, _ = _prepare_tracking_cfg(
        tmp_path,
        sample_df,
        n_steps=1,
        log_every=100,
        log_artifacts=False,
        log_checkpoints=False,
    )
    run_dir = tmp_path / "run_no_artifacts"

    run_training(cfg, run_dir)

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FINISHED"
    assert client.list_artifacts(runs[0].info.run_id) == []
    assert (run_dir / "best.ckpt").is_file()
    assert (run_dir / "last.ckpt").is_file()


def _find_free_port() -> int:
    """Возвращает свободный локальный TCP-порт для временного сервера."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Останавливает процесс MLflow Server вместе с дочерними процессами."""
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            process.terminate()
    try:
        process.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5.0)


@contextmanager
def _run_local_mlflow_server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """Запускает изолированный MLflow Server с временной БД и артефактами."""
    server_root = tmp_path / "mlflow_server"
    server_root.mkdir()
    db_path = server_root / "mlflow.db"
    artifacts_dir = tmp_path / "server_artifacts"
    artifacts_dir.mkdir()
    port = _find_free_port()
    server_uri = f"http://127.0.0.1:{port}"
    log_path = server_root / "server.log"
    backend_uri = f"sqlite:///{db_path.as_posix()}"

    env = os.environ.copy()
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        backend_uri,
        "--default-artifact-root",
        artifacts_dir.as_uri(),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
    ]

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=tmp_path,
            env=env,
        )
        try:
            deadline = time.monotonic() + 30.0
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    log_file.flush()
                    raise RuntimeError(
                        "MLflow server exited before startup:\n"
                        f"{log_path.read_text(encoding='utf-8')}"
                    )
                try:
                    with urllib.request.urlopen(f"{server_uri}/health", timeout=1.0) as response:
                        if response.status == 200:
                            break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                time.sleep(0.2)
            else:
                log_file.flush()
                raise RuntimeError(
                    f"MLflow server did not start ({last_error}):\n"
                    f"{log_path.read_text(encoding='utf-8')}"
                )

            yield server_uri, artifacts_dir
        finally:
            _terminate_process_tree(process)


def _local_artifact_path(artifact_location: str) -> Path:
    """Преобразует file:// URI сервера MLflow в локальный путь для проверки."""
    parsed = urlparse(artifact_location)
    if parsed.scheme == "file":
        raw_path = unquote(parsed.path)
        if os.name == "nt" and raw_path.startswith("/"):
            raw_path = raw_path[1:]
        return Path(raw_path).resolve()
    return Path(artifact_location).resolve()


def test_server_tracking_config_and_http_uri(tmp_path: Path) -> None:
    """Проверяет конфигурацию tracking=server и отсутствие локального пути артефактов."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["tracking=server"])

    assert cfg.tracking.enabled is True
    assert cfg.tracking.tracking_uri == "http://127.0.0.1:8080"
    assert cfg.tracking.experiment_name == "round-jet-multitask"

    resolved_uri, artifact_location = resolve_tracking_uri(
        str(cfg.tracking.tracking_uri),
        project_root=tmp_path,
    )
    assert resolved_uri == "http://127.0.0.1:8080"
    assert artifact_location is None
    assert not (tmp_path / "mlruns").exists()


def test_server_tracking_can_be_disabled() -> None:
    """Проверяет, что tracking=server поддерживает tracking.enabled=false."""
    cfg = _compose_cfg(overrides=["tracking=server", "tracking.enabled=false"])

    assert cfg.tracking.enabled is False
    assert cfg.tracking.tracking_uri == "http://127.0.0.1:8080"
    assert create_mlflow_logger(cfg) is None


def test_mlflow_server_tracking_end_to_end(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет обучение в серверном режиме на временном MLflow Server."""
    with _run_local_mlflow_server(tmp_path) as (server_uri, server_artifacts):
        data_path = tmp_path / "profile_statistics.csv"
        sample_df.to_csv(data_path, index=False)
        cfg = _compose_cfg(
            overrides=[
                "tracking=server",
                "training.n_steps=2",
                "training.log_every=100",
                "tracking.run_name=server_run",
                "evaluation.enabled=false",
                "visualization.enabled=false",
            ]
        )
        cfg.data.dataset_path = str(data_path)
        cfg.tracking.tracking_uri = server_uri
        run_dir = tmp_path / "server_run_dir"

        run_training(cfg, run_dir)

        assert not (run_dir / "mlruns").exists()
        assert not any(run_dir.rglob("mlflow.db"))

        client = MlflowClient(server_uri)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        assert experiment is not None
        artifact_path = _local_artifact_path(experiment.artifact_location)
        assert server_artifacts.resolve() in artifact_path.parents
        assert run_dir.resolve() not in artifact_path.parents

        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs) == 1
        run = runs[0]
        run_id = run.info.run_id
        assert run.info.status == "FINISHED"
        assert run.data.tags["mlflow.runName"] == "server_run"
        assert run.data.params["model.class"] == "MultiTaskJetMLP"
        assert (
            run.data.params["dataset.sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
        )
        assert "git.commit" in run.data.params
        assert run.data.params["tracking.tracking_uri"] == server_uri

        artifact_names = {artifact.path for artifact in client.list_artifacts(run_id)}
        assert artifact_names == {
            "config.yaml",
            "training_history.csv",
            "model_architecture.txt",
            "best.ckpt",
            "last.ckpt",
        }
        assert not any("profile_statistics" in name for name in artifact_names)

        download_dir = tmp_path / "server_downloaded"
        config_artifact = Path(client.download_artifacts(run_id, "config.yaml", download_dir))
        config_text = config_artifact.read_text(encoding="utf-8")
        assert "n_steps: 2" in config_text
        assert "${" not in config_text


class _FailingCallback(Callback):
    """Callback, вызывающий ошибку после первого шага обучения."""

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        if trainer.global_step >= 1:
            raise RuntimeError("forced training failure")


def test_mlflow_run_marked_failed_on_exception(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет статус FAILED при исключении во время обучения."""
    cfg, tracking_uri, _, _ = _prepare_tracking_cfg(
        tmp_path,
        sample_df,
        n_steps=2,
        log_every=100,
        run_name="failing_run",
    )
    run_dir = tmp_path / "run_failed"

    with pytest.raises(RuntimeError, match="forced training failure"):
        run_training(cfg, run_dir, extra_callbacks=[_FailingCallback()])

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
