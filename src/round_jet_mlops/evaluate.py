"""Оценка качества обученной MultiTaskJetMLP."""

import math
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from round_jet_mlops.predict import (
    COMPONENTS,
    load_checkpoint_module,
    predict_experimental_dataset,
    resolve_checkpoint_path,
    resolve_project_path,
)

METRIC_COLUMNS = ["split", "Re", "h_mm", "component", "n", "MAE", "RMSE", "R2"]
SUMMARY_COLUMNS = ["split", "component", "n", "MAE", "RMSE", "R2"]


@dataclass
class EvaluationResult:
    """Результаты оценки одного checkpoint."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame
    summary: pd.DataFrame
    output_dir: Path


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Вычисляет MAE, RMSE и R² для одного набора значений."""
    if y_true.size == 0 or y_pred.shape != y_true.shape:
        raise ValueError("Expected non-empty arrays of equal shape")

    error = y_pred - y_true
    if not np.isfinite(error).all():
        raise ValueError("Predictions or targets contain non-finite values")

    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))

    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def _true_column(predictions: pd.DataFrame, component: str) -> str:
    """Возвращает имя колонки истинных значений компоненты."""
    if f"{component}_true" in predictions.columns:
        return f"{component}_true"

    if component in predictions.columns:
        return component

    raise ValueError(f"Predictions table lacks true values for {component}")


def _validate_predictions_columns(predictions: pd.DataFrame) -> None:
    """Проверяет обязательные колонки таблицы предсказаний."""
    required = ["split", "Re", "h_mm"]
    missing = [column for column in required if column not in predictions.columns]
    for component in COMPONENTS:
        pred_column = f"{component}_pred"
        if pred_column not in predictions.columns:
            missing.append(pred_column)
        if f"{component}_true" not in predictions.columns and component not in predictions.columns:
            missing.append(f"{component}_true")

    if missing:
        raise ValueError(f"Predictions table lacks columns: {missing}")


def compute_detailed_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет метрики по split, Re, h_mm и компоненте скорости."""
    _validate_predictions_columns(predictions)

    rows: list[dict[str, object]] = []
    group_columns = ["split", "Re", "h_mm"]

    for (split, re, h_mm), group in predictions.groupby(group_columns, sort=True):
        for component in COMPONENTS:
            y_true = group[_true_column(group, component)].to_numpy(dtype=float)
            y_pred = group[f"{component}_pred"].to_numpy(dtype=float)
            metrics = compute_regression_metrics(y_true, y_pred)
            rows.append(
                {
                    "split": split,
                    "Re": int(re),
                    "h_mm": h_mm,
                    "component": component,
                    "n": len(group),
                    **metrics,
                }
            )

    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def compute_metrics_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет агрегированные метрики отдельно для train и validation."""
    _validate_predictions_columns(predictions)

    rows: list[dict[str, object]] = []

    for split in sorted(predictions["split"].unique()):
        split_subset = predictions[predictions["split"] == split]
        for component in COMPONENTS:
            y_true = split_subset[_true_column(split_subset, component)].to_numpy(dtype=float)
            y_pred = split_subset[f"{component}_pred"].to_numpy(dtype=float)
            metrics = compute_regression_metrics(y_true, y_pred)
            rows.append(
                {
                    "split": split,
                    "component": component,
                    "n": len(split_subset),
                    **metrics,
                }
            )

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def compare_checkpoint_metrics(
    best_metrics: pd.DataFrame,
    last_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Сравнивает подробные метрики best и last checkpoint."""
    merge_columns = ["split", "Re", "h_mm", "component", "n"]
    comparison = best_metrics.merge(
        last_metrics,
        on=merge_columns,
        suffixes=("_best", "_last"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not comparison["_merge"].eq("both").all():
        raise ValueError("Checkpoint metrics have different groups")

    comparison = comparison.drop(columns="_merge")
    comparison["delta_MAE"] = comparison["MAE_last"] - comparison["MAE_best"]
    comparison["delta_RMSE"] = comparison["RMSE_last"] - comparison["RMSE_best"]
    comparison["delta_R2"] = comparison["R2_last"] - comparison["R2_best"]

    return comparison[
        [
            "split",
            "Re",
            "h_mm",
            "component",
            "n",
            "MAE_best",
            "MAE_last",
            "delta_MAE",
            "RMSE_best",
            "RMSE_last",
            "delta_RMSE",
            "R2_best",
            "R2_last",
            "delta_R2",
        ]
    ]


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    device: str = "auto",
    dataset_path: str | Path | None = None,
) -> EvaluationResult:
    """Оценивает checkpoint на экспериментальном датасете и сохраняет CSV."""
    module, data_cfg, _ = load_checkpoint_module(
        checkpoint_path,
        device=device,
        dataset_path=dataset_path,
    )
    predictions = predict_experimental_dataset(module, data_cfg)
    metrics = compute_detailed_metrics(predictions)
    summary = compute_metrics_summary(predictions)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path / "predictions.csv", index=False)
    metrics.to_csv(output_path / "metrics.csv", index=False)
    summary.to_csv(output_path / "metrics_summary.csv", index=False)

    return EvaluationResult(
        predictions=predictions,
        metrics=metrics,
        summary=summary,
        output_dir=output_path,
    )


def resolve_evaluation_checkpoints(
    run_dir: str | Path | None = None,
    checkpoint: str | Path = "best",
    checkpoint_path: str | Path | None = None,
) -> list[tuple[str, Path]]:
    """Определяет список checkpoint для оценки: best, last, both или путь."""
    if checkpoint_path is not None:
        path = resolve_checkpoint_path(checkpoint_path=checkpoint_path)
        name = path.stem if path.stem in ("best", "last") else "custom"
        return [(name, path)]

    checkpoint_name = str(checkpoint)
    if checkpoint_name == "both":
        return [
            ("best", resolve_checkpoint_path(run_dir=run_dir, checkpoint="best")),
            ("last", resolve_checkpoint_path(run_dir=run_dir, checkpoint="last")),
        ]

    if checkpoint_name in ("best", "last"):
        return [
            (
                checkpoint_name,
                resolve_checkpoint_path(run_dir=run_dir, checkpoint=checkpoint_name),
            )
        ]

    path = resolve_checkpoint_path(run_dir=run_dir, checkpoint=checkpoint)
    name = path.stem if path.stem in ("best", "last") else "custom"
    return [(name, path)]


def evaluate_checkpoints(
    run_dir: str | Path | None = None,
    checkpoint: str | Path = "best",
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    device: str = "auto",
    dataset_path: str | Path | None = None,
) -> tuple[dict[str, EvaluationResult], pd.DataFrame | None]:
    """Оценивает один или оба checkpoint и формирует их сравнение."""
    checkpoints = resolve_evaluation_checkpoints(
        run_dir=run_dir,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
    )

    if output_dir is not None:
        base_output = resolve_project_path(output_dir)
    elif run_dir is not None:
        base_output = resolve_project_path(run_dir) / "evaluation"
    else:
        base_output = checkpoints[0][1].parent / "evaluation"

    results: dict[str, EvaluationResult] = {}
    for name, path in checkpoints:
        results[name] = evaluate_checkpoint(
            checkpoint_path=path,
            output_dir=base_output / name,
            device=device,
            dataset_path=dataset_path,
        )

    comparison: pd.DataFrame | None = None
    if "best" in results and "last" in results:
        comparison = compare_checkpoint_metrics(
            results["best"].metrics,
            results["last"].metrics,
        )
        comparison.to_csv(base_output / "checkpoint_comparison.csv", index=False)

    return results, comparison


def summary_to_mlflow_metrics(summary: pd.DataFrame) -> dict[str, float]:
    """Формирует агрегированные train/val метрики для MLflow."""
    prefix_map = {"train": "train", "validation": "val"}
    metrics: dict[str, float] = {}

    for row in summary.itertuples(index=False):
        prefix = prefix_map.get(str(row.split), str(row.split))
        for metric_name in ("MAE", "RMSE", "R2"):
            value = float(getattr(row, metric_name))
            if math.isfinite(value):
                key = f"{prefix}_{metric_name.lower()}_{row.component}"
                metrics[key] = value

    return metrics


def auto_evaluate_best_checkpoint(
    run_dir: str | Path,
    device: str = "auto",
    dataset_path: str | Path | None = None,
) -> tuple[dict[str, float], list[Path], EvaluationResult]:
    """Оценивает best.ckpt после обучения и возвращает метрики и артефакты."""
    run_path = Path(run_dir)
    best_path = run_path / "best.ckpt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {best_path}")

    output_dir = run_path / "evaluation" / "best"
    result = evaluate_checkpoint(
        checkpoint_path=best_path,
        output_dir=output_dir,
        device=device,
        dataset_path=dataset_path,
    )

    mlflow_metrics = summary_to_mlflow_metrics(result.summary)
    artifact_paths = [
        output_dir / "metrics.csv",
        output_dir / "metrics_summary.csv",
    ]
    return mlflow_metrics, artifact_paths, result


def run_evaluation(cfg: DictConfig) -> tuple[dict[str, EvaluationResult], pd.DataFrame | None]:
    """Запускает оценку checkpoint по конфигурации Hydra."""
    inference_cfg = cfg.inference
    return evaluate_checkpoints(
        run_dir=inference_cfg.get("run_dir"),
        checkpoint=str(inference_cfg.get("checkpoint", "best")),
        checkpoint_path=inference_cfg.get("checkpoint_path"),
        output_dir=inference_cfg.get("output_dir"),
        device=str(inference_cfg.device),
        dataset_path=inference_cfg.get("dataset_path"),
    )


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="evaluate",
)
def main(cfg: DictConfig) -> None:
    """CLI-точка входа оценки качества."""
    results, comparison = run_evaluation(cfg)
    for name, result in results.items():
        print(f"{name}: {result.output_dir}")
    if comparison is not None:
        print("Checkpoint comparison saved")
    print(f"Evaluated checkpoints: {sorted(results)}")


if __name__ == "__main__":
    main()
