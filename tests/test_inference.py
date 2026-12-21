"""Тесты инференса, checkpoint и метрик качества."""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from round_jet_mlops.data import DatasetDownloadError, normalize_inputs
from round_jet_mlops.evaluate import (
    compare_checkpoint_metrics,
    compute_detailed_metrics,
    compute_metrics_summary,
    evaluate_checkpoints,
)
from round_jet_mlops.model import MultiTaskLitModule
from round_jet_mlops.predict import (
    EXPERIMENTAL_COLUMNS,
    PREDICTION_COLUMNS,
    generate_grid,
    load_checkpoint_module,
    predict_csv_dataset,
    predict_experimental_dataset,
    predict_grid,
    resolve_checkpoint_path,
    run_inference,
    warn_out_of_training_range,
)
from round_jet_mlops.train import run_training

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _train_small_run(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    *,
    n_steps: int = 2,
) -> tuple[Path, MultiTaskLitModule]:
    """Обучает маленький checkpoint на синтетических данных без MLflow."""
    data_path = tmp_path / "profile_statistics.csv"
    sample_df.to_csv(data_path, index=False)

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg: DictConfig = compose(
            config_name="config",
            overrides=[
                "training.accelerator=cpu",
                "training.precision=64-true",
                "training.seed=42",
                f"training.n_steps={n_steps}",
                "training.log_every=100",
                "tracking.enabled=false",
                "evaluation.enabled=false",
                "visualization.enabled=false",
            ],
        )
    cfg.data.dataset_path = str(data_path)

    run_dir = tmp_path / "run"
    module, _ = run_training(cfg, run_dir)
    return run_dir, module


def test_checkpoint_loading_restores_model_and_normalization(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет загрузку checkpoint, dtype, eval и параметры нормализации."""
    run_dir, trained_module = _train_small_run(tmp_path, sample_df)

    best_checkpoint = resolve_checkpoint_path(run_dir=run_dir, checkpoint="best")
    last_checkpoint = resolve_checkpoint_path(run_dir=run_dir, checkpoint="last")
    explicit_checkpoint = resolve_checkpoint_path(checkpoint_path=last_checkpoint)
    assert best_checkpoint == (run_dir / "best.ckpt").resolve()
    assert last_checkpoint == (run_dir / "last.ckpt").resolve()
    assert explicit_checkpoint == last_checkpoint

    module, data_cfg, device = load_checkpoint_module(best_checkpoint, device="cpu")

    assert device == torch.device("cpu")
    assert module.training is False
    assert next(module.parameters()).dtype == torch.float64
    assert next(module.parameters()).device == torch.device("cpu")
    assert data_cfg.diameter_mm == 9.5
    assert data_cfg.velocity_scale == 10.0
    assert data_cfg.re_ref == 5500
    assert list(data_cfg.train_h_mm) == [2, 20, 50, 150, 200, 240]
    assert list(data_cfg.val_h_mm) == [10, 100]
    assert list(data_cfg.reynolds) == [5500, 11000]
    assert module.reynolds == [5500, 11000]

    raw_checkpoint = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    assert raw_checkpoint["config"]["data"]["diameter_mm"] == pytest.approx(9.5)
    assert raw_checkpoint["config"]["data"]["velocity_scale"] == pytest.approx(10.0)
    assert raw_checkpoint["config"]["data"]["re_ref"] == pytest.approx(5500.0)
    scales = raw_checkpoint["scales"]
    expected_scales = torch.tensor(
        [
            [scales[5500]["mean"], scales[5500]["rms"]],
            [scales[11000]["mean"], scales[11000]["rms"]],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(module.scale_values.cpu(), expected_scales, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        trained_module.scale_values.cpu(),
        module.scale_values.cpu(),
        rtol=0.0,
        atol=0.0,
    )


def test_csv_inference_physical_units_and_row_order(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет CSV без целевых колонок, порядок строк и перевод в м/с."""
    run_dir, _ = _train_small_run(tmp_path, sample_df)
    module, data_cfg, _ = load_checkpoint_module(run_dir / "best.ckpt", device="cpu")

    input_df = pd.DataFrame(
        {
            "Re": [11000, 5500, 11000, 5500],
            "h_mm": [100, 20, 2, 50],
            "x_D": [0.3, -0.2, 0.8, 0.0],
        }
    )
    csv_path = tmp_path / "custom.csv"
    input_df.to_csv(csv_path, index=False)

    predictions = predict_csv_dataset(module, data_cfg, csv_path)

    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert len(predictions) == len(input_df)
    assert predictions["Re"].tolist() == input_df["Re"].tolist()
    assert predictions["h_mm"].tolist() == input_df["h_mm"].tolist()
    np.testing.assert_allclose(predictions["x_D"], input_df["x_D"])

    normalized = normalize_inputs(input_df, data_cfg)
    features = torch.tensor(
        normalized[["X", "Z", "R"]].to_numpy(dtype=np.float64),
        dtype=torch.float64,
    )
    module.eval()
    with torch.inference_mode():
        outputs = module(features)

    velocity_scale = float(data_cfg.velocity_scale)
    np.testing.assert_allclose(
        predictions["U_pred"],
        outputs["mean"][:, 0].cpu().numpy() * velocity_scale,
    )
    np.testing.assert_allclose(
        predictions["V_pred"],
        outputs["mean"][:, 1].cpu().numpy() * velocity_scale,
    )
    np.testing.assert_allclose(
        predictions["RMSU_pred"],
        outputs["rms"][:, 0].cpu().numpy() * velocity_scale,
    )
    np.testing.assert_allclose(
        predictions["RMSV_pred"],
        outputs["rms"][:, 1].cpu().numpy() * velocity_scale,
    )


def test_experimental_dataset_predictions_and_split(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет инференс всего датасета, split и соответствие исходным строкам."""
    run_dir, _ = _train_small_run(tmp_path, sample_df)
    module, data_cfg, _ = load_checkpoint_module(run_dir / "best.ckpt", device="cpu")

    predictions = predict_experimental_dataset(module, data_cfg)

    assert list(predictions.columns) == EXPERIMENTAL_COLUMNS
    assert len(predictions) == len(sample_df)
    for column in ("Re", "h_mm", "x_D"):
        np.testing.assert_allclose(predictions[column], sample_df[column])
    for component in ("U", "V", "RMSU", "RMSV"):
        np.testing.assert_allclose(predictions[f"{component}_true"], sample_df[component])

    assert predictions["split"].value_counts().to_dict() == {
        "train": 60,
        "validation": 20,
    }
    train_predictions = predictions[predictions["split"] == "train"]
    val_predictions = predictions[predictions["split"] == "validation"]
    assert set(train_predictions["h_mm"]) == set(data_cfg.train_h_mm)
    assert set(val_predictions["h_mm"]) == set(data_cfg.val_h_mm)


def test_grid_generation_and_extrapolation_warnings(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет генерацию сетки и предупреждения о выходе за обучающий диапазон."""
    grid = generate_grid(5500, [75], -1.0, 1.0, 5)
    assert len(grid) == 5
    assert grid["Re"].tolist() == [5500] * 5
    assert grid["h_mm"].tolist() == [75] * 5
    np.testing.assert_allclose(grid["x_D"], [-1.0, -0.5, 0.0, 0.5, 1.0])

    grid_two_sections = generate_grid(11000, [75, 120], 0.0, 1.0, 3)
    assert len(grid_two_sections) == 6
    assert grid_two_sections["h_mm"].tolist() == [75, 75, 75, 120, 120, 120]

    with pytest.raises(ValueError, match="n_points"):
        generate_grid(5500, [75], -1.0, 1.0, 1)
    with pytest.raises(ValueError, match="x_D_min"):
        generate_grid(5500, [75], 1.0, 1.0, 3)
    with pytest.raises(ValueError, match="h_mm"):
        generate_grid(5500, [], -1.0, 1.0, 3)

    run_dir, _ = _train_small_run(tmp_path, sample_df)
    module, data_cfg, _ = load_checkpoint_module(run_dir / "best.ckpt", device="cpu")

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        predictions = predict_grid(
            module,
            data_cfg,
            {"re": 5500, "h_mm": [75], "x_D_min": -1.0, "x_D_max": 1.0, "n_points": 4},
        )
    assert len(recorded) == 0
    assert len(predictions) == 4

    extrapolation_df = pd.DataFrame({"Re": [9999, 5500], "h_mm": [999, 999], "x_D": [100.0, 100.0]})
    with pytest.warns(UserWarning) as warning_info:
        warn_out_of_training_range(extrapolation_df, data_cfg)
    messages = " ".join(str(item.message) for item in warning_info)
    assert "Re=9999" in messages
    assert "h_mm" in messages
    assert "x_D" in messages


def _make_known_predictions() -> pd.DataFrame:
    """Создаёт таблицу предсказаний с известными значениями ошибок."""
    rows = []
    train_values = {
        "U": ([1.0, 2.0, 3.0], [1.0, 3.0, 5.0]),
        "V": ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]),
        "RMSU": ([2.0, 4.0, 6.0], [2.0, 4.0, 6.0]),
        "RMSV": ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
    }
    validation_values = {
        "U": ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        "V": ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]),
        "RMSU": ([1.0, 2.0, 3.0], [1.5, 2.5, 3.5]),
        "RMSV": ([1.0, 3.0, 5.0], [2.0, 3.0, 4.0]),
    }
    for split, values in (("train", train_values), ("validation", validation_values)):
        for index in range(3):
            row: dict[str, object] = {
                "split": split,
                "Re": 5500,
                "h_mm": 10,
                "x_D": float(index),
            }
            for component, (true_values, pred_values) in values.items():
                row[component] = true_values[index]
                row[f"{component}_pred"] = pred_values[index]
            rows.append(row)
    return pd.DataFrame(rows)


def test_metrics_known_values_and_zero_variance() -> None:
    """Проверяет MAE, RMSE, R² и обработку нулевой дисперсии."""
    predictions = _make_known_predictions()
    detailed = compute_detailed_metrics(predictions)
    summary = compute_metrics_summary(predictions)

    assert set(detailed.columns) == {"split", "Re", "h_mm", "component", "n", "MAE", "RMSE", "R2"}
    assert len(detailed) == 8
    assert set(summary["split"]) == {"train", "validation"}
    assert len(summary) == 8
    assert set(summary["component"]) == {"U", "V", "RMSU", "RMSV"}

    train_u = detailed[(detailed["split"] == "train") & (detailed["component"] == "U")].iloc[0]
    assert train_u["n"] == 3
    assert train_u["MAE"] == pytest.approx(1.0)
    assert train_u["RMSE"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert train_u["R2"] == pytest.approx(-1.5)

    train_v = detailed[(detailed["split"] == "train") & (detailed["component"] == "V")].iloc[0]
    assert math.isnan(train_v["R2"])

    train_rmsu = detailed[(detailed["split"] == "train") & (detailed["component"] == "RMSU")].iloc[
        0
    ]
    assert train_rmsu["MAE"] == pytest.approx(0.0)
    assert train_rmsu["RMSE"] == pytest.approx(0.0)
    assert train_rmsu["R2"] == pytest.approx(1.0)

    train_rmsv = detailed[(detailed["split"] == "train") & (detailed["component"] == "RMSV")].iloc[
        0
    ]
    assert math.isnan(train_rmsv["R2"])

    val_u = summary[(summary["split"] == "validation") & (summary["component"] == "U")].iloc[0]
    assert val_u["n"] == 3
    assert val_u["MAE"] == pytest.approx(0.0)
    assert val_u["R2"] == pytest.approx(1.0)

    last_metrics = detailed.copy()
    last_metrics.loc[
        (last_metrics["split"] == "train") & (last_metrics["component"] == "U"),
        "MAE",
    ] = train_u["MAE"] + 0.25
    comparison = compare_checkpoint_metrics(detailed, last_metrics)
    assert "delta_MAE" in comparison.columns
    row = comparison[(comparison["split"] == "train") & (comparison["component"] == "U")].iloc[0]
    assert row["delta_MAE"] == pytest.approx(0.25)


def test_evaluate_best_and_last_checkpoints(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет оценку best/last, отдельные директории и comparison CSV."""
    run_dir, _ = _train_small_run(tmp_path, sample_df, n_steps=3)
    output_dir = tmp_path / "evaluation_results"

    results, comparison = evaluate_checkpoints(
        run_dir=run_dir,
        checkpoint="both",
        output_dir=output_dir,
        device="cpu",
    )

    assert set(results) == {"best", "last"}
    assert comparison is not None
    assert (output_dir / "checkpoint_comparison.csv").is_file()

    for name in ("best", "last"):
        checkpoint_dir = output_dir / name
        assert (checkpoint_dir / "predictions.csv").is_file()
        assert (checkpoint_dir / "metrics.csv").is_file()
        assert (checkpoint_dir / "metrics_summary.csv").is_file()
        assert list(pd.read_csv(checkpoint_dir / "predictions.csv").columns) == (
            EXPERIMENTAL_COLUMNS
        )

    comparison_df = pd.read_csv(output_dir / "checkpoint_comparison.csv")
    assert {"delta_MAE", "delta_RMSE", "delta_R2"}.issubset(comparison_df.columns)
    assert set(comparison_df["split"]) == {"train", "validation"}

    single_results, single_comparison = evaluate_checkpoints(
        run_dir=run_dir,
        checkpoint="last",
        output_dir=tmp_path / "single_eval",
        device="cpu",
    )
    assert set(single_results) == {"last"}
    assert single_comparison is None
    assert not (tmp_path / "single_eval" / "best").exists()
    assert (tmp_path / "single_eval" / "last" / "metrics.csv").is_file()


def test_grid_and_csv_inference_do_not_require_experimental_dataset(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет, что режимы grid/csv работают без исходного CSV и без DVC."""
    run_dir, _ = _train_small_run(tmp_path, sample_df)
    dataset_path = tmp_path / "profile_statistics.csv"
    dataset_path.unlink()
    assert not dataset_path.exists()

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        grid_cfg: DictConfig = compose(
            config_name="predict",
            overrides=[
                "inference.mode=grid",
                "inference.checkpoint=best",
                "inference.device=cpu",
                "inference.grid.re=5500",
                "inference.grid.h_mm=[75]",
                "inference.grid.x_D_min=-1.0",
                "inference.grid.x_D_max=1.0",
                "inference.grid.n_points=4",
            ],
        )
    grid_cfg.inference.run_dir = str(run_dir)
    grid_cfg.inference.output_dir = str(tmp_path / "grid_out")
    grid_predictions, grid_output = run_inference(grid_cfg)
    assert len(grid_predictions) == 4
    assert grid_output.is_file()

    csv_path = tmp_path / "points.csv"
    pd.DataFrame(
        {
            "Re": [5500, 11000],
            "h_mm": [75, 75],
            "x_D": [0.0, 0.0],
        }
    ).to_csv(csv_path, index=False)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        csv_cfg: DictConfig = compose(
            config_name="predict",
            overrides=[
                "inference.mode=csv",
                "inference.checkpoint=best",
                "inference.device=cpu",
            ],
        )
    csv_cfg.inference.run_dir = str(run_dir)
    csv_cfg.inference.csv_path = str(csv_path)
    csv_cfg.inference.output_dir = str(tmp_path / "csv_out")
    csv_predictions, csv_output = run_inference(csv_cfg)
    assert len(csv_predictions) == 2
    assert csv_output.is_file()
    assert not dataset_path.exists()


def test_dataset_inference_requires_or_restores_experimental_dataset(
    sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет, что режим dataset обращается к восстановлению датасета."""
    run_dir, _ = _train_small_run(tmp_path, sample_df)
    dataset_path = tmp_path / "profile_statistics.csv"
    dataset_path.unlink()

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg: DictConfig = compose(
            config_name="predict",
            overrides=[
                "inference.mode=dataset",
                "inference.checkpoint=best",
                "inference.device=cpu",
            ],
        )
    cfg.inference.run_dir = str(run_dir)
    cfg.inference.output_dir = str(tmp_path / "dataset_out")

    with pytest.raises(DatasetDownloadError):
        run_inference(cfg)
