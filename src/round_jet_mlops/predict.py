"""Инференс обученной MultiTaskJetMLP по Lightning checkpoint."""

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops.data import PROJECT_ROOT, load_data, normalize_inputs
from round_jet_mlops.model import MultiTaskLitModule

PREDICTION_COLUMNS = [
    "Re",
    "h_mm",
    "x_D",
    "U_pred",
    "V_pred",
    "RMSU_pred",
    "RMSV_pred",
]

EXPERIMENTAL_COLUMNS = [
    *PREDICTION_COLUMNS,
    "U_true",
    "V_true",
    "RMSU_true",
    "RMSV_true",
    "split",
]

COMPONENTS = ("U", "V", "RMSU", "RMSV")


def resolve_project_path(
    path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Разрешает относительный путь относительно корня проекта."""
    resolved = Path(path).expanduser()

    if not resolved.is_absolute():
        resolved = project_root / resolved

    return resolved.resolve()


def resolve_device(device: str | torch.device) -> torch.device:
    """Преобразует строку/устройство в torch.device с поддержкой auto и gpu."""
    if isinstance(device, torch.device):
        return device

    name = str(device).strip().lower()

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if name == "gpu":
        return torch.device("cuda")

    return torch.device(device)


def resolve_checkpoint_path(
    run_dir: str | Path | None = None,
    checkpoint: str | Path = "best",
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Определяет путь к checkpoint по явному пути или имени best/last."""
    if checkpoint_path is not None:
        path = resolve_project_path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    checkpoint_name = str(checkpoint)
    if checkpoint_name in ("best", "last"):
        filename = f"{checkpoint_name}.ckpt"
        if run_dir is not None:
            path = resolve_project_path(run_dir) / filename
        else:
            direct_path = PROJECT_ROOT / filename
            if direct_path.is_file():
                path = direct_path
            else:
                outputs_dir = PROJECT_ROOT / "outputs"
                candidates = (
                    sorted(
                        outputs_dir.glob(f"*/{filename}"),
                        key=lambda item: item.stat().st_mtime,
                        reverse=True,
                    )
                    if outputs_dir.exists()
                    else []
                )
                if not candidates:
                    raise FileNotFoundError(
                        f"Checkpoint {filename} not found in outputs; "
                        "specify run_dir or checkpoint_path"
                    )
                path = candidates[0]
    else:
        path = resolve_project_path(checkpoint)
        if not path.is_file() and run_dir is not None:
            candidate = resolve_project_path(run_dir) / checkpoint_name
            if candidate.is_file():
                path = candidate

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return path.resolve()


def get_checkpoint_data_cfg(module: MultiTaskLitModule) -> DictConfig:
    """Извлекает параметры нормализации и данных из конфигурации checkpoint."""
    experiment_cfg = module.experiment_cfg
    if not isinstance(experiment_cfg, dict) or "data" not in experiment_cfg:
        raise ValueError("Checkpoint does not contain data configuration")

    data_cfg = OmegaConf.create(experiment_cfg["data"])
    required_fields = (
        "diameter_mm",
        "velocity_scale",
        "re_ref",
        "reynolds",
        "train_h_mm",
        "val_h_mm",
    )
    missing = [field for field in required_fields if field not in data_cfg]
    if missing:
        raise ValueError(f"Checkpoint data configuration lacks fields: {missing}")

    return data_cfg


def load_checkpoint_module(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
    dataset_path: str | Path | None = None,
) -> tuple[MultiTaskLitModule, DictConfig, torch.device]:
    """Загружает MultiTaskLitModule из Lightning checkpoint в режиме инференса."""
    path = resolve_project_path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    resolved_device = resolve_device(device)
    module = MultiTaskLitModule.load_from_checkpoint(
        str(path),
        map_location=resolved_device,
        weights_only=False,
    )
    module = module.to(device=resolved_device, dtype=torch.float64)
    module.eval()

    data_cfg = get_checkpoint_data_cfg(module)
    if dataset_path is not None:
        data_cfg.dataset_path = str(dataset_path)

    return module, data_cfg, resolved_device


def _predict_features(
    module: MultiTaskLitModule,
    df: pd.DataFrame,
    data_cfg: DictConfig,
) -> pd.DataFrame:
    """Выполняет инференс на координатах DataFrame в исходном порядке строк."""
    if df.empty:
        raise ValueError("Input data is empty")

    normalized = normalize_inputs(df, data_cfg)
    features_np = normalized[["X", "Z", "R"]].to_numpy(dtype=np.float64)
    device = next(module.parameters()).device
    features = torch.as_tensor(features_np, dtype=torch.float64, device=device)

    module.eval()
    with torch.inference_mode():
        outputs = module(features)

    if "mean" not in outputs or "rms" not in outputs:
        raise ValueError("Model must predict both mean and rms components")

    mean = outputs["mean"].detach().cpu().numpy()
    rms = outputs["rms"].detach().cpu().numpy()

    if mean.shape != (len(df), 2) or rms.shape != (len(df), 2):
        raise ValueError("Prediction shape does not match input rows")

    velocity_scale = float(data_cfg.velocity_scale)

    return pd.DataFrame(
        {
            "Re": df["Re"].to_numpy(),
            "h_mm": df["h_mm"].to_numpy(),
            "x_D": df["x_D"].to_numpy(),
            "U_pred": mean[:, 0] * velocity_scale,
            "V_pred": mean[:, 1] * velocity_scale,
            "RMSU_pred": rms[:, 0] * velocity_scale,
            "RMSV_pred": rms[:, 1] * velocity_scale,
        },
        columns=PREDICTION_COLUMNS,
    )


def _get_training_bounds(
    data_cfg: DictConfig,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any] | None:
    """Вычисляет диапазоны обучающих координат из экспериментального датасета."""
    dataset_path_raw = data_cfg.get("dataset_path")
    if not dataset_path_raw:
        return None

    dataset_path = resolve_project_path(str(dataset_path_raw), project_root)
    if not dataset_path.is_file():
        return None

    df = load_data(data_cfg)
    train_h = set(data_cfg.train_h_mm)
    train_df = df[df["h_mm"].isin(train_h)]

    if train_df.empty:
        return None

    return {
        "x_D_global": (
            float(train_df["x_D"].min()),
            float(train_df["x_D"].max()),
        ),
        "h_mm_global": (
            float(train_df["h_mm"].min()),
            float(train_df["h_mm"].max()),
        ),
        "x_D_by_re": {
            int(re): (
                float(group["x_D"].min()),
                float(group["x_D"].max()),
            )
            for re, group in train_df.groupby("Re")
        },
    }


def warn_out_of_training_range(
    df: pd.DataFrame,
    data_cfg: DictConfig,
    project_root: Path = PROJECT_ROOT,
) -> None:
    """Предупреждает о неизвестных Re и выходе координат за обучающий диапазон."""
    if df.empty:
        return

    known_re = {int(re) for re in data_cfg.reynolds}
    used_re = {int(re) for re in df["Re"].unique()}

    for re in sorted(used_re - known_re):
        warnings.warn(
            f"Re={re} отсутствует в обучающих данных (известные Re: {sorted(known_re)})",
            UserWarning,
            stacklevel=2,
        )

    bounds = _get_training_bounds(data_cfg, project_root)
    if bounds is not None:
        h_min, h_max = bounds["h_mm_global"]
    else:
        h_min, h_max = float(min(data_cfg.train_h_mm)), float(max(data_cfg.train_h_mm))

    h_values = df["h_mm"].to_numpy(dtype=float)
    if h_values.min() < h_min or h_values.max() > h_max:
        warnings.warn(
            f"h_mm вне диапазона обучающих координат [{h_min:g}, {h_max:g}]",
            UserWarning,
            stacklevel=2,
        )

    if bounds is None:
        return

    for re in sorted(used_re):
        subset = df[df["Re"].astype(int) == re]
        x_min, x_max = bounds["x_D_by_re"].get(re, bounds["x_D_global"])
        x_values = subset["x_D"].to_numpy(dtype=float)
        if x_values.min() < x_min or x_values.max() > x_max:
            warnings.warn(
                f"Re={re}: x_D вне диапазона обучающих координат [{x_min:g}, {x_max:g}]",
                UserWarning,
                stacklevel=2,
            )


def generate_grid(
    re: int,
    h_mm_values: Sequence[float],
    x_D_min: float,
    x_D_max: float,
    n_points: int,
) -> pd.DataFrame:
    """Генерирует координатную сетку профилей для заданных Re и h_mm."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2")

    if float(x_D_min) >= float(x_D_max):
        raise ValueError("x_D_min must be less than x_D_max")

    if not h_mm_values:
        raise ValueError("h_mm must contain at least one section")

    x_values = np.linspace(float(x_D_min), float(x_D_max), int(n_points))
    frames = [
        pd.DataFrame(
            {
                "Re": int(re),
                "h_mm": h,
                "x_D": x_values,
            }
        )
        for h in h_mm_values
    ]

    return pd.concat(frames, ignore_index=True)


def predict_dataframe(
    module: MultiTaskLitModule,
    df: pd.DataFrame,
    data_cfg: DictConfig,
) -> pd.DataFrame:
    """Возвращает предсказания модели в физических единицах (м/с)."""
    return _predict_features(module, df, data_cfg)


def predict_experimental_dataset(
    module: MultiTaskLitModule,
    data_cfg: DictConfig,
    dataset_path: str | Path | None = None,
) -> pd.DataFrame:
    """Выполняет инференс по всему экспериментальному датасету из checkpoint."""
    inference_cfg = OmegaConf.create(OmegaConf.to_container(data_cfg, resolve=True))
    if dataset_path is not None:
        inference_cfg.dataset_path = str(dataset_path)

    df = load_data(inference_cfg)
    predictions = predict_dataframe(module, df, inference_cfg)

    result = predictions.copy()
    for component in COMPONENTS:
        result[f"{component}_true"] = df[component].to_numpy()

    train_h = set(inference_cfg.train_h_mm)
    val_h = set(inference_cfg.val_h_mm)
    split = np.where(
        df["h_mm"].isin(train_h),
        "train",
        np.where(df["h_mm"].isin(val_h), "validation", "other"),
    )
    result["split"] = split

    return result[EXPERIMENTAL_COLUMNS]


def predict_csv_dataset(
    module: MultiTaskLitModule,
    data_cfg: DictConfig,
    csv_path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Выполняет инференс по пользовательскому CSV с колонками Re, h_mm, x_D."""
    path = resolve_project_path(csv_path, project_root)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Input CSV is empty")

    required_columns = ["Re", "h_mm", "x_D"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"CSV lacks required columns: {missing}")

    try:
        coordinate_values = df[required_columns].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("CSV coordinates must be numeric") from exc
    if not np.isfinite(coordinate_values).all():
        raise ValueError("CSV coordinates contain NaN or Inf")

    warnings_out = df[required_columns].copy()
    warn_out_of_training_range(warnings_out, data_cfg, project_root)
    return predict_dataframe(module, df, data_cfg)


def predict_grid(
    module: MultiTaskLitModule,
    data_cfg: DictConfig,
    grid_cfg: Mapping[str, Any],
    project_root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Выполняет инференс на сгенерированной пользователем координатной сетке."""
    df = generate_grid(
        re=int(grid_cfg["re"]),
        h_mm_values=list(grid_cfg["h_mm"]),
        x_D_min=float(grid_cfg["x_D_min"]),
        x_D_max=float(grid_cfg["x_D_max"]),
        n_points=int(grid_cfg["n_points"]),
    )
    warn_out_of_training_range(df, data_cfg, project_root)
    return predict_dataframe(module, df, data_cfg)


def save_predictions(
    predictions: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Сохраняет predictions.csv, создавая родительский каталог."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    return path


def run_inference(cfg: DictConfig) -> tuple[pd.DataFrame, Path]:
    """Запускает выбранный режим инференса по конфигурации Hydra."""
    inference_cfg = cfg.inference
    mode = str(inference_cfg.mode)

    checkpoint_path = resolve_checkpoint_path(
        run_dir=inference_cfg.get("run_dir"),
        checkpoint=str(inference_cfg.get("checkpoint", "best")),
        checkpoint_path=inference_cfg.get("checkpoint_path"),
    )
    module, data_cfg, _ = load_checkpoint_module(
        checkpoint_path,
        device=str(inference_cfg.device),
        dataset_path=inference_cfg.get("dataset_path"),
    )

    if mode == "dataset":
        predictions = predict_experimental_dataset(module, data_cfg)
    elif mode == "csv":
        csv_path = inference_cfg.get("csv_path")
        if csv_path is None:
            raise ValueError("csv_path must be specified for mode=csv")
        predictions = predict_csv_dataset(module, data_cfg, csv_path)
    elif mode == "grid":
        predictions = predict_grid(module, data_cfg, inference_cfg.grid)
    else:
        raise ValueError(f"Unknown inference mode: {mode}")

    output_dir_raw = inference_cfg.get("output_dir")
    output_dir = (
        resolve_project_path(output_dir_raw)
        if output_dir_raw is not None
        else checkpoint_path.parent / "inference" / mode
    )
    output_path = save_predictions(predictions, output_dir / "predictions.csv")
    return predictions, output_path


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="predict",
)
def main(cfg: DictConfig) -> None:
    """CLI-точка входа инференса."""
    predictions, output_path = run_inference(cfg)
    print(f"Predictions saved: {output_path}")
    print(f"Rows: {len(predictions)}")


if __name__ == "__main__":
    main()
