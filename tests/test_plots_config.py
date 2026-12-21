"""Тесты конфигурации каталога plots и уникальных директорий запусков."""

from pathlib import Path

from omegaconf import OmegaConf

from round_jet_mlops.train import _resolve_run_dir

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_all_entrypoints_store_run_directories_under_plots() -> None:
    """Проверяет, что новые запуски пишут логи и графики в plots/."""
    for filename in ("config.yaml", "predict.yaml", "evaluate.yaml", "visualize.yaml"):
        raw = OmegaConf.to_container(
            OmegaConf.load(CONFIG_DIR / filename),
            resolve=False,
        )
        assert isinstance(raw, dict)
        hydra_cfg = raw["hydra"]
        assert isinstance(hydra_cfg, dict)
        run_cfg = hydra_cfg["run"]
        assert isinstance(run_cfg, dict)
        run_dir = str(run_cfg["dir"])
        assert run_dir.startswith("plots/"), filename
        assert "${now:" in run_dir, filename

    train_raw = OmegaConf.to_container(
        OmegaConf.load(CONFIG_DIR / "config.yaml"),
        resolve=False,
    )
    assert isinstance(train_raw, dict)
    sweep_cfg = train_raw["hydra"]["sweep"]
    assert isinstance(sweep_cfg, dict)
    assert str(sweep_cfg["dir"]).startswith("plots/")


def test_resolve_run_dir_creates_unique_directories_under_plots(tmp_path: Path) -> None:
    """Проверяет отсутствие перезаписи запусков внутри plots/."""
    base_dir = tmp_path / "plots" / "run"
    first = _resolve_run_dir(base_dir)
    (first / "best.ckpt").write_text("checkpoint", encoding="utf-8")

    second = _resolve_run_dir(base_dir)

    assert first == base_dir
    assert second == tmp_path / "plots" / "run_1"
    assert second.is_dir()
    assert (first / "best.ckpt").read_text(encoding="utf-8") == "checkpoint"
