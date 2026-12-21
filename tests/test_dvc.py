"""Тесты автоматического восстановления датасета через DVC."""

import shutil
import stat
from pathlib import Path

import pandas as pd
import pytest
from dvc.repo import Repo
from omegaconf import DictConfig, OmegaConf

from round_jet_mlops import data as data_module
from round_jet_mlops.data import DatasetDownloadError, download_data, load_data


def _create_dvc_project(
    tmp_path: Path,
    sample_df: pd.DataFrame,
) -> tuple[Path, Path, Path]:
    """Создаёт изолированный DVC-репозиторий с локальным remote и данными."""
    project = tmp_path / "project"
    project.mkdir()
    remote = tmp_path / "remote"
    data_path = project / "data" / "processed" / "1jet" / "profile_statistics.csv"
    data_path.parent.mkdir(parents=True)
    sample_df.to_csv(data_path, index=False)

    repo = Repo.init(str(project), no_scm=True)
    try:
        with repo.config.edit() as config:
            config["core"]["remote"] = "local-storage"
            config["remote"]["local-storage"] = {"url": str(remote)}
        repo.add(str(data_path))
        repo.push()
    finally:
        repo.close()

    return project, data_path, remote


def _remove_tree(path: Path) -> None:
    """Удаляет каталог, снимая признак read-only с файлов DVC на Windows."""
    if not path.exists():
        return
    for item in path.rglob("*"):
        if item.is_file():
            item.chmod(stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(path, ignore_errors=True)


def _remove_local_data_and_cache(project: Path, data_path: Path) -> None:
    """Удаляет локальный CSV и локальный кеш DVC, имитируя чистое окружение."""
    data_path.unlink()
    _remove_tree(project / ".dvc" / "cache")


def test_download_data_restores_missing_dataset_from_dvc(
    tmp_path: Path,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет восстановление отсутствующего CSV из изолированного DVC remote."""
    project, data_path, _ = _create_dvc_project(tmp_path, sample_df)
    expected = data_path.read_bytes()
    _remove_local_data_and_cache(project, data_path)
    assert not data_path.exists()

    restored_path = download_data(data_path, project_root=project)

    assert restored_path == data_path.resolve()
    assert restored_path.is_file()
    assert restored_path.read_bytes() == expected


def test_download_data_does_not_redownload_existing_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет, что существующий файл возвращается без обращения к DVC."""
    project = tmp_path / "project"
    data_path = project / "data" / "profile_statistics.csv"
    data_path.parent.mkdir(parents=True)
    data_path.write_text("user,data\n1,2\n", encoding="utf-8")

    def _fail_pull(*args: object, **kwargs: object) -> None:
        raise AssertionError("DVC pull must not be called for an existing dataset")

    monkeypatch.setattr(Repo, "pull", _fail_pull)

    result = download_data(data_path, project_root=project)

    assert result == data_path.resolve()
    assert data_path.read_text(encoding="utf-8") == "user,data\n1,2\n"


def test_download_data_reports_unavailable_remote(
    tmp_path: Path,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет понятную ошибку при недоступном DVC-хранилище."""
    project, data_path, remote = _create_dvc_project(tmp_path, sample_df)
    _remove_local_data_and_cache(project, data_path)
    _remove_tree(remote)

    with pytest.raises(DatasetDownloadError, match="dvc pull|remote") as error:
        download_data(data_path, project_root=project)

    message = str(error.value)
    assert str(data_path) in message
    assert "dvc remote add" in message
    assert not data_path.exists()


def test_download_data_reports_missing_dvc_remote(
    tmp_path: Path,
    sample_df: pd.DataFrame,
) -> None:
    """Проверяет ошибку, когда DVC-метаданные есть, но remote не настроен."""
    project = tmp_path / "project"
    project.mkdir()
    data_path = project / "data" / "profile_statistics.csv"
    data_path.parent.mkdir(parents=True)
    sample_df.to_csv(data_path, index=False)

    repo = Repo.init(str(project), no_scm=True)
    try:
        repo.add(str(data_path))
    finally:
        repo.close()
    _remove_local_data_and_cache(project, data_path)

    with pytest.raises(DatasetDownloadError, match="remote") as error:
        download_data(data_path, project_root=project)

    assert "dvc remote add" in str(error.value)


def test_download_data_reports_missing_metadata(tmp_path: Path) -> None:
    """Проверяет ошибку при отсутствии и датасета, и DVC-метаданных."""
    project = tmp_path / "project"
    project.mkdir()
    data_path = project / "data" / "profile_statistics.csv"

    with pytest.raises(DatasetDownloadError, match="DVC-метаданные") as error:
        download_data(data_path, project_root=project)

    message = str(error.value)
    assert str(data_path) in message
    assert "dvc pull" in message


def test_load_data_restores_missing_dataset_via_dvc(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет, что load_data автоматически восстанавливает CSV через DVC."""
    project, data_path, _ = _create_dvc_project(tmp_path, sample_df)
    _remove_local_data_and_cache(project, data_path)
    relative_path = data_path.relative_to(project).as_posix()
    cfg: DictConfig = OmegaConf.create(
        {
            "dataset_path": relative_path,
            "reynolds": [5500, 11000],
        }
    )
    monkeypatch.setattr(data_module, "PROJECT_ROOT", project)

    loaded = load_data(cfg)

    assert data_path.is_file()
    assert len(loaded) == len(sample_df)
    assert set(loaded["Re"]) == {5500, 11000}
