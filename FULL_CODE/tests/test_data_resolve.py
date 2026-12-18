"""Role A: data.resolve_data_dir() follows run.resolve_data_dir(): explicit dir, R4_DATA, data/, pack/data/."""

from __future__ import annotations

from pathlib import Path

import pytest

import data as data_mod
import run as run_mod


def _make(folder: Path, names=data_mod.REQUIRED_DATA_FILES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("x\n", encoding="utf-8")
    return folder


def test_same_required_files_as_run() -> None:
    assert data_mod.REQUIRED_DATA_FILES == run_mod.REQUIRED_DATA_FILES


def test_order_and_errors(tmp_path, monkeypatch) -> None:
    fake_root = tmp_path / "repo"
    monkeypatch.setattr(data_mod, "ROOT", fake_root)
    monkeypatch.delenv("R4_DATA", raising=False)

    # Partial data/ does not shadow a complete pack/data/
    _make(fake_root / "data", names=("new_skus.csv",))
    pack_data = _make(fake_root / "pack" / "data")
    assert data_mod.resolve_data_dir() == pack_data

    # A complete data/ comes before pack/data/
    repo_data = _make(fake_root / "data")
    assert data_mod.resolve_data_dir() == repo_data

    # R4_DATA comes first; an incomplete R4_DATA falls through
    env_dir = _make(tmp_path / "env")
    monkeypatch.setenv("R4_DATA", str(env_dir))
    assert data_mod.resolve_data_dir() == env_dir
    monkeypatch.setenv("R4_DATA", str(_make(tmp_path / "partial", names=("new_skus.csv",))))
    assert data_mod.resolve_data_dir() == repo_data

    # An explicit folder overrides everything and is checked strictly
    explicit = _make(tmp_path / "explicit")
    assert data_mod.resolve_data_dir(explicit) == explicit
    (explicit / "new_skus.csv").unlink()
    with pytest.raises(FileNotFoundError, match="new_skus.csv"):
        data_mod.resolve_data_dir(explicit)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        data_mod.resolve_data_dir(tmp_path / "nonexistent_dir")

    # Nothing complete: the error lists every folder searched and what it lacked
    monkeypatch.delenv("R4_DATA", raising=False)
    for folder in (repo_data, pack_data):
        for name in data_mod.REQUIRED_DATA_FILES:
            (folder / name).unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError, match="Searched") as info:
        data_mod.resolve_data_dir()
    assert str(fake_root / "pack" / "data") in str(info.value)
    assert "holiday_calendar.csv" in str(info.value)


def test_same_answer_as_run(tmp_path, monkeypatch) -> None:
    fake_root = tmp_path / "repo"
    pack_data = _make(fake_root / "pack" / "data")
    monkeypatch.setattr(data_mod, "ROOT", fake_root)
    monkeypatch.setattr(run_mod, "ROOT", fake_root)
    monkeypatch.delenv("R4_DATA", raising=False)
    assert data_mod.resolve_data_dir() == run_mod.resolve_data_dir() == pack_data


def test_data_dir_default_keeps_old_fallback(tmp_path, monkeypatch) -> None:
    """With no complete folder, DATA_DIR is still R4_DATA if set, else repo data/ (import never fails)."""
    monkeypatch.setattr(data_mod, "ROOT", tmp_path / "empty_repo")
    monkeypatch.delenv("R4_DATA", raising=False)
    assert data_mod._default_data_dir() == data_mod.REPO_DATA_DIR
    monkeypatch.setenv("R4_DATA", str(tmp_path / "nowhere"))
    assert data_mod._default_data_dir() == tmp_path / "nowhere"

    pack_data = _make(tmp_path / "empty_repo" / "pack" / "data")
    monkeypatch.delenv("R4_DATA", raising=False)
    assert data_mod._default_data_dir() == pack_data
