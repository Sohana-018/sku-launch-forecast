"""R4_DATA lookup in the stand-alone scripts follows run.py: R4_DATA first, then data/, then pack/data/."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import check_neighbours
import uncertainty
import validate_uncertainty

CODE_ROOT = Path(__file__).resolve().parents[1]

FILES = ("sku_attributes_history.csv", "weekly_sales_history.csv", "new_skus.csv", "dev_truth.csv")


def _load_scripts_check_neighbours():
    spec = importlib.util.spec_from_file_location("scripts_check_neighbours", CODE_ROOT / "scripts" / "check_neighbours.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make(folder: Path, names=FILES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("x\n", encoding="utf-8")
    return folder


@pytest.mark.parametrize(
    "module",
    [uncertainty, validate_uncertainty, check_neighbours, "scripts"],
    ids=["uncertainty", "validate_uncertainty", "check_neighbours", "scripts/check_neighbours"],
)
def test_r4_data_comes_first_and_incomplete_r4_data_falls_through(tmp_path, monkeypatch, module):
    mod = _load_scripts_check_neighbours() if module == "scripts" else module
    fake_root = tmp_path / "repo"
    monkeypatch.setattr(mod, "ROOT", fake_root)
    if hasattr(mod, "CODE_ROOT"):
        monkeypatch.setattr(mod, "CODE_ROOT", fake_root / "FULL_CODE")
    pack_data = _make(fake_root / "pack" / "data")

    monkeypatch.delenv("R4_DATA", raising=False)
    assert mod._resolve_data_dir() == pack_data

    env_dir = _make(tmp_path / "elsewhere")
    monkeypatch.setenv("R4_DATA", str(env_dir))
    assert mod._resolve_data_dir() == env_dir

    incomplete = _make(tmp_path / "incomplete", names=("new_skus.csv",))
    monkeypatch.setenv("R4_DATA", str(incomplete))
    assert mod._resolve_data_dir() == pack_data
