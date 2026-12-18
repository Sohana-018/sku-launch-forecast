"""Role A: holiday_effects.week_flags contract (CONTRACTS.md 9.2), with R4_DATA unset."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

import data as data_mod
import holiday_effects


def _resolve_pack_dir() -> Path:
    try:
        return data_mod.resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("Competition pack CSVs not found by data.resolve_data_dir().")


@pytest.fixture(autouse=True)
def _no_r4_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("R4_DATA", raising=False)


def test_diwali_week_has_festive_holiday() -> None:
    _resolve_pack_dir()
    out = holiday_effects.week_flags("2025-10-20")
    assert set(out) == {"flags", "holidays"}
    assert set(out["flags"]) == set(holiday_effects.FLAG_COLUMNS)
    assert all(v in (0, 1) for v in out["flags"].values())
    assert "Diwali" in out["holidays"]
    assert out["flags"]["diwali_week_flag"] == 1
    assert out["flags"]["festive_sale_flag"] == 1


def test_week_outside_calendar_is_empty() -> None:
    _resolve_pack_dir()
    out = holiday_effects.week_flags("2030-01-07")
    assert out["holidays"] == []
    assert out["flags"] == {col: 0 for col in holiday_effects.FLAG_COLUMNS}


def test_unparseable_week_is_empty() -> None:
    _resolve_pack_dir()
    out = holiday_effects.week_flags("not a date")
    assert out["holidays"] == []
    assert not any(out["flags"].values())


@pytest.mark.parametrize(
    "call",
    [
        lambda: holiday_effects.week_flags("2025-10-20"),
        lambda: holiday_effects.week_flags("not a date"),
        holiday_effects.lift_table,
        lambda: holiday_effects.lift_by_subcategory("festive_sale_flag"),
    ],
    ids=["week_flags", "week_flags_bad_date", "lift_table", "lift_by_subcategory"],
)
def test_missing_data_folder_raises(tmp_path, monkeypatch, call) -> None:
    import data as data_mod

    monkeypatch.setattr(data_mod, "ROOT", tmp_path / "empty_repo")
    with pytest.raises(FileNotFoundError, match="Searched"):
        call()


def test_accepts_date_object() -> None:
    _resolve_pack_dir()
    assert holiday_effects.week_flags(dt.date(2025, 10, 20)) == holiday_effects.week_flags("2025-10-20")


def test_week_flags_no_holiday_week_is_empty() -> None:
    _resolve_pack_dir()
    out = holiday_effects.week_flags("2023-07-31")
    assert out["holidays"] == []
    assert out["flags"] == {col: 0 for col in holiday_effects.FLAG_COLUMNS}


def test_lift_table_diwali_and_festive_lifts() -> None:
    _resolve_pack_dir()
    df = holiday_effects.lift_table().set_index("flag")
    diwali_lift = float(df.loc["diwali_week_flag", "lift"])
    festive_lift = float(df.loc["festive_sale_flag", "lift"])
    # 1.28 / 1.18 in the plan were examples, not measurements: check the shape instead
    assert 1.0 < diwali_lift < 2.0
    assert 1.0 < festive_lift < 2.0
    assert diwali_lift >= festive_lift


def test_lift_by_subcategory_one_row_per_subcategory() -> None:
    pack_dir = _resolve_pack_dir()
    attrs = pd.read_csv(pack_dir / "sku_attributes_history.csv")
    expected_subcats = set(attrs["sub_category"].astype(str).str.strip().str.lower().unique())
    df = holiday_effects.lift_by_subcategory("festive_sale_flag")
    assert len(df) == len(expected_subcats)
    assert set(df["sub_category"]) == expected_subcats
