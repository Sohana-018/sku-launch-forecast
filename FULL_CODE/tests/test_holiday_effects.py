"""Role A: holiday_effects.week_flags contract (CONTRACTS.md 9.2), with R4_DATA unset."""

from __future__ import annotations

import datetime as dt

import pytest

import holiday_effects


@pytest.fixture(autouse=True)
def _no_r4_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("R4_DATA", raising=False)


def test_diwali_week_has_festive_holiday() -> None:
    out = holiday_effects.week_flags("2025-10-20")
    assert set(out) == {"flags", "holidays"}
    assert set(out["flags"]) == set(holiday_effects.FLAG_COLUMNS)
    assert all(v in (0, 1) for v in out["flags"].values())
    assert "Diwali" in out["holidays"]
    assert out["flags"]["diwali_week_flag"] == 1
    assert out["flags"]["festive_sale_flag"] == 1


def test_week_outside_calendar_is_empty() -> None:
    out = holiday_effects.week_flags("2030-01-07")
    assert out["holidays"] == []
    assert out["flags"] == {col: 0 for col in holiday_effects.FLAG_COLUMNS}


def test_unparseable_week_is_empty() -> None:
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
    assert holiday_effects.week_flags(dt.date(2025, 10, 20)) == holiday_effects.week_flags("2025-10-20")
