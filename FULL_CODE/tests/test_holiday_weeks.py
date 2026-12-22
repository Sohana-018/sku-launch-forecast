"""Tests for FULL_CODE/write_holiday_weeks.py and artifacts/holiday_weeks.csv."""

from __future__ import annotations

import pandas as pd

import holiday_effects
from tests.pack_guard import resolve_pack_or_skip
import write_holiday_weeks as whw


def test_build_holiday_weeks_matches_calendar_and_week_flags():
    ddir = resolve_pack_or_skip()
    cal = pd.read_csv(ddir / "holiday_calendar.csv")
    cal["week_start"] = pd.to_datetime(cal["week_start"], errors="coerce")
    expected_weeks = sorted(cal["week_start"].dropna().dt.strftime("%Y-%m-%d").unique())

    out_df = whw.build_holiday_weeks()

    assert list(out_df.columns) == whw.OUTPUT_COLUMNS
    assert len(out_df) == len(expected_weeks)
    assert out_df["week_start"].tolist() == expected_weeks

    # Empty holiday week (no holiday names) vs Diwali week (non-empty holiday names).
    empty_week = out_df[out_df["week_start"] == "2026-08-03"].iloc[0]
    assert str(empty_week["holidays_in_week"] or "") == ""

    diwali_rows = out_df[out_df["diwali_week_flag"] == 1]
    assert not diwali_rows.empty
    for _, row in diwali_rows.iterrows():
        assert str(row["holidays_in_week"]).strip() != ""
        wf = holiday_effects.week_flags(str(row["week_start"]))
        assert row["holidays_in_week"] == "; ".join(wf["holidays"])
        for col in (
            "diwali_week_flag",
            "festive_sale_flag",
            "eoss_sale_flag",
            "has_national_holiday",
            "wedding_season_flag",
        ):
            assert int(row[col]) == int(wf["flags"][col])

    # Verify the committed artifact CSV has the exact expected header and row count.
    header = whw.DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == whw.OUTPUT_COLUMNS
    committed_df = pd.read_csv(whw.DEFAULT_OUTPUT_PATH, keep_default_na=False)
    assert len(committed_df) == len(expected_weeks)
