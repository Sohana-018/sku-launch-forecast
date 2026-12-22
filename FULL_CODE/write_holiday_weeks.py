"""Write FULL_CODE/artifacts/holiday_weeks.csv from holiday_effects.week_flags().

Usage (from FULL_CODE/):
  python write_holiday_weeks.py
  python write_holiday_weeks.py --data-dir ../pack/data
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import pandas as pd

import data as data_mod
import holiday_effects

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = ROOT / "artifacts" / "holiday_weeks.csv"

OUTPUT_COLUMNS = [
    "week_start",
    "diwali_week_flag",
    "festive_sale_flag",
    "eoss_sale_flag",
    "has_national_holiday",
    "wedding_season_flag",
    "holidays_in_week",
]


@contextmanager
def _with_data_dir(data_dir: str | None):
    if data_dir is None:
        yield
        return
    prev = os.environ.get("R4_DATA")
    os.environ["R4_DATA"] = str(Path(data_dir).resolve())
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("R4_DATA", None)
        else:
            os.environ["R4_DATA"] = prev


def build_holiday_weeks(data_dir: str | None = None) -> pd.DataFrame:
    """Build one row per week_start in holiday_calendar.csv using holiday_effects.week_flags()."""
    with _with_data_dir(data_dir):
        ddir = data_mod.resolve_data_dir()
        cal_path = ddir / "holiday_calendar.csv"
        cal = pd.read_csv(cal_path)
        cal["week_start_ts"] = pd.to_datetime(cal["week_start"], errors="coerce")
        cal = cal.dropna(subset=["week_start_ts"]).drop_duplicates(subset=["week_start_ts"])
        cal = cal.sort_values("week_start_ts")

        rows: list[dict[str, object]] = []
        for ts in cal["week_start_ts"]:
            week_str = ts.strftime("%Y-%m-%d")
            res = holiday_effects.week_flags(week_str)
            flags: dict[str, int] = res["flags"]  # type: ignore[assignment]
            holidays: list[str] = res["holidays"]  # type: ignore[assignment]
            rows.append({
                "week_start": week_str,
                "diwali_week_flag": int(flags.get("diwali_week_flag", 0)),
                "festive_sale_flag": int(flags.get("festive_sale_flag", 0)),
                "eoss_sale_flag": int(flags.get("eoss_sale_flag", 0)),
                "has_national_holiday": int(flags.get("has_national_holiday", 0)),
                "wedding_season_flag": int(flags.get("wedding_season_flag", 0)),
                "holidays_in_week": "; ".join(holidays),
            })

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write artifacts/holiday_weeks.csv from holiday_effects.week_flags().")
    parser.add_argument("--data-dir", default=None, help="Optional pack data dir (default: data.resolve_data_dir()).")
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_PATH), help="Output CSV path.")
    args = parser.parse_args(argv)

    try:
        df = build_holiday_weeks(args.data_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, lineterminator="\n")
    print(f"Wrote {out_path} ({len(df)} weeks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
