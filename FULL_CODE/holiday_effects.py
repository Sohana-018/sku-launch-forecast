"""Holiday calendar lookup and historical flag-lift analytics."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

FLAG_LABELS = {
    "diwali_week_flag": "Diwali",
    "festive_sale_flag": "Festive sale",
    "eoss_sale_flag": "End-of-season sale",
    "has_national_holiday": "National holiday",
    "wedding_season_flag": "Wedding season",
}
LABEL_TO_FLAG = {label.lower(): col for col, label in FLAG_LABELS.items()}
FLAG_COLUMNS = tuple(FLAG_LABELS.keys())

LIFT_BY_SUBCAT_COLUMNS = [
    "sub_category",
    "flag",
    "label",
    "n_flagged",
    "n_unflagged",
    "mean_flagged",
    "mean_unflagged",
    "lift",
]
LIFT_TABLE_COLUMNS = [
    "flag",
    "label",
    "lift",
    "min_lift",
    "max_lift",
    "n_subcategories",
    "n_flagged_weeks",
]


def _data_dir() -> Path | None:
    """The pack data folder from run.resolve_data_dir(): R4_DATA, then data/, then pack/data/,
    resolved from the repo root. None if no complete folder exists."""
    import run as run_mod  # lazy: run.py imports the whole pipeline
    try:
        return run_mod.resolve_data_dir()
    except FileNotFoundError:
        return None


def _normalise_flag_name(flag: str) -> str | None:
    """Resolve a column key or readable holiday flag label to its calendar column name."""
    if flag is None:
        return None
    key = str(flag).strip()
    if key in FLAG_LABELS:
        return key
    return LABEL_TO_FLAG.get(key.lower())


def _load_calendar_df() -> pd.DataFrame:
    """Load holiday_calendar.csv from the data folder, returning empty DataFrame if missing."""
    ddir = _data_dir()
    if ddir is None:
        return pd.DataFrame()
    path = ddir / "holiday_calendar.csv"
    if not path.is_file():
        return pd.DataFrame()
    try:
        cal = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if cal.empty or "week_start" not in cal.columns:
        return pd.DataFrame()
    cal["week_start"] = pd.to_datetime(cal["week_start"], errors="coerce")
    return cal.dropna(subset=["week_start"]).drop_duplicates(subset=["week_start"])


def _load_national_history_with_calendar() -> pd.DataFrame:
    """Load national weekly sales joined with sub_category and holiday_calendar flags."""
    ddir = _data_dir()
    if ddir is None:
        return pd.DataFrame()
    attrs_path = ddir / "sku_attributes_history.csv"
    sales_path = ddir / "weekly_sales_history.csv"
    cal_df = _load_calendar_df()
    if not attrs_path.is_file() or not sales_path.is_file() or cal_df.empty:
        return pd.DataFrame()

    try:
        attrs = pd.read_csv(attrs_path, usecols=["sku_id", "sub_category"])
        sales = pd.read_csv(sales_path, usecols=["sku_id", "week_start", "units_sold"])
    except Exception:
        return pd.DataFrame()

    if attrs.empty or sales.empty:
        return pd.DataFrame()

    attrs["sku_id"] = attrs["sku_id"].astype(str).str.strip()
    attrs["sub_category"] = attrs["sub_category"].astype(str).str.strip().str.lower()
    sales["sku_id"] = sales["sku_id"].astype(str).str.strip()
    sales["week_start"] = pd.to_datetime(sales["week_start"], errors="coerce")
    sales["units_sold"] = pd.to_numeric(sales["units_sold"], errors="coerce")
    sales = sales.dropna(subset=["week_start", "units_sold"])

    nat = sales.groupby(["sku_id", "week_start"], as_index=False)["units_sold"].sum()
    nat = nat.merge(attrs.drop_duplicates("sku_id"), on="sku_id", how="inner")
    merged = nat.merge(cal_df, on="week_start", how="inner")
    return merged


def week_flags(week_start: str | dt.date | pd.Timestamp) -> dict[str, object]:
    """Holiday flags and names for one Monday week_start (CONTRACTS.md 9.2).

    Returns {"flags": {flag_column: 0 or 1}, "holidays": [plain holiday names]}. A week not in the
    calendar (or an unreadable date, or no calendar at all) gives all flags 0 and no holidays.
    """
    out: dict[str, object] = {"flags": {col: 0 for col in FLAG_COLUMNS}, "holidays": []}
    ts = pd.to_datetime(week_start, errors="coerce")
    if pd.isna(ts):
        return out
    cal_df = _load_calendar_df()
    if cal_df.empty:
        return out
    matched = cal_df[cal_df["week_start"] == pd.Timestamp(ts).normalize()]
    if matched.empty:
        return out

    row = matched.iloc[0]
    flags: dict[str, int] = {}
    for col in FLAG_COLUMNS:
        val = pd.to_numeric(row.get(col, 0), errors="coerce")
        flags[col] = 1 if pd.notna(val) and int(val) != 0 else 0
    raw_names = row.get("holidays_in_week")
    names = "" if pd.isna(raw_names) else str(raw_names).strip()
    holidays = [part.strip() for part in names.split(";") if part.strip()]
    return {"flags": flags, "holidays": holidays}


def lift_by_subcategory(flag: str) -> pd.DataFrame:
    """Compute flagged vs unflagged national weekly mean units and lift per sub-category."""
    col = _normalise_flag_name(flag)
    if col is None:
        return pd.DataFrame(columns=LIFT_BY_SUBCAT_COLUMNS)

    merged = _load_national_history_with_calendar()
    if merged.empty or col not in merged.columns:
        return pd.DataFrame(columns=LIFT_BY_SUBCAT_COLUMNS)

    rows: list[dict[str, object]] = []
    label = FLAG_LABELS[col]
    for sub_cat in sorted(merged["sub_category"].dropna().unique()):
        sub = merged[merged["sub_category"] == sub_cat]
        flag_vals = pd.to_numeric(sub[col], errors="coerce").fillna(0).astype(int)
        flagged = sub.loc[flag_vals == 1, "units_sold"]
        unflagged = sub.loc[flag_vals == 0, "units_sold"]
        mean_f = float(flagged.mean()) if not flagged.empty else float("nan")
        mean_u = float(unflagged.mean()) if not unflagged.empty else float("nan")
        lift = (
            mean_f / mean_u
            if np.isfinite(mean_f) and np.isfinite(mean_u) and mean_u > 0.0
            else float("nan")
        )
        rows.append(
            {
                "sub_category": str(sub_cat),
                "flag": col,
                "label": label,
                "n_flagged": int(len(flagged)),
                "n_unflagged": int(len(unflagged)),
                "mean_flagged": mean_f,
                "mean_unflagged": mean_u,
                "lift": lift,
            }
        )
    return pd.DataFrame(rows, columns=LIFT_BY_SUBCAT_COLUMNS)


def lift_table() -> pd.DataFrame:
    """Compute average sub-category lift per holiday flag across sku_attributes and weekly history."""
    merged = _load_national_history_with_calendar()
    if merged.empty:
        return pd.DataFrame(columns=LIFT_TABLE_COLUMNS)

    rows: list[dict[str, object]] = []
    for col in FLAG_COLUMNS:
        if col not in merged.columns:
            continue
        sub_df = lift_by_subcategory(col)
        valid_lifts = sub_df["lift"].dropna()
        if valid_lifts.empty:
            continue
        rows.append(
            {
                "flag": col,
                "label": FLAG_LABELS[col],
                "lift": float(valid_lifts.mean()),
                "min_lift": float(valid_lifts.min()),
                "max_lift": float(valid_lifts.max()),
                "n_subcategories": int(len(valid_lifts)),
                "n_flagged_weeks": int(
                    merged.loc[pd.to_numeric(merged[col], errors="coerce").fillna(0).astype(int) == 1, "week_start"].nunique()
                ),
            }
        )
    return pd.DataFrame(rows, columns=LIFT_TABLE_COLUMNS)
