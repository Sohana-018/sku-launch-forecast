"""Catalog options, sub-category price banding, launch calendar window, and product validation."""

from __future__ import annotations

from collections.abc import Mapping
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from config import HORIZON
import data as data_mod
import similarity

PRODUCT_KEYS = tuple(data_mod.ATTR_COLS)
VALID_BANDS = ("value", "mid", "premium")
REQUIRED_KEYS = (
    "category", "sub_category", "colour", "material", "price_inr", "brand_tier",
    "launch_date", "marketing_spend_flag",
)
DEFAULT_SKU_ID = "NEW-0001"


def _data_dir() -> Path | None:
    """The pack data folder from run.resolve_data_dir(): R4_DATA, then data/, then pack/data/,
    resolved from the repo root. None if no complete folder exists."""
    import run as run_mod  # lazy: run.py imports the whole pipeline

    try:
        return run_mod.resolve_data_dir()
    except FileNotFoundError:
        return None


def _load_history_df() -> pd.DataFrame:
    """Load sku_attributes_history.csv from the data folder, returning empty DataFrame if missing."""
    ddir = _data_dir()
    if ddir is None:
        return pd.DataFrame()
    path = ddir / "sku_attributes_history.csv"
    if not path.is_file():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df

    work = df.copy()
    for col in ("category", "sub_category", "price_band", "brand_tier"):
        if col in work.columns:
            work[col] = work[col].astype(str).str.strip().str.lower()
    if "colour" in work.columns:
        work["colour"] = work["colour"].map(similarity.normalise_colour)
    if "material" in work.columns:
        work["material"] = work["material"].map(similarity._clean_material)
    if "price_inr" in work.columns:
        work["price_inr"] = pd.to_numeric(work["price_inr"], errors="coerce")
    return work


def _price_cutoffs_by_subcategory(history_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Compute (value|mid, mid|premium) midpoint cutoffs per sub_category from history."""
    if history_df.empty or not {"sub_category", "price_band", "price_inr"}.issubset(history_df.columns):
        return {}

    valid = history_df.dropna(subset=["price_inr"]).copy()
    cutoffs: dict[str, tuple[float, float]] = {}
    for sub_cat, grp in valid.groupby("sub_category"):
        by_band = grp.groupby("price_band")["price_inr"]
        has_val = "value" in by_band.groups
        has_mid = "mid" in by_band.groups
        has_prem = "premium" in by_band.groups

        if has_val and has_mid:
            cut_low = 0.5 * (float(by_band.get_group("value").max()) + float(by_band.get_group("mid").min()))
        else:
            cut_low = float(grp["price_inr"].quantile(1.0 / 3.0))

        if has_mid and has_prem:
            cut_high = 0.5 * (float(by_band.get_group("mid").max()) + float(by_band.get_group("premium").min()))
        else:
            cut_high = float(grp["price_inr"].quantile(2.0 / 3.0))

        if cut_high < cut_low:
            cut_low, cut_high = cut_high, cut_low
        cutoffs[str(sub_cat)] = (cut_low, cut_high)
    return cutoffs


def get_options() -> dict[str, dict[str, dict[str, object]]]:
    """Return category -> sub_category -> seen colours, materials, and price bounds from history."""
    history_df = _load_history_df()
    if history_df.empty:
        return {}

    options: dict[str, dict[str, dict[str, object]]] = {}
    for cat in sorted(history_df["category"].dropna().unique()):
        cat_df = history_df[history_df["category"] == cat]
        sub_map: dict[str, dict[str, object]] = {}
        for sub_cat in sorted(cat_df["sub_category"].dropna().unique()):
            sub_df = cat_df[cat_df["sub_category"] == sub_cat]
            prices = sub_df["price_inr"].dropna()
            if prices.empty:
                price_info = {"min": 0.0, "typical_low": 0.0, "typical_high": 0.0, "max": 0.0}
            else:
                price_info = {
                    "min": int(round(float(prices.min()))),
                    "typical_low": int(round(float(prices.quantile(0.25)))),
                    "typical_high": int(round(float(prices.quantile(0.75)))),
                    "max": int(round(float(prices.max()))),
                }
            sub_map[str(sub_cat)] = {
                "colours": sorted({str(c) for c in sub_df["colour"].dropna() if str(c).strip()}),
                "materials": sorted({str(m) for m in sub_df["material"].dropna() if str(m).strip()}),
                "price": price_info,
            }
        options[str(cat)] = sub_map
    return options


def price_band_for(sub_category: str, price: float | int) -> str:
    """Return value, mid, or premium using sub_category cutoffs from sku_attributes_history.csv."""
    try:
        price_val = float(price)
    except (TypeError, ValueError):
        return "mid"
    if not np.isfinite(price_val):
        return "mid"

    history_df = _load_history_df()
    cutoffs = _price_cutoffs_by_subcategory(history_df)
    key = str(sub_category).strip().lower() if sub_category is not None else ""
    bounds = cutoffs.get(key)
    if bounds is None and cutoffs:
        all_prices = history_df["price_inr"].dropna()
        if not all_prices.empty:
            bounds = (float(all_prices.quantile(1.0 / 3.0)), float(all_prices.quantile(2.0 / 3.0)))
    if bounds is None:
        return "mid"

    cut_low, cut_high = bounds
    if price_val <= cut_low:
        return "value"
    if price_val <= cut_high:
        return "mid"
    return "premium"


def launch_window() -> tuple[dt.date, dt.date]:
    """Return (first_monday, last_monday) as dates: every launch Monday whose 8 forecast weeks
    are all weeks of holiday_calendar.csv. Raises FileNotFoundError if the calendar is missing."""
    ddir = _data_dir()
    cal_path = ddir / "holiday_calendar.csv" if ddir is not None else None
    if cal_path is None or not cal_path.is_file():
        raise FileNotFoundError("holiday_calendar.csv not found (looked in R4_DATA, data/, pack/data/)")
    cal = pd.read_csv(cal_path)
    week_starts = pd.to_datetime(cal["week_start"], errors="coerce").dropna()
    week_starts = week_starts[week_starts.dt.day_of_week == 0].drop_duplicates().sort_values()
    if week_starts.empty:
        raise ValueError(f"{cal_path} has no Monday week_start rows")

    known = set(week_starts)
    span = [pd.Timedelta(weeks=i) for i in range(HORIZON)]
    allowed = [ws for ws in week_starts if all(ws + d in known for d in span)]
    if not allowed:
        raise ValueError(f"{cal_path} has no run of {HORIZON} consecutive weeks")
    return (allowed[0].date(), allowed[-1].date())


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and not np.isfinite(value):
        return True
    return str(value).strip() in ("", "nan", "None", "NaT")


def _parse_monday(value: object) -> pd.Timestamp | None:
    ts = pd.to_datetime(value, errors="coerce") if not _is_missing(value) else pd.NaT
    return None if pd.isna(ts) else pd.Timestamp(ts).normalize()


def _parse_month(value: object) -> int | None:
    try:
        month = int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return month if 1 <= month <= 12 else None


def validate_product(product: Mapping[str, object] | object) -> tuple[dict[str, object], list[str]]:
    """Clean one product record (CONTRACTS.md 9.1) and return plain-English warnings.

    Every input key is kept (including launch_date and sku_name). Raises ValueError naming the
    missing key(s) when a required key is absent or blank. launch_date may be left out only if a
    valid launch_month is given. launch_month is derived from launch_date, and price_band from
    price_band_for() when missing.
    """
    if not isinstance(product, Mapping):
        raise ValueError("Product must be a mapping of the CONTRACTS.md 9.1 keys")
    raw: Mapping[str, object] = product
    warnings: list[str] = []

    launch_ts = _parse_monday(raw.get("launch_date"))
    input_month = _parse_month(raw.get("launch_month"))
    missing = [
        key for key in REQUIRED_KEYS
        if _is_missing(raw.get(key)) and not (key == "launch_date" and input_month is not None)
    ]
    if not missing and launch_ts is None and input_month is None:
        missing = ["launch_date"]  # given but not a date, and no launch_month to fall back on
    if missing:
        raise ValueError(f"Product is missing required key(s): {', '.join(missing)}")

    history_df = _load_history_df()
    has_history = not history_df.empty

    sku_raw = raw.get("sku_id")
    sku_id = DEFAULT_SKU_ID if _is_missing(sku_raw) else str(sku_raw).strip()
    if _is_missing(sku_raw):
        warnings.append(f"Missing sku_id; using {DEFAULT_SKU_ID}.")

    category = str(raw["category"]).strip().lower()
    if has_history and category not in set(history_df["category"].dropna()):
        warnings.append(f"Category '{category}' has not appeared in past launches.")

    sub_category = str(raw["sub_category"]).strip().lower()
    if has_history and sub_category not in set(history_df["sub_category"].dropna()):
        warnings.append(f"Sub-category '{sub_category}' has not appeared in past launches.")

    colour = similarity.normalise_colour(raw["colour"])
    if has_history and colour not in set(history_df["colour"].dropna()):
        warnings.append(f"The colour '{colour}' has never been sold in history.")

    material = similarity._clean_material(raw["material"])
    if has_history and material not in set(history_df["material"].dropna()):
        warnings.append(f"The material '{material}' has never been sold in history.")

    sub_prices = (
        history_df.loc[history_df["sub_category"] == sub_category, "price_inr"].dropna()
        if has_history
        else pd.Series(dtype=float)
    )
    fallback_price = float(sub_prices.median()) if not sub_prices.empty else 1000.0

    price_raw = raw.get("price_inr")
    try:
        price_val = float(price_raw)  # type: ignore[arg-type]
        if not np.isfinite(price_val) or price_val <= 0.0:
            raise ValueError("non-positive price")
    except (TypeError, ValueError):
        price_val = fallback_price
        warnings.append(f"Invalid price; defaulted to {int(round(price_val))}.")

    if not sub_prices.empty:
        p_min = float(sub_prices.min())
        p_max = float(sub_prices.max())
        if price_val < p_min or price_val > p_max:
            warnings.append(
                f"Price {int(round(price_val))} is outside the historical {sub_category} range ({int(p_min)} to {int(p_max)})."
            )

    inferred_band = price_band_for(sub_category, price_val)
    band_raw = raw.get("price_band")
    if band_raw is None or str(band_raw).strip().lower() not in VALID_BANDS:
        price_band = inferred_band
    else:
        price_band = str(band_raw).strip().lower()
        if has_history and price_band != inferred_band:
            price_band = inferred_band
            warnings.append(f"Adjusted price_band to '{inferred_band}' to match historical {sub_category} cutoffs.")

    brand_tier = str(raw["brand_tier"]).strip().lower()
    if has_history and brand_tier not in set(history_df["brand_tier"].dropna()):
        warnings.append(f"Brand tier '{brand_tier}' has not appeared in past launches.")

    if launch_ts is not None:
        month_val = int(launch_ts.month)
        if input_month is not None and input_month != month_val:
            warnings.append(f"launch_month {input_month} did not match launch_date; using {month_val}.")
        if launch_ts.day_of_week != 0:
            warnings.append(f"Launch date {launch_ts.date()} is not a Monday.")
        try:
            first, last = launch_window()
            if not (first <= launch_ts.date() <= last):
                warnings.append(f"Launch date {launch_ts.date()} is outside the forecast window {first} to {last}.")
        except (FileNotFoundError, ValueError):
            pass
    else:
        month_val = int(input_month)  # validated above: launch_date may be absent only with a month

    mkt_raw = raw.get("marketing_spend_flag")
    try:
        mkt_val = 1 if int(float(mkt_raw)) != 0 else 0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        mkt_val = 0
        warnings.append("Invalid marketing_spend_flag; defaulted to 0.")

    price_out: int | float = int(round(price_val)) if float(price_val).is_integer() else float(price_val)
    cleaned: dict[str, object] = dict(raw)  # keep every input key (sku_name, launch_date, ...)
    cleaned.update({
        "sku_id": sku_id,
        "category": category,
        "sub_category": sub_category,
        "colour": colour,
        "material": material,
        "price_inr": price_out,
        "price_band": price_band,
        "brand_tier": brand_tier,
        "launch_month": month_val,
        "marketing_spend_flag": mkt_val,
    })
    if launch_ts is not None:
        cleaned["launch_date"] = str(launch_ts.date())
    return cleaned, warnings
