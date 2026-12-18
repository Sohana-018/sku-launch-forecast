"""Catalog options, sub-category price banding, launch calendar window, and product validation."""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import DAYS_PER_WEEK, HORIZON
import data as data_mod
import similarity

PRODUCT_KEYS = tuple(data_mod.ATTR_COLS)
VALID_BANDS = ("value", "mid", "premium")


def _data_dir() -> Path:
    """Resolve data directory via R4_DATA first, falling back to data.DATA_DIR."""
    env_dir = os.environ.get("R4_DATA")
    return Path(env_dir) if env_dir else Path(data_mod.DATA_DIR)


def _load_history_df() -> pd.DataFrame:
    """Load sku_attributes_history.csv from DATA_DIR, returning empty DataFrame if missing."""
    path = _data_dir() / "sku_attributes_history.csv"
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


def launch_window() -> tuple[str, str]:
    """Return (first_monday, last_monday) so all 8 forecast weeks end on or before calendar end."""
    cal_path = _data_dir() / "holiday_calendar.csv"
    if not cal_path.is_file():
        return ("", "")
    try:
        cal = pd.read_csv(cal_path)
    except Exception:
        return ("", "")
    if cal.empty or "week_start" not in cal.columns:
        return ("", "")

    week_starts = pd.to_datetime(cal["week_start"], errors="coerce").dropna().sort_values()
    if week_starts.empty:
        return ("", "")

    first_monday = week_starts.iloc[0]
    cal_end = week_starts.iloc[-1]
    span_days = pd.Timedelta(days=HORIZON * DAYS_PER_WEEK - 1)
    allowed = week_starts[week_starts + span_days <= cal_end]
    if allowed.empty:
        return ("", "")

    last_monday = allowed.iloc[-1]
    return (str(first_monday.date()), str(last_monday.date()))


def validate_product(product: Mapping[str, object] | object) -> tuple[dict[str, object], list[str]]:
    """Clean one product dict into the 10-key contract shape and return plain-English warnings."""
    raw: Mapping[str, object] = product if isinstance(product, Mapping) else {}
    warnings: list[str] = []
    if not isinstance(product, Mapping):
        warnings.append("Product input was not a mapping; defaults were applied.")

    history_df = _load_history_df()
    has_history = not history_df.empty

    sku_raw = raw.get("sku_id")
    sku_id = str(sku_raw).strip() if sku_raw is not None and str(sku_raw).strip() not in ("", "nan", "None") else "NEW-SKU"
    if sku_raw is None or str(sku_raw).strip() == "":
        warnings.append("Missing sku_id; defaulted to NEW-SKU.")

    cat_raw = raw.get("category")
    category = str(cat_raw).strip().lower() if cat_raw is not None and str(cat_raw).strip() else ""
    if not category:
        category = str(history_df["category"].mode().iloc[0]) if has_history else "apparel"
        warnings.append(f"Missing category; defaulted to {category}.")
    elif has_history and category not in set(history_df["category"].dropna()):
        warnings.append(f"Category '{category}' has not appeared in past launches.")

    sub_raw = raw.get("sub_category")
    sub_category = str(sub_raw).strip().lower() if sub_raw is not None and str(sub_raw).strip() else ""
    if not sub_category:
        sub_category = str(history_df["sub_category"].mode().iloc[0]) if has_history else "kurtas"
        warnings.append(f"Missing sub-category; defaulted to {sub_category}.")
    elif has_history and sub_category not in set(history_df["sub_category"].dropna()):
        warnings.append(f"Sub-category '{sub_category}' has not appeared in past launches.")

    colour_raw = raw.get("colour")
    if colour_raw is None or str(colour_raw).strip() == "":
        colour = "Black"
        warnings.append("Missing colour; defaulted to Black.")
    else:
        colour = similarity.normalise_colour(colour_raw)
        if has_history and colour not in set(history_df["colour"].dropna()):
            warnings.append(f"The colour '{colour}' has never been sold in history.")

    mat_raw = raw.get("material")
    material = similarity._clean_material(mat_raw)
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

    tier_raw = raw.get("brand_tier")
    brand_tier = str(tier_raw).strip().lower() if tier_raw is not None and str(tier_raw).strip() else "national_brand"
    if has_history and brand_tier not in set(history_df["brand_tier"].dropna()):
        warnings.append(f"Brand tier '{brand_tier}' has not appeared in past launches.")

    month_raw = raw.get("launch_month")
    try:
        month_val = int(float(month_raw))  # type: ignore[arg-type]
        if not (1 <= month_val <= 12):
            raise ValueError("month out of range")
    except (TypeError, ValueError):
        month_val = 7
        warnings.append("Invalid launch_month; defaulted to 7.")

    mkt_raw = raw.get("marketing_spend_flag")
    try:
        mkt_val = 1 if int(float(mkt_raw)) != 0 else 0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        mkt_val = 0
        warnings.append("Invalid marketing_spend_flag; defaulted to 0.")

    price_out: int | float = int(round(price_val)) if float(price_val).is_integer() else float(price_val)
    cleaned: dict[str, object] = {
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
    }
    return cleaned, warnings
