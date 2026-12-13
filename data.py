"""Build the SKU launch training tables and load new SKUs from CSVs."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(os.environ.get("R4_DATA", Path(__file__).resolve().parent / "data"))

ATTR_COLS = [
    "sku_id",
    "category",
    "sub_category",
    "colour",
    "material",
    "price_inr",
    "price_band",
    "brand_tier",
    "launch_month",
    "marketing_spend_flag",
]
CURVE_COLS = ["sku_id", "week_number", "national_units"]
MIN_LAUNCH_DATE = pd.Timestamp("2023-07-03")


def _clean_attributes(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Strip/title-case colour and replace blank material with 'unknown'."""
    cleaned = df.copy()
    colours_before = int(cleaned["colour"].nunique())
    cleaned["colour"] = cleaned["colour"].str.strip().str.title()
    colours_after = int(cleaned["colour"].nunique())
    cleaned["material"] = cleaned["material"].fillna("").str.strip().replace("", "unknown")
    return cleaned, colours_before, colours_after


def build_training_table(
    attrs_path: str | Path = DATA_DIR / "sku_attributes_history.csv",
    sales_path: str | Path = DATA_DIR / "weekly_sales_history.csv",
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, filter, aggregate, and clean SKU curves and attributes."""
    attrs = pd.read_csv(attrs_path)
    weekly = pd.read_csv(sales_path)

    attrs["launch_date"] = pd.to_datetime(attrs["launch_date"])
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])

    # 1. Keep only past SKUs launched on or after 2023-07-03.
    attrs = attrs[attrs["launch_date"] >= MIN_LAUNCH_DATE].copy()

    # 2. Join weekly sales to launch_date and compute launch week_number (1-indexed).
    merged = weekly.merge(attrs[["sku_id", "launch_date"]], on="sku_id", how="inner")
    merged["week_number"] = (merged["week_start"] - merged["launch_date"]).dt.days // 7 + 1

    # 3. Keep weeks 1 to 8 only, and sum units_sold across all clusters.
    merged = merged[merged["week_number"].between(1, 8)]
    curves = (
        merged.groupby(["sku_id", "week_number"], as_index=False)["units_sold"]
        .sum()
        .rename(columns={"units_sold": "national_units"})
    )

    # 4. Keep only SKUs that have all 8 weeks present.
    week_counts = curves.groupby("sku_id")["week_number"].nunique()
    valid_skus = week_counts[week_counts == 8].index
    curves = (
        curves[curves["sku_id"].isin(valid_skus)]
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)[CURVE_COLS]
    )
    attrs = (
        attrs[attrs["sku_id"].isin(valid_skus)]
        .sort_values("sku_id")
        .reset_index(drop=True)
    )

    # 5. Clean attributes: strip and title-case colour, replace blank material with "unknown".
    attrs, colours_before, colours_after = _clean_attributes(attrs)

    # 6. Return curves and attrs with the requested columns.
    attrs = attrs[ATTR_COLS].copy()

    if verbose:
        print(f"{attrs['sku_id'].nunique():,} SKUs")
        print(f"{len(curves):,} rows")
        print(f"{int(curves['national_units'].sum()):,} total units")
        print(f"colour values {colours_before} before cleaning, {colours_after} after")

    return curves, attrs


def load_new_skus(
    new_skus_path: str | Path = DATA_DIR / "new_skus.csv",
) -> pd.DataFrame:
    """Load new_skus.csv, apply history cleaning, and return ATTR_COLS without discontinued_date."""
    new_skus = pd.read_csv(new_skus_path)
    if "discontinued_date" in new_skus.columns:
        new_skus = new_skus.drop(columns=["discontinued_date"])
    new_skus, _, _ = _clean_attributes(new_skus)
    return new_skus[ATTR_COLS].copy()


def summarize_new_skus(new_skus: pd.DataFrame, attrs: pd.DataFrame) -> None:
    """Print new SKU count, unseen attribute values, and blank material counts vs history."""
    unseen_subcats = sorted(set(new_skus["sub_category"].dropna()) - set(attrs["sub_category"].dropna()))
    unseen_tiers = sorted(set(new_skus["brand_tier"].dropna()) - set(attrs["brand_tier"].dropna()))
    unseen_colours = sorted(set(new_skus["colour"].dropna()) - set(attrs["colour"].dropna()))
    new_blanks = int((new_skus["material"] == "unknown").sum())
    hist_blanks = int((attrs["material"] == "unknown").sum())

    print(f"{len(new_skus):,} new SKUs")
    print(f"sub-categories not in history ({len(unseen_subcats)}): {unseen_subcats}")
    print(f"brand tiers not in history ({len(unseen_tiers)}): {unseen_tiers}")
    print(f"colours not in history ({len(unseen_colours)}): {unseen_colours}")
    print(f"blank materials: {new_blanks:,} in new_skus vs {hist_blanks:,} in history")


if __name__ == "__main__":
    _, hist_attrs = build_training_table()
    new_attrs = load_new_skus()
    summarize_new_skus(new_attrs, hist_attrs)
