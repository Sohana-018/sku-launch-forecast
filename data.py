"""Build the SKU launch training tables from historical attribute and sales CSVs."""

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
    colours_before = int(attrs["colour"].nunique())
    attrs["colour"] = attrs["colour"].str.strip().str.title()
    colours_after = int(attrs["colour"].nunique())
    attrs["material"] = attrs["material"].fillna("").str.strip().replace("", "unknown")

    # 6. Return curves and attrs with the requested columns.
    attrs = attrs[ATTR_COLS].copy()

    if verbose:
        print(f"{attrs['sku_id'].nunique():,} SKUs")
        print(f"{len(curves):,} rows")
        print(f"{int(curves['national_units'].sum()):,} total units")
        print(f"colour values {colours_before} before cleaning, {colours_after} after")

    return curves, attrs


if __name__ == "__main__":
    build_training_table()
