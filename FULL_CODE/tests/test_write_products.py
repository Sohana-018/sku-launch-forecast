"""Tests for FULL_CODE/artifacts/products.csv written by write_products.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import write_products  # noqa: E402


def test_products_csv_matches_buy_csv_and_has_non_empty_fields():
    products_path = ROOT / "artifacts" / "products.csv"
    buy_path = ROOT / "buy.csv"

    assert products_path.is_file(), f"Missing {products_path}"
    products = pd.read_csv(products_path, dtype=str, keep_default_na=False)
    buy = pd.read_csv(buy_path, dtype={"sku_id": str})

    assert tuple(products.columns) == write_products.COLUMNS
    assert len(products) == len(buy)
    assert products["sku_id"].nunique() == len(products)
    assert set(products["sku_id"].str.strip()) == set(buy["sku_id"].astype(str).str.strip())

    for col in ("sku_name", "category", "sub_category"):
        assert (products[col].str.strip() != "").all(), f"Empty value in column {col}"

    prices = pd.to_numeric(products["unit_price"], errors="raise")
    assert prices.notna().all() and (prices > 0).all()
