"""v2 contract tests for config switch, product schema, catalog, and holiday_effects."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import data as data_mod  # noqa: E402

EXPECTED_PRODUCT_KEYS = (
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
)


def _sample_product() -> dict:
    return {
        "sku_id": "SKU-TEST-001",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Navy Blue",
        "material": "Cotton",
        "price_inr": 1299,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_month": 8,
        "marketing_spend_flag": 1,
    }


def _require_data_csvs(*filenames: str) -> None:
    for name in filenames:
        if not (data_mod.DATA_DIR / name).is_file():
            pytest.skip(f"{name} not present under data.DATA_DIR")


def test_config_use_holiday_features_is_false():
    assert hasattr(config, "USE_HOLIDAY_FEATURES")
    assert config.USE_HOLIDAY_FEATURES is False


def test_product_record_has_exact_ten_keys():
    product = _sample_product()
    assert tuple(product.keys()) == EXPECTED_PRODUCT_KEYS
    assert len(product) == 10
    assert tuple(data_mod.ATTR_COLS) == EXPECTED_PRODUCT_KEYS


def test_catalog_get_options_contract():
    _require_data_csvs("sku_attributes_history.csv")
    catalog = pytest.importorskip("catalog")
    sig = inspect.signature(catalog.get_options)
    required = [
        p for p in sig.parameters.values() if p.default is inspect.Parameter.empty
    ]
    assert len(required) == 0

    options = catalog.get_options()
    assert isinstance(options, dict)
    assert len(options) > 0


def test_catalog_price_band_for_contract():
    catalog = pytest.importorskip("catalog")
    sig = inspect.signature(catalog.price_band_for)
    params = list(sig.parameters)
    assert params[:2] == ["sub_category", "price"]

    band = catalog.price_band_for("kurtas", 1299)
    assert isinstance(band, str)
    assert band in {"value", "mid", "premium"}


def test_catalog_launch_window_contract():
    catalog = pytest.importorskip("catalog")
    sig = inspect.signature(catalog.launch_window)
    required = [
        p for p in sig.parameters.values() if p.default is inspect.Parameter.empty
    ]
    assert len(required) == 0

    window = catalog.launch_window()
    assert isinstance(window, tuple)
    assert len(window) == 2


def test_catalog_validate_product_contract():
    catalog = pytest.importorskip("catalog")
    sig = inspect.signature(catalog.validate_product)
    params = list(sig.parameters)
    assert len(params) >= 1 and params[0] == "product"

    result = catalog.validate_product(_sample_product())
    assert isinstance(result, tuple)
    assert len(result) == 2
    cleaned, warnings = result
    assert isinstance(cleaned, dict)
    assert set(cleaned.keys()) == set(EXPECTED_PRODUCT_KEYS)
    assert isinstance(warnings, list)


def test_holiday_effects_week_flags_contract():
    holiday_effects = pytest.importorskip("holiday_effects")
    sig = inspect.signature(holiday_effects.week_flags)
    params = list(sig.parameters)
    assert len(params) >= 1 and params[0] == "week_start"

    flags = holiday_effects.week_flags("2026-07-06")
    assert isinstance(flags, dict)


def test_holiday_effects_lift_table_contract():
    _require_data_csvs(
        "sku_attributes_history.csv",
        "weekly_sales_history.csv",
        "holiday_calendar.csv",
    )
    holiday_effects = pytest.importorskip("holiday_effects")
    sig = inspect.signature(holiday_effects.lift_table)
    required = [
        p for p in sig.parameters.values() if p.default is inspect.Parameter.empty
    ]
    assert len(required) == 0

    df = holiday_effects.lift_table()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_holiday_effects_lift_by_subcategory_contract():
    _require_data_csvs(
        "sku_attributes_history.csv",
        "weekly_sales_history.csv",
        "holiday_calendar.csv",
    )
    holiday_effects = pytest.importorskip("holiday_effects")
    sig = inspect.signature(holiday_effects.lift_by_subcategory)
    params = list(sig.parameters)
    assert len(params) >= 1 and params[0] == "flag"

    df = holiday_effects.lift_by_subcategory("festive_sale_flag")
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
