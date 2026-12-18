"""Phase 2 festive holiday lift tests for predict.predict_one()."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import data as data_mod  # noqa: E402
import holiday_effects  # noqa: E402
import predict  # noqa: E402

FESTIVE_PRODUCT = {
    "sku_id": "SKU-HOLIDAY-TEST",
    "sku_name": "Kavyora Women's Khadi Anarkali Kurta - Off White",
    "category": "apparel",
    "sub_category": "kurtas",
    "colour": "Off White",
    "material": "Khadi",
    "price_inr": 1349,
    "price_band": "mid",
    "brand_tier": "national_brand",
    "launch_date": "2026-10-05",
    "launch_month": 10,
    "marketing_spend_flag": 1,
}

NON_FESTIVE_PRODUCT = {
    **FESTIVE_PRODUCT,
    "sku_id": "SKU-NONHOLIDAY-TEST",
    "launch_date": "2026-07-06",
    "launch_month": 7,
}


def _resolve_pack_dir() -> Path:
    try:
        return data_mod.resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("Competition pack CSVs not found by data.resolve_data_dir().")


def _is_festive_week(week_start: str) -> bool:
    flags = holiday_effects.week_flags(week_start).get("flags") or {}
    return bool(
        int(flags.get("festive_sale_flag", 0) or 0)
        or int(flags.get("diwali_week_flag", 0) or 0)
    )


def test_festive_holiday_weeks_scale_by_measured_factor():
    _resolve_pack_dir()
    base = predict.predict_one(dict(FESTIVE_PRODUCT), use_holidays=False)
    scaled = predict.predict_one(dict(FESTIVE_PRODUCT), use_holidays=True)

    festive_count = 0
    for w_base, w_scaled in zip(base["weeks"], scaled["weeks"]):
        assert w_base["holiday_units"] == 0.0
        if _is_festive_week(w_base["week_start"]):
            festive_count += 1
            for q in ("p10", "p50", "p90"):
                assert w_scaled[q] == pytest.approx(
                    w_base[q] * config.FESTIVE_LIFT_MULTIPLIER, rel=1e-6
                )
            expected_extra = round(w_scaled["p50"] - w_base["p50"], 1)
            assert w_scaled["holiday_units"] == pytest.approx(expected_extra, abs=1e-6)
            assert w_scaled["holiday_units"] > 0.0
    assert festive_count >= 1


def test_non_holiday_and_non_festive_weeks_unchanged():
    _resolve_pack_dir()
    for product in (FESTIVE_PRODUCT, NON_FESTIVE_PRODUCT):
        base = predict.predict_one(dict(product), use_holidays=False)
        scaled = predict.predict_one(dict(product), use_holidays=True)
        non_festive_count = 0
        for w_base, w_scaled in zip(base["weeks"], scaled["weeks"]):
            if not _is_festive_week(w_base["week_start"]):
                non_festive_count += 1
                for q in ("p10", "p50", "p90"):
                    assert w_scaled[q] == pytest.approx(w_base[q], rel=1e-9)
                assert w_scaled["holiday_units"] == 0.0
        assert non_festive_count >= 1

    base_nf = predict.predict_one(dict(NON_FESTIVE_PRODUCT), use_holidays=False)
    scaled_nf = predict.predict_one(dict(NON_FESTIVE_PRODUCT), use_holidays=True)
    assert scaled_nf["total"] == pytest.approx(base_nf["total"], rel=1e-9)
    assert scaled_nf["buy"]["qty"] == base_nf["buy"]["qty"]


def test_predict_one_same_input_gives_same_output_twice():
    _resolve_pack_dir()
    first = predict.predict_one(dict(FESTIVE_PRODUCT))
    second = predict.predict_one(dict(FESTIVE_PRODUCT))
    assert first == second


def test_buy_quantity_moves_consistently_with_scaled_forecast():
    _resolve_pack_dir()
    base = predict.predict_one(dict(FESTIVE_PRODUCT), use_holidays=False)
    scaled = predict.predict_one(dict(FESTIVE_PRODUCT), use_holidays=True)

    assert scaled["total"]["p50"] > base["total"]["p50"]
    assert scaled["total"]["p50"] == pytest.approx(
        sum(w["p50"] for w in scaled["weeks"]), rel=1e-9
    )
    assert scaled["buy"]["ratio"] == pytest.approx(base["buy"]["ratio"], rel=1e-9)
    expected_qty = int(np.round(scaled["buy"]["ratio"] * scaled["total"]["p50"]))
    assert scaled["buy"]["qty"] == expected_qty
    assert scaled["buy"]["qty"] > base["buy"]["qty"]
