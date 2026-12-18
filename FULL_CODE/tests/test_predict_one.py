"""predict_one() returns the CONTRACTS.md 9.3 shape (Phase 0 stub, made runnable)."""

from __future__ import annotations

import math
import sys

import pytest

import predict

PRODUCT = {
    "sku_id": "SKU-0LNJNANY",
    "sku_name": "Kavyora Women's Khadi Anarkali Kurta - Off White",
    "category": "apparel",
    "sub_category": "kurtas",
    "colour": "Off White",
    "material": "Khadi",
    "price_inr": 1349,
    "price_band": "mid",
    "brand_tier": "national_brand",
    "launch_date": "2026-07-06",
    "launch_month": 7,
    "marketing_spend_flag": 1,
}

RESULT_KEYS = {"product", "weeks", "total", "buy", "neighbours", "confidence", "drivers", "warnings", "holiday_source"}
WEEK_KEYS = {"week", "week_start", "p10", "p50", "p90", "holidays", "holiday_units"}


def _assert_contract_shape(result: dict) -> None:
    assert RESULT_KEYS <= set(result)

    weeks = result["weeks"]
    assert len(weeks) == 8
    assert [w["week"] for w in weeks] == list(range(1, 9))
    for w in weeks:
        assert WEEK_KEYS <= set(w)
        values = [w["p10"], w["p50"], w["p90"], w["holiday_units"]]
        assert all(isinstance(v, float) and math.isfinite(v) for v in values)
        assert 0.0 <= w["p10"] <= w["p50"] <= w["p90"]
        assert isinstance(w["holidays"], list)

    assert set(result["total"]) == {"p10", "p50", "p90"}
    assert all(math.isfinite(v) for v in result["total"].values())

    buy = result["buy"]
    assert set(buy) == {"qty", "ratio", "low_conf"}
    assert isinstance(buy["qty"], int) and not isinstance(buy["qty"], bool)
    assert math.isfinite(buy["ratio"]) and isinstance(buy["low_conf"], bool)

    neighbours = result["neighbours"]
    assert len(neighbours) == 5
    for n in neighbours:
        assert isinstance(n, dict) and {"sku_id", "sku_name", "distance", "units_8wk"} <= set(n)

    conf = result["confidence"]
    assert {"score", "level", "reasons"} <= set(conf)
    assert 0.0 <= conf["score"] <= 100.0 and isinstance(conf["reasons"], list)

    assert len(result["drivers"]) == 5
    assert all({"feature", "label", "units"} <= set(d) for d in result["drivers"])
    assert isinstance(result["warnings"], list)
    assert result["holiday_source"] == "average lift"


def test_predict_one_returns_contract_shape():
    _assert_contract_shape(predict.predict_one(PRODUCT))


def test_predict_one_holiday_model_not_available_yet():
    with pytest.raises(NotImplementedError, match="holiday model arrives in Phase 2"):
        predict.predict_one(PRODUCT, use_holidays=True)


def test_predict_one_falls_back_without_catalog_and_holiday_effects(tmp_path, monkeypatch):
    calendar = tmp_path / "holiday_calendar.csv"
    calendar.write_text(
        "week_start,holidays_in_week,has_national_holiday,diwali_week_flag\n"
        "2026-07-13,Test Holiday,1,0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("R4_DATA", str(tmp_path))
    monkeypatch.setitem(sys.modules, "catalog", None)          # import catalog -> ImportError
    monkeypatch.setitem(sys.modules, "holiday_effects", None)  # import holiday_effects -> ImportError

    result = predict.predict_one(PRODUCT)
    _assert_contract_shape(result)
    assert result["product"]["launch_month"] == 7
    assert [w["holidays"] for w in result["weeks"]][:2] == [[], ["Test Holiday"]]

    incomplete = {k: v for k, v in PRODUCT.items() if k != "brand_tier"}
    with pytest.raises(ValueError, match="brand_tier"):
        predict.predict_one(incomplete)
