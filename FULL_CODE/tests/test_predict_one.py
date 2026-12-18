"""predict_one() returns the CONTRACTS.md 9.3 shape (Phase 0 stub, made runnable)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest

import pandas as pd

import data as data_mod
import predict
import run as run_mod

CODE_ROOT = Path(__file__).resolve().parents[1]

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


@pytest.fixture(autouse=True)
def _no_r4_data(monkeypatch):
    monkeypatch.delenv("R4_DATA", raising=False)


def test_predict_one_returns_contract_shape():
    _assert_contract_shape(predict.predict_one(PRODUCT))


def test_predict_one_holiday_model_not_available_yet():
    with pytest.raises(NotImplementedError, match="holiday model arrives in Phase 2"):
        predict.predict_one(PRODUCT, use_holidays=True)


def test_predict_one_falls_back_without_catalog_and_holiday_effects(tmp_path, monkeypatch):
    for name in data_mod.REQUIRED_DATA_FILES:  # a complete folder for data.resolve_data_dir()
        (tmp_path / name).write_text("x\n", encoding="utf-8")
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


def test_predict_one_shows_festive_holidays():
    result = predict.predict_one({**PRODUCT, "launch_date": "2026-10-05", "launch_month": 10})
    _assert_contract_shape(result)
    holiday_weeks = {w["week_start"]: w["holidays"] for w in result["weeks"] if w["holidays"]}
    assert holiday_weeks  # Dussehra 2026-10-19 and Diwali 2026-11-02 fall in this window
    assert predict.CALENDAR_NOT_LOADED not in result["warnings"]


def test_predict_one_warns_when_holidays_missing_in_festive_window(monkeypatch):
    import holiday_effects

    monkeypatch.setattr(holiday_effects, "week_flags", lambda _week: {"flags": {}, "holidays": []})
    result = predict.predict_one({**PRODUCT, "launch_date": "2026-10-05", "launch_month": 10})
    assert predict.CALENDAR_NOT_LOADED in result["warnings"]


def test_predict_one_needs_launch_date():
    no_date = {k: v for k, v in PRODUCT.items() if k != "launch_date"}  # launch_month is kept
    with pytest.raises(ValueError, match="launch_date is required to forecast: pick a launch Monday"):
        predict.predict_one(no_date)


def test_importing_predict_does_not_load_bundle():
    code = "import predict; assert predict._BUNDLE_CACHE == {}, predict._BUNDLE_CACHE; print('empty')"
    out = subprocess.run([sys.executable, "-c", code], cwd=CODE_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "empty"


def test_run_and_data_resolve_the_same_folder():
    assert run_mod.resolve_data_dir() == data_mod.resolve_data_dir()


SUBMISSION_PATH = CODE_ROOT.parent / "submission" / "R4_predictions.csv"
BUY_PATH = CODE_ROOT / "buy.csv"
GATE1_TOL = 1.0  # units; do not loosen


def gate1_differences() -> dict[str, float]:
    """predict_one() on every row of new_skus.csv vs the frozen batch outputs (read only):
    max |difference| of weekly national p10/p50/p90 against submission/R4_predictions.csv and of
    buy.qty against buy.csv, plus the counts compared."""
    new_skus = pd.read_csv(data_mod.resolve_data_dir() / "new_skus.csv")
    sub = pd.read_csv(SUBMISSION_PATH, dtype={"sku_id": str}).set_index(["sku_id", "week_number"]).sort_index()
    buy = pd.read_csv(BUY_PATH, dtype={"sku_id": str}).set_index("sku_id")
    worst = {"p10": 0.0, "p50": 0.0, "p90": 0.0, "buy": 0.0}
    for record in new_skus.to_dict("records"):
        result = predict.predict_one(record)
        sku = result["product"]["sku_id"]
        assert sku == record["sku_id"]
        for w in result["weeks"]:
            expected = sub.loc[(sku, w["week"])]
            for q in ("p10", "p50", "p90"):
                worst[q] = max(worst[q], abs(w[q] - float(expected[q])))
        worst["buy"] = max(worst["buy"], abs(result["buy"]["qty"] - int(buy.loc[sku, "buy_qty"])))
    worst["n_skus"] = float(len(new_skus))
    worst["n_weeks"] = float(len(sub))
    return worst


def test_gate1_predict_one_matches_batch_for_all_150_skus():
    worst = gate1_differences()
    assert worst["n_skus"] == 150 and worst["n_weeks"] == 150 * 8
    for key in ("p10", "p50", "p90", "buy"):
        assert worst[key] <= GATE1_TOL, (key, worst[key])


def test_predict_one_drivers_are_labelled_placeholders_while_driver_units_is_a_stub():
    result = predict.predict_one(PRODUCT)
    drivers = result["drivers"]
    assert len(drivers) == 5
    import explain

    stub = explain.driver_units(None, None)
    if stub.equals(explain.driver_units(None, pd.DataFrame())):  # still the Phase 0 stub
        assert all(d["label"].startswith("placeholder:") for d in drivers)
