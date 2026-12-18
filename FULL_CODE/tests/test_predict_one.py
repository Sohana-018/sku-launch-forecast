"""predict_one() returns the CONTRACTS.md 9.3 shape (Phase 0 stub, made runnable)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest

import pandas as pd

import data as data_mod
from pack_guard import resolve_pack_or_skip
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
    resolve_pack_or_skip()
    _assert_contract_shape(predict.predict_one(PRODUCT))


def test_predict_one_holiday_model_not_available_yet():
    with pytest.raises(NotImplementedError, match="holiday model arrives in Phase 2"):
        predict.predict_one(PRODUCT, use_holidays=True)


def test_predict_one_falls_back_without_catalog_and_holiday_effects(tmp_path, monkeypatch):
    for name in data_mod.REQUIRED_DATA_FILES:  # a complete folder for data.resolve_data_dir()
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    (tmp_path / "sku_attributes_history.csv").write_text("sku_id,sku_name\n", encoding="utf-8")
    pd.DataFrame([{k: PRODUCT[k] for k in ("sku_id", *data_mod.ATTR_COLS[1:])}]).to_csv(
        tmp_path / "new_skus.csv", index=False
    )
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
    resolve_pack_or_skip()
    result = predict.predict_one({**PRODUCT, "launch_date": "2026-10-05", "launch_month": 10})
    _assert_contract_shape(result)
    holiday_weeks = {w["week_start"]: w["holidays"] for w in result["weeks"] if w["holidays"]}
    assert holiday_weeks  # Dussehra 2026-10-19 and Diwali 2026-11-02 fall in this window
    assert predict.CALENDAR_NOT_LOADED not in result["warnings"]


def test_predict_one_warns_when_holidays_missing_in_festive_window(monkeypatch):
    resolve_pack_or_skip()
    import holiday_effects

    monkeypatch.setattr(holiday_effects, "week_flags", lambda _week: {"flags": {}, "holidays": []})
    result = predict.predict_one({**PRODUCT, "launch_date": "2026-10-05", "launch_month": 10})
    assert predict.CALENDAR_NOT_LOADED in result["warnings"]


def test_predict_one_needs_launch_date():
    resolve_pack_or_skip()
    no_date = {k: v for k, v in PRODUCT.items() if k != "launch_date"}  # launch_month is kept
    with pytest.raises(ValueError, match="launch_date is required to forecast: pick a launch Monday"):
        predict.predict_one(no_date)


def test_importing_predict_does_not_load_bundle():
    code = "import predict; assert predict._BUNDLE_CACHE == {}, predict._BUNDLE_CACHE; print('empty')"
    out = subprocess.run([sys.executable, "-c", code], cwd=CODE_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "empty"


def test_run_and_data_resolve_the_same_folder():
    resolve_pack_or_skip()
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
    resolve_pack_or_skip()
    worst = gate1_differences()
    assert worst["n_skus"] == 150 and worst["n_weeks"] == 150 * 8
    for key in ("p10", "p50", "p90", "buy"):
        assert worst[key] <= GATE1_TOL, (key, worst[key])


def test_predict_one_drivers_are_real_and_match_explanations():
    pack_dir = resolve_pack_or_skip()
    new_skus = pd.read_csv(pack_dir / "new_skus.csv").head(3)
    expl = pd.read_csv(CODE_ROOT / "explanations.csv", dtype={"sku_id": str}).set_index("sku_id")
    for record in new_skus.to_dict("records"):
        drivers = predict.predict_one(record)["drivers"]
        assert len(drivers) == 5
        assert not any(d["label"].lower().startswith("placeholder") for d in drivers)
        row = expl.loc[record["sku_id"]]
        for i, driver in enumerate(drivers, start=1):
            assert driver["feature"] == row[f"driver_{i}_name"]
            assert abs(driver["units"] - float(row[f"driver_{i}_units"])) <= 1e-6


# ---------------------------------------------------------------------------
# holiday_units from holiday_effects average lifts (monkeypatched: no pack needed for the lifts)
# ---------------------------------------------------------------------------
LIFTS_OVERALL = {"diwali_week_flag": 1.30, "festive_sale_flag": 1.20, "wedding_season_flag": 1.10,
                 "eoss_sale_flag": 0.90, "has_national_holiday": 1.05}
FLAG_LABELS = {"diwali_week_flag": "Diwali", "festive_sale_flag": "Festive sale",
               "wedding_season_flag": "Wedding season", "eoss_sale_flag": "End-of-season sale",
               "has_national_holiday": "National holiday"}
LIFTS_KURTAS = {"festive_sale_flag": 1.50, "wedding_season_flag": 1.15, "eoss_sale_flag": 0.80,
                "has_national_holiday": float("nan")}  # no kurtas row for diwali_week_flag
# Weeks of PRODUCT (launch 2026-07-06): week 1 Diwali only, week 2 festive + wedding,
# week 3 end-of-season sale (lift < 1), week 4 national holiday (kurtas lift is NaN), week 5
# festive sale with no calendar name, week 6 Diwali + festive sale, week 7 festive + wedding with
# the festive name already in the calendar, week 8 none.
FAKE_WEEK_FLAGS = {
    "2026-07-06": ({"diwali_week_flag": 1}, ["Diwali"]),
    "2026-07-13": ({"festive_sale_flag": 1, "wedding_season_flag": 1}, ["Festive Sale"]),
    "2026-07-20": ({"eoss_sale_flag": 1}, []),
    "2026-07-27": ({"has_national_holiday": 1}, ["Test Day"]),
    "2026-08-03": ({"festive_sale_flag": 1}, []),
    "2026-08-10": ({"diwali_week_flag": 1, "festive_sale_flag": 1}, ["Diwali"]),
    "2026-08-17": ({"festive_sale_flag": 1, "wedding_season_flag": 1}, ["Festive sale"]),
}


@pytest.fixture
def fake_holidays(monkeypatch):
    """Replace holiday_effects' calendar and lift functions; count lift_table() calls."""
    import holiday_effects

    calls = {"lift_table": 0, "lift_by_subcategory": 0}
    flag_names = tuple(LIFTS_OVERALL)

    def week_flags(week_start):
        on, names = FAKE_WEEK_FLAGS.get(str(pd.Timestamp(week_start).date()), ({}, []))
        return {"flags": {f: int(on.get(f, 0)) for f in flag_names}, "holidays": list(names)}

    def lift_table():
        calls["lift_table"] += 1
        return pd.DataFrame({"flag": list(LIFTS_OVERALL), "label": [FLAG_LABELS[f] for f in LIFTS_OVERALL],
                             "lift": list(LIFTS_OVERALL.values())})

    def lift_by_subcategory(flag):
        calls["lift_by_subcategory"] += 1
        rows = [("t_shirts", 2.0)] + ([("kurtas", LIFTS_KURTAS[flag])] if flag in LIFTS_KURTAS else [])
        return pd.DataFrame(rows, columns=["sub_category", "lift"])

    monkeypatch.setattr(holiday_effects, "week_flags", week_flags)
    monkeypatch.setattr(holiday_effects, "lift_table", lift_table)
    monkeypatch.setattr(holiday_effects, "lift_by_subcategory", lift_by_subcategory)
    monkeypatch.setattr(predict, "_LIFT_CACHE", {})
    return calls


def test_holiday_units_uses_subcategory_lift_else_overall(fake_holidays):
    # festive_sale_flag has a kurtas lift (1.50); diwali_week_flag does not, so overall 1.30
    assert predict._holiday_units(400.0, {"festive_sale_flag": 1}, "kurtas") == round(400.0 * 0.50, 1)
    assert predict._holiday_units(400.0, {"diwali_week_flag": 1}, "kurtas") == round(400.0 * 0.30, 1)
    # a NaN sub-category lift falls back to the overall lift
    assert predict._holiday_units(333.3, {"has_national_holiday": 1}, "kurtas") == round(333.3 * 0.05, 1)
    assert predict._holiday_units(400.0, {"festive_sale_flag": 0}, "kurtas") == 0.0


def test_holiday_units_takes_the_largest_lift_not_the_product(fake_holidays):
    out = predict._holiday_units(400.0, {"festive_sale_flag": 1, "wedding_season_flag": 1}, "kurtas")
    assert out == round(400.0 * (1.50 - 1.0), 1)
    assert out != round(400.0 * (1.50 * 1.15 - 1.0), 1)


def test_holiday_units_is_zero_for_a_lift_below_one(fake_holidays):
    assert predict._holiday_units(400.0, {"eoss_sale_flag": 1}, "kurtas") == 0.0


def test_holiday_units_is_zero_when_lifts_are_unavailable(fake_holidays, monkeypatch):
    import holiday_effects

    monkeypatch.setattr(holiday_effects, "lift_table", lambda: (_ for _ in ()).throw(FileNotFoundError("no pack")))
    assert predict._holiday_units(400.0, {"diwali_week_flag": 1}, "kurtas") == 0.0
    monkeypatch.setitem(sys.modules, "holiday_effects", None)  # import holiday_effects -> ImportError
    monkeypatch.setattr(predict, "_LIFT_CACHE", {})
    assert predict._holiday_units(400.0, {"diwali_week_flag": 1}, "kurtas") == 0.0


def test_predict_one_holiday_units_from_average_lift(fake_holidays):
    resolve_pack_or_skip()
    result = predict.predict_one(PRODUCT)
    weeks = result["weeks"]
    assert result["holiday_source"] == "average lift"
    assert weeks[0]["holidays"] == ["Diwali"]
    assert weeks[0]["holiday_units"] == round(weeks[0]["p50"] * (1.30 - 1.0), 1)  # overall lift
    assert weeks[1]["holiday_units"] == round(weeks[1]["p50"] * (1.50 - 1.0), 1)  # largest, kurtas
    assert weeks[2]["holiday_units"] == 0.0  # lift < 1
    assert weeks[3]["holiday_units"] == round(weeks[3]["p50"] * (1.05 - 1.0), 1)  # NaN sub lift -> overall
    assert weeks[7]["holiday_units"] == 0.0 and weeks[7]["holidays"] == []


def test_predict_one_survives_lift_table_raising(fake_holidays, monkeypatch):
    resolve_pack_or_skip()
    import holiday_effects

    def broken():
        raise ValueError("bad calendar")

    monkeypatch.setattr(holiday_effects, "lift_table", broken)
    result = predict.predict_one(PRODUCT)
    _assert_contract_shape(result)
    assert all(w["holiday_units"] == 0.0 for w in result["weeks"])
    assert result["weeks"][0]["holidays"] == ["Diwali"]  # names still come from week_flags


def test_holiday_units_do_not_change_the_forecast(fake_holidays, monkeypatch):
    resolve_pack_or_skip()
    with_effect = predict.predict_one(PRODUCT)
    assert any(w["holiday_units"] > 0 for w in with_effect["weeks"])
    import holiday_effects

    monkeypatch.setattr(holiday_effects, "lift_table", lambda: (_ for _ in ()).throw(RuntimeError("off")))
    monkeypatch.setattr(predict, "_LIFT_CACHE", {})
    without = predict.predict_one(PRODUCT)
    assert all(w["holiday_units"] == 0.0 for w in without["weeks"])
    for a, b in zip(with_effect["weeks"], without["weeks"]):
        assert (a["p10"], a["p50"], a["p90"]) == (b["p10"], b["p50"], b["p90"])
    assert with_effect["total"] == without["total"]
    assert with_effect["buy"] == without["buy"]


def test_lift_table_is_loaded_once_across_predict_one_calls(fake_holidays):
    resolve_pack_or_skip()
    predict.predict_one(PRODUCT)
    predict.predict_one({**PRODUCT, "launch_date": "2026-07-13", "launch_month": 7})
    assert fake_holidays["lift_table"] == 1
    assert fake_holidays["lift_by_subcategory"] <= len(LIFTS_OVERALL)  # each flag at most once


# ---------------------------------------------------------------------------
# Holiday weeks are labelled by flag when the calendar has no name for them
# ---------------------------------------------------------------------------
def test_holiday_effect_labels_flags_with_a_lift_above_one(fake_holidays):
    assert predict._holiday_effect(400.0, {"festive_sale_flag": 1}, "kurtas") == (200.0, ["Festive sale"])
    units, labels = predict._holiday_effect(400.0, {"diwali_week_flag": 1, "festive_sale_flag": 1}, "kurtas")
    assert units == 200.0 and labels == ["Diwali", "Festive sale"]
    assert predict._holiday_effect(400.0, {"eoss_sale_flag": 1}, "kurtas") == (0.0, [])  # lift < 1
    assert predict._holiday_effect(400.0, {}, "kurtas") == (0.0, [])


def test_week_holiday_names_keeps_calendar_names_first_and_never_duplicates():
    assert predict._week_holiday_names([], ["Festive sale"]) == ["Festive sale"]
    assert predict._week_holiday_names(["Diwali"], ["Diwali", "Festive sale"]) == ["Diwali", "Festive sale"]
    assert predict._week_holiday_names(["Festive Sale"], ["Festive sale"]) == ["Festive Sale"]
    assert predict._week_holiday_names(["Diwali (Deepavali)", "Bhai Dooj"], ["Diwali"]) == [
        "Diwali (Deepavali)", "Bhai Dooj",
    ]
    assert predict._week_holiday_names(["Test Day"], []) == ["Test Day"]


def test_week_holiday_names_skips_national_holiday_label_for_a_named_week():
    assert predict._week_holiday_names(["Gandhi Jayanti"], ["National holiday"]) == ["Gandhi Jayanti"]
    assert predict._week_holiday_names([], ["National holiday"]) == ["National holiday"]
    assert predict._week_holiday_names(["Diwali"], ["Diwali", "Festive sale"]) == ["Diwali", "Festive sale"]


def test_predict_one_labels_holiday_weeks_by_flag(fake_holidays):
    resolve_pack_or_skip()
    weeks = predict.predict_one(PRODUCT)["weeks"]
    holidays = [w["holidays"] for w in weeks]
    assert holidays[4] == ["Festive sale"]  # festive sale only, no calendar name
    assert holidays[5] == ["Diwali", "Festive sale"]  # Diwali not added twice
    assert holidays[2] == [] and weeks[2]["holiday_units"] == 0.0  # only a lift < 1: no label
    assert holidays[6] == ["Festive sale", "Wedding season"]  # calendar name kept, no duplicate
    assert holidays[1] == ["Festive Sale", "Wedding season"]
    assert holidays[3] == ["Test Day"]  # a named week is the national holiday: no extra label
    assert holidays[0] == ["Diwali"]
    for names in holidays:
        assert len(names) == len({n.lower() for n in names})


def test_predict_one_keeps_calendar_names_when_lift_table_fails(fake_holidays, monkeypatch):
    resolve_pack_or_skip()
    import holiday_effects

    monkeypatch.setattr(holiday_effects, "lift_table", lambda: (_ for _ in ()).throw(OSError("no lifts")))
    weeks = predict.predict_one(PRODUCT)["weeks"]
    expected = [FAKE_WEEK_FLAGS.get(w["week_start"], ({}, []))[1] for w in weeks]
    assert [w["holidays"] for w in weeks] == expected
