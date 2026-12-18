import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import explain


def test_driver_units_calculation_and_sorting(monkeypatch):

    # Create 8 weeks of sample feature data
    feature_rows = pd.DataFrame({
        "analogue_blend": [0] * 8,
        "brand_tier": [0] * 8,
        "week": [0] * 8,
    })

    # Mock SHAP values for 8 weeks and 3 features
    shap_values = np.array([
        [1, -2, 1],
        [2, -2, 1],
        [3, -2, 1],
        [4, -2, 1],
        [5, -2, 1],
        [6, -2, 1],
        [7, -2, 1],
        [8, -2, 1],
    ])

    class FakeExplainer:
        def __init__(self, model):
            pass

        def shap_values(self, data):
            return shap_values

    monkeypatch.setattr(
        explain.shap,
        "TreeExplainer",
        FakeExplainer
    )

    bundle = {"models": {0.5: object()}}

    result = explain.driver_units(bundle, feature_rows)

    # Check output structure
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["feature", "label", "units"]

    # Check SHAP contributions: sum across 8 weeks × 0.5
    expected = {
        "analogue_blend": 18.0,
        "brand_tier": -8.0,
        "week": 4.0,
    }

    actual = dict(zip(result["feature"], result["units"]))

    assert actual == expected

    # Check descending absolute contribution order
    assert result["feature"].tolist() == [
        "analogue_blend",
        "brand_tier",
        "week",
    ]


# ---------------------------------------------------------------------------
# plain_label
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "feature, expected",
    [
        ("analogue_blend", "sales of the 5 most similar past products"),
        ("price_inr_scaled", "price compared with others in its sub-category"),
        ("launch_month_sin", "launch month"),
        ("launch_month_cos", "launch month"),
        ("marketing_spend_flag", "marketing campaign"),
        ("week_number", "week after launch"),
        ("brand_tier_private_label", "brand tier: private label"),
        ("sub_category_t_shirts", "sub-category: t-shirts"),
        ("sub_category_ethnic_footwear", "sub-category: ethnic footwear"),
        ("category_home_textiles", "category: home textiles"),
        ("price_band_premium", "price band: premium"),
        ("colour_Charcoal Grey", "colour: Charcoal Grey"),
        ("material_Cotton_Blend", "material: Cotton Blend"),
        ("some_new_column", "some new column"),
    ],
)
def test_plain_label(feature, expected):
    assert explain.plain_label(feature) == expected
    assert "_" not in explain.plain_label(feature)


def test_driver_units_labels_use_plain_label(monkeypatch):
    feature_rows = pd.DataFrame(np.zeros((8, 2)), columns=["analogue_blend", "colour_Black"])

    class FakeExplainer:
        def __init__(self, model):
            pass

        def shap_values(self, data):
            return np.ones((8, 2))

    monkeypatch.setattr(explain.shap, "TreeExplainer", FakeExplainer)
    out = explain.driver_units({"models": {0.5: object()}}, feature_rows)
    assert out["label"].tolist() == ["sales of the 5 most similar past products", "colour: Black"]


# ---------------------------------------------------------------------------
# explain_text
# ---------------------------------------------------------------------------
def _result(**overrides):
    weeks = [
        {"week": i, "week_start": f"2026-09-{21 + 7 * (i - 1):02d}" if i == 1 else "2026-10-05",
         "p10": 400.0, "p50": 1000.0, "p90": 2000.0, "holidays": [], "holiday_units": 0.0}
        for i in range(1, 9)
    ]
    result = {
        "product": {"sku_id": "NEW-0001", "category": "apparel", "sub_category": "kurtas",
                    "brand_tier": "national_brand", "colour": "Off White", "material": "Khadi"},
        "weeks": weeks,
        "total": {"p10": 4068.99, "p50": 8302.45, "p90": 16971.47},
        "buy": {"qty": 10244, "ratio": 1.2338, "low_conf": False},
        "neighbours": [],
        "confidence": {"score": 38.3, "level": "Medium",
                       "reasons": ["The 5 similar products sold between 905 and 2,776 units in 8 weeks",
                                   "The forecast range is wide: 619 to 3,055 units"]},
        "drivers": [
            {"feature": "analogue_blend", "label": "sales of the 5 most similar past products", "units": 2049.86},
            {"feature": "price_inr_scaled", "label": "price compared with others in its sub-category", "units": -83.8},
            {"feature": "sub_category_t_shirts", "label": "sub-category: t-shirts", "units": -24.2},
            {"feature": "colour_Black", "label": "colour: Black", "units": 0.4},
        ],
        "warnings": [],
        "holiday_source": "average lift",
    }
    result.update(overrides)
    return result


def _all_strings(out):
    return [out["headline"], out["range"], out["confidence"], out["buy"], out["holiday"], *out["reasons"]]


def _assert_clean(out):
    assert set(out) == {"headline", "range", "reasons", "confidence", "buy", "holiday"}
    assert isinstance(out["reasons"], list) and 2 <= len(out["reasons"]) <= 3
    assert all(isinstance(r, str) and r for r in out["reasons"])
    for text in _all_strings(out):
        assert isinstance(text, str)
        lowered = text.lower()
        assert "nan" not in lowered.split() and "nan." not in lowered and "nan," not in lowered
        assert "p50" not in lowered and "p10" not in lowered and "p90" not in lowered
        assert not re.search(r"\b(shap|ratio)\b", lowered)
        assert "_" not in text


def test_round_units_rule():
    assert explain.round_units(42) == 40 and explain.round_units(43) == 45
    assert explain.round_units(847) == 850 and explain.round_units(83.8) == 85
    assert explain.round_units(8302.45) == 8300 and explain.round_units(16971.47) == 16950
    assert explain.round_units(-312.5) == -310
    assert explain.format_units(10244) == "10,250"
    assert explain.round_units(float("nan")) == 0


def test_explain_text_full_result():
    out = explain.explain_text(_result())
    _assert_clean(out)
    assert out["headline"] == "Expect about 8,300 units in the first 8 weeks."
    assert out["range"] == "Sales will most likely land between 4,050 and 16,950 units (8 in 10 chance)."
    # sub_category_t_shirts is skipped (the product is a kurta); colour_Black (0.4 units) rounds to 0
    assert out["reasons"] == [
        "Similar past products sold well, which adds about 2,050 units.",
        "Its price compared with similar products takes away about 85 units.",
    ]
    assert out["confidence"].startswith("Confidence is Medium: the 5 similar products sold between 905")
    assert out["confidence"].endswith("619 to 3,055 units.")
    assert out["buy"].startswith("Buy about 10,250 units.")
    assert "running out" in out["buy"] and "leftover" in out["buy"]
    assert out["holiday"] == ""


def test_explain_text_low_confidence():
    out = explain.explain_text(_result(
        buy={"qty": 724, "ratio": 1.2349, "low_conf": True},
        confidence={"score": 68.2, "level": "Low", "reasons": ["Its closest past product is far away"]},
    ))
    _assert_clean(out)
    assert out["buy"] == ("Buy about 720 units. We added extra cover because this product "
                          "is unlike most past launches.")
    assert out["confidence"] == "Confidence is Low: its closest past product is far away."


def _holiday_result(holiday_units, source="average lift"):
    result = _result(holiday_source=source)
    result["weeks"][2] = {**result["weeks"][2], "holidays": ["Diwali"], "p50": 1000.0, "holiday_units": holiday_units}
    result["weeks"][5] = {**result["weeks"][5], "holidays": ["Christmas"], "holiday_units": 100.0}
    return result


def test_explain_text_holiday_week_names_the_biggest_holiday_week():
    out = explain.explain_text(_holiday_result(280.0))
    _assert_clean(out)
    assert out["holiday"] == ("Week 3 is Diwali week: about 28% more sales expected "
                              "(based on past average holiday lift).")


def test_explain_text_holiday_biggest_week_wins_over_an_earlier_small_one():
    # week 3 (Diwali) adds 50 units, week 6 (Christmas) adds 100: week 6 is described
    out = explain.explain_text(_holiday_result(50.0))
    _assert_clean(out)
    assert out["holiday"] == ("Week 6 is Christmas week: about 10% more sales expected "
                              "(based on past average holiday lift).")


def test_explain_text_holiday_ties_go_to_the_earlier_week():
    out = explain.explain_text(_holiday_result(100.0))
    assert out["holiday"].startswith("Week 3 is Diwali week: about 10% more sales expected")


def test_explain_text_holiday_without_units_uses_the_first_named_week():
    result = _holiday_result(0.0)
    result["weeks"][5] = {**result["weeks"][5], "holiday_units": 0.0}
    assert explain.explain_text(result)["holiday"] == "Week 3 is Diwali week."


@pytest.mark.parametrize("holiday_units", [250.0, 250.4, 249.6])
def test_explain_text_holiday_25_percent_lift_gets_the_lift_label(holiday_units):
    out = explain.explain_text(_holiday_result(holiday_units))
    _assert_clean(out)
    assert out["holiday"] == ("Week 3 is Diwali week: about 25% more sales expected "
                              "(based on past average holiday lift).")


def test_explain_text_holiday_lift_label_only_for_average_lift_source():
    assert explain.explain_text(_holiday_result(251.0))["holiday"].endswith("(based on past average holiday lift).")
    assert explain.explain_text(_holiday_result(280.0, source="model"))["holiday"] == (
        "Week 3 is Diwali week: about 28% more sales expected."
    )


def test_explain_text_fills_reasons_when_drivers_are_missing_or_tiny():
    for drivers in (None, [], [{"feature": "colour_Black", "units": 0.2}], [{"units": float("nan")}]):
        out = explain.explain_text(_result(drivers=drivers))
        _assert_clean(out)
        assert len(out["reasons"]) == 2


def test_explain_text_empty_and_junk_inputs_never_raise():
    for bad in ({}, None, {"total": {"p50": float("nan")}}, {"weeks": [None, {"holidays": None}]},
                {"buy": "x", "confidence": None, "drivers": "y"}):
        out = explain.explain_text(bad)
        _assert_clean(out)
    assert math.isfinite(explain.round_units(1e9))


# ---------------------------------------------------------------------------
# One-hot drivers the product does not have are skipped; price wording is neutral
# ---------------------------------------------------------------------------
ONE_HOT_DRIVERS = [
    {"feature": "brand_tier_private_label", "units": -900.0},
    {"feature": "sub_category_t_shirts", "units": 800.0},
    {"feature": "category_footwear", "units": 700.0},
    {"feature": "price_band_premium", "units": -600.0},
    {"feature": "colour_Black", "units": 500.0},
    {"feature": "material_Denim", "units": -400.0},
]


def _all_reason_text(out):
    return " ".join(out["reasons"])


def test_unowned_one_hot_drivers_are_skipped_and_the_next_driver_is_used():
    drivers = [*ONE_HOT_DRIVERS, {"feature": "marketing_spend_flag", "units": 120.0},
               {"feature": "launch_month_cos", "units": -60.0}, {"feature": "week_number", "units": 30.0}]
    out = explain.explain_text(_result(drivers=drivers))  # a national-brand off-white khadi kurta
    _assert_clean(out)
    assert out["reasons"] == [
        "Its marketing plan adds about 120 units.",
        "Its launch month takes away about 60 units.",
        "The usual week-by-week sales pattern after launch adds about 30 units.",
    ]
    assert "Not being" not in _all_reason_text(out)


def test_owned_one_hot_drivers_are_described():
    product = {"category": "apparel", "sub_category": "t_shirts", "brand_tier": "private_label",
               "price_band": "premium", "colour": "Black", "material": "Denim"}
    out = explain.explain_text(_result(product=product, drivers=ONE_HOT_DRIVERS))
    _assert_clean(out)
    assert out["reasons"] == [
        "Being private label takes away about 900 units.",
        "Being in t-shirts adds about 800 units.",
        "Being in the premium price band takes away about 600 units.",
    ]  # category_footwear is skipped: the product is apparel


def test_one_hot_drivers_are_skipped_without_product_attributes_and_fallbacks_fill_in():
    for product in (None, {}, {"sku_id": "NEW-0001"}, {"sub_category": "", "brand_tier": None}):
        out = explain.explain_text(_result(product=product, drivers=ONE_HOT_DRIVERS))
        _assert_clean(out)
        assert out["reasons"] == list(explain._FALLBACK_REASONS)
        assert "Not being" not in _all_reason_text(out)
    out = explain.explain_text(_result(product={}, drivers=[*ONE_HOT_DRIVERS, {"feature": "analogue_blend", "units": -40.0}]))
    assert out["reasons"] == [
        "Similar past products sold slowly, which takes away about 40 units.",
        explain._FALLBACK_REASONS[0],
    ]


@pytest.mark.parametrize("units, verb", [(83.8, "adds"), (-83.8, "takes away")])
def test_price_reason_is_neutral(units, verb):
    out = explain.explain_text(_result(drivers=[{"feature": "price_inr_scaled", "units": units}]))
    assert out["reasons"][0] == f"Its price compared with similar products {verb} about 85 units."
    assert "high" not in out["reasons"][0] and "attractive" not in out["reasons"][0]
