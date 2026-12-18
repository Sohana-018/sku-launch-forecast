"""explain.driver_units and explain.explain_text follow CONTRACTS.md 9.2."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import explain  # noqa: E402


def test_driver_units_returns_feature_label_units_dataframe_sorted_by_abs_units(monkeypatch):
    columns = ["analogue_blend", "price_inr_scaled", "brand_tier_private_label", "colour_Black", "week_number"]
    feature_rows = pd.DataFrame(np.zeros((8, len(columns))), columns=columns)
    # 8 weeks x 5 features; summed and halved: 40, -12, 6, 0.5, -2
    shap_values = np.tile(np.array([10.0, -3.0, 1.5, 0.125, -0.5]), (8, 1))

    class FakeExplainer:
        def __init__(self, model):
            pass

        def shap_values(self, data):
            return shap_values

    monkeypatch.setattr(explain.shap, "TreeExplainer", FakeExplainer)
    out = explain.driver_units({"models": {0.5: object()}}, feature_rows)

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["feature", "label", "units"]
    assert len(out) == len(columns)
    assert out["feature"].map(type).eq(str).all() and out["label"].map(type).eq(str).all()
    assert pd.api.types.is_float_dtype(out["units"])
    assert out["units"].abs().is_monotonic_decreasing
    assert out["feature"].tolist() == [
        "analogue_blend", "price_inr_scaled", "brand_tier_private_label", "week_number", "colour_Black",
    ]


def test_explain_text_returns_contract_keys_with_two_to_three_reasons():
    out = explain.explain_text({})
    assert set(out) == {"headline", "range", "reasons", "confidence", "buy", "holiday"}
    assert isinstance(out["reasons"], list) and 2 <= len(out["reasons"]) <= 3
    assert all(isinstance(r, str) and r for r in out["reasons"])
    for key in ("headline", "range", "confidence", "buy", "holiday"):
        assert isinstance(out[key], str)
