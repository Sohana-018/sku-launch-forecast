import numpy as np
import pandas as pd

import sys
from pathlib import Path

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