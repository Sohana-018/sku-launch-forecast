"""explain.driver_units and explain.explain_text follow CONTRACTS.md 9.2 (Phase 0 stubs)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import explain  # noqa: E402


def test_driver_units_returns_feature_label_units_dataframe_sorted_by_abs_units():
    out = explain.driver_units(bundle=None, feature_rows=None)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["feature", "label", "units"]
    assert len(out) > 0
    assert out["feature"].map(type).eq(str).all() and out["label"].map(type).eq(str).all()
    assert pd.api.types.is_float_dtype(out["units"])
    assert out["units"].abs().is_monotonic_decreasing


def test_explain_text_returns_contract_keys_with_two_to_three_reasons():
    out = explain.explain_text({})
    assert set(out) == {"headline", "range", "reasons", "confidence", "buy", "holiday"}
    assert isinstance(out["reasons"], list) and 2 <= len(out["reasons"]) <= 3
    assert all(isinstance(r, str) and r for r in out["reasons"])
    for key in ("headline", "range", "confidence", "buy", "holiday"):
        assert isinstance(out[key], str)
