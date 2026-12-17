"""Streamlit AppTest and reconciliation checks for FULL_CODE/app.py."""

from __future__ import annotations

from pathlib import Path
import sys
import tomllib

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_mod  # noqa: E402


def test_streamlit_config_uses_minimal_toolbar():
    cfg_path = ROOT / ".streamlit" / "config.toml"
    assert cfg_path.is_file()
    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed.get("client", {}).get("toolbarMode") == "minimal"


def test_app_renders_cleanly_without_pack_data_or_rupee_signs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    monkeypatch.setenv("R4_DATA", str(empty_data))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.error

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Forecasted SKUs"] == "150"
    assert metric_map["Expected demand (units)"] == "336,155"
    assert metric_map["Recommended buy (units)"] == "414,799"
    assert metric_map["Low-Confidence SKUs"] == "33"
    assert metric_map["Model WAPE"] == "0.4104"
    assert metric_map["Model Coverage"] == "78.86%"
    assert metric_map["Primary Score"] == "0.6747"
    # Without dev_truth.csv, money/cost metrics are left out cleanly
    assert "Baseline Cost" not in metric_map
    assert "Our Model Cost" not in metric_map

    # Top-10 table must stay wired to least_confident_10.csv
    lc_expected = pd.read_csv(ROOT / "least_confident_10.csv", dtype={"sku_id": str})
    top10_rendered = at.dataframe[0].value
    assert list(top10_rendered["sku_id"]) == list(lc_expected["sku_id"])

    # Enforce cleaned wording across all rendered widgets
    all_text = [
        *(str(x.value) for x in at.title),
        *(str(x.value) for x in at.subheader),
        *(str(x.value) for x in at.metric),
        *(str(x.value) for x in at.markdown),
        *(str(x.value) for x in at.caption),
        *(str(x.value) for x in at.info),
    ]
    joined = "\n".join(all_text)
    assert "₹" not in joined
    assert "Mode: FINAL" not in joined
    assert "Unsure Score" not in joined
    assert "📊" not in joined
    assert "Stockout cost = 200" in joined
    assert "Leftover cost = 80" in joined
    assert "Uncertainty" in joined

    # Interactive override button records an override row
    at.button[0].click().run()
    assert not at.exception
    assert any("Override saved" in s.value for s in at.success)


def test_reconcile_dev_costs_requires_matching_skus():
    base = pd.read_csv(ROOT / "artifacts" / "baseline" / "R4_dev_predictions.csv", dtype={"sku_id": str})
    model = pd.read_csv(ROOT / "artifacts" / "R4_dev_predictions.csv", dtype={"sku_id": str})
    truth = pd.DataFrame(
        {
            "sku_id": base["sku_id"],
            "week_number": base["week_number"],
            "actual_units": base["p50"].round().astype(float),
        }
    )

    ok = app_mod._reconcile_dev_costs(truth, base, model)
    assert ok["costs_reconciled"] is True
    assert ok["n_skus"] == 107

    # Dropping one SKU from truth must fail reconciliation so money is omitted
    first_sku = truth["sku_id"].iloc[0]
    mismatched_truth = truth[truth["sku_id"] != first_sku].copy()
    bad = app_mod._reconcile_dev_costs(mismatched_truth, base, model)
    assert bad["costs_reconciled"] is False


def test_app_falls_back_when_model_bundle_raises_typeerror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    live_dir = tmp_path / "live_data"
    live_dir.mkdir()
    sub_df = pd.read_csv(ROOT.parent / "submission" / "R4_predictions.csv", dtype={"sku_id": str})
    first_sku = sub_df["sku_id"].iloc[0]
    pd.DataFrame(
        [
            {
                "sku_id": first_sku,
                "sku_name": "Sample SKU",
                "category": "apparel",
                "sub_category": "kurtas",
                "colour": "Blue",
                "material": "Cotton",
                "price_inr": 999.0,
                "price_band": "mid",
                "brand_tier": "national_brand",
                "launch_date": "2026-07-06",
                "launch_month": 7,
                "marketing_spend_flag": 1,
            }
        ]
    ).to_csv(live_dir / "new_skus.csv", index=False)

    monkeypatch.setenv("R4_DATA", str(live_dir))
    monkeypatch.setattr(
        app_mod.predict_mod,
        "load_model_bundle",
        lambda *a, **kw: (_ for _ in ()).throw(TypeError("__cinit__() takes exactly 3 positional arguments (4 given)")),
    )
    app_mod._try_load_model_bundle.clear()
    app_mod._run_live_data_or_fallback.clear()

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.error
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Forecasted SKUs"] == "150"
