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


FORBIDDEN_VISIBLE = ("_total", "p50", "ratio_used")
TABS = ["Overview", "Product details", "Buy plan", "New product", "Holiday impact"]


def _visible_text(at: AppTest) -> list[str]:
    """Every piece of text a user can read: headings, text, captions, notices, metric labels and
    values, tab labels and widget labels (the injected CSS block is not visible)."""
    texts = [
        *(str(x.value) for x in at.title),
        *(str(x.value) for x in at.header),
        *(str(x.value) for x in at.subheader),
        *(str(x.value) for x in at.markdown if not str(x.value).lstrip().startswith("<style>")),
        *(str(x.value) for x in at.caption),
        *(str(x.value) for x in at.info),
        *(str(x.value) for x in at.success),
        *(str(m.label) for m in at.metric),
        *(str(m.value) for m in at.metric),
        *(str(t.label) for t in at.tabs),
    ]
    for widgets in (at.selectbox, at.radio, at.toggle, at.button, at.number_input):
        texts.extend(str(w.label) for w in widgets)
    return texts


def test_app_renders_cleanly_without_pack_data_or_rupee_signs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    monkeypatch.setenv("R4_DATA", str(empty_data))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.error

    # Exactly five tabs, in order
    assert [t.label for t in at.tabs] == TABS

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Products forecast"] == "150"
    assert metric_map["Expected 8-week units"] == "336,155"
    assert metric_map["Recommended buy"] == "414,799"
    assert metric_map["Products needing a closer look"] == "33"
    assert metric_map["Forecast error (lower is better)"] == "0.4104"
    assert metric_map["Sales inside our range"] == "78.86%"
    assert metric_map["Competition score (higher is better)"] == "0.6747"
    # Without dev_truth.csv, money/cost metrics are left out cleanly
    assert "Baseline Cost" not in metric_map
    assert "Our Model Cost" not in metric_map

    # Top-10 table must stay wired to least_confident_10.csv
    lc_expected = pd.read_csv(ROOT / "least_confident_10.csv", dtype={"sku_id": str})
    top10_rendered = at.dataframe[0].value
    assert list(top10_rendered["sku_id"]) == list(lc_expected["sku_id"])

    # Product details opens with the plain statements from explain_text()
    statements = [str(x.value) for x in at.markdown]
    assert any(s.startswith("Expect about ") and s.endswith(" units in the first 8 weeks.") for s in statements)
    assert any(s.startswith("Buy about ") for s in statements)
    assert [t.label for t in at.toggle][0] == "Show details" and at.toggle[0].value is False

    # Enforce cleaned wording across everything a user can read
    visible = _visible_text(at)
    joined = "\n".join(visible)
    assert "₹" not in joined
    assert "Mode: FINAL" not in joined
    assert "Unsure Score" not in joined
    assert "📊" not in joined
    assert "Stockout cost = 200" in joined
    assert "Leftover cost = 80" in joined
    assert "Cost weights are set in the sidebar." in joined
    assert "If a filter leaves no products, clear it here." in joined
    assert "**Filters**" in joined
    assert "**Product**" in joined
    assert "**Costs**" in joined
    assert "By category (0 categories)" in joined
    assert "need a closer look" in joined
    for text in visible:
        for forbidden in FORBIDDEN_VISIBLE:
            assert forbidden not in text, (forbidden, text)

    # Filtering by Show="Needs a closer look" updates headline & table cleanly even without new_skus.csv
    at.sidebar.radio[0].set_value("Needs a closer look").run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Products forecast"] == "33"
    assert len(at.dataframe[1].value) == 33
    at.sidebar.radio[0].set_value("All products").run()

    # The details toggle opens the technical breakdown without errors
    at.toggle[0].set_value(True).run()
    assert not at.exception and not at.error
    assert any("How the expected units add up" in str(x.value) for x in at.markdown)
    for text in _visible_text(at):
        for forbidden in FORBIDDEN_VISIBLE:
            assert forbidden not in text, (forbidden, text)

    # Interactive override button records an override row
    assert at.button[0].label == "Save quantity override"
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
    assert metric_map["Products forecast"] == "150"


def test_sidebar_filters_are_authoritative_with_pack(monkeypatch: pytest.MonkeyPatch):
    from tests.pack_guard import resolve_pack_or_skip

    pack_dir = resolve_pack_or_skip()
    monkeypatch.setenv("R4_DATA", str(pack_dir))
    app_mod._try_load_model_bundle.clear()
    app_mod._run_live_data_or_fallback.clear()

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.error

    # Category + Show live solely in the sidebar (none in Overview, Product details, or Buy plan)
    assert [s.label for s in at.sidebar.selectbox] == ["Category", "Find a product (type to search)"]
    assert [r.label for r in at.sidebar.radio] == ["Show"]
    for tab in at.tabs[:3]:
        assert not tab.selectbox
        assert not tab.radio
    assert any("If a filter leaves no products, clear it here." in str(c.value) for c in at.sidebar.caption)
    for tab in at.tabs:
        assert not any("If a filter leaves no products, clear it here." in str(c.value) for c in tab.caption)

    # Category filter applied
    cat_options = [o for o in at.sidebar.selectbox[0].options if o != "All"]
    assert len(cat_options) >= 2
    first_cat = cat_options[0]
    at.sidebar.selectbox[0].set_value(first_cat).run()
    assert not at.exception
    cat_table = at.dataframe[1].value
    assert (cat_table["category"].astype(str).str.strip().str.lower() == first_cat.lower()).all()
    assert {m.label: m.value for m in at.metric}["Products forecast"] == str(len(cat_table))
    assert any("By category (1 category)" in str(s.value) for s in at.subheader)

    # Clear category and apply Needs a closer look
    at.sidebar.selectbox[0].set_value("All").run()
    at.sidebar.radio[0].set_value("Needs a closer look").run()
    assert not at.exception
    low_table = at.dataframe[1].value
    n_low_cats = int(low_table["category"].nunique())
    assert {m.label: m.value for m in at.metric}["Products forecast"] == str(len(low_table))
    assert any(f"By category ({n_low_cats} " in str(s.value) for s in at.subheader)
