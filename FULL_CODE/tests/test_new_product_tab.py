"""Tests for FULL_CODE/ui_new_product.py form helpers, launch-window Mondays, and AppTest rendering."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import catalog  # noqa: E402
import ui_new_product  # noqa: E402
from tests.pack_guard import resolve_pack_or_skip  # noqa: E402


def _base_form() -> dict:
    return {
        "sku_name": "Breeze Linen Kurta",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Navy Blue",
        "custom_colour": "",
        "material": "Cotton",
        "custom_material": "",
        "price_inr": 1299,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_date": dt.date(2026, 8, 3),
        "marketing_support": True,
    }


def test_build_product_standard_and_custom_other_values():
    resolve_pack_or_skip()
    prod = ui_new_product.build_product(_base_form())
    assert prod == {
        "sku_id": "NEW-0001",
        "sku_name": "Breeze Linen Kurta",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Navy Blue",
        "material": "Cotton",
        "price_inr": 1299,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_date": "2026-08-03",
        "launch_month": 8,
        "marketing_spend_flag": 1,
    }

    custom_form = {
        **_base_form(),
        "sku_name": "",
        "colour": ui_new_product.OTHER_OPTION,
        "custom_colour": "  Teal ",
        "material": ui_new_product.OTHER_OPTION,
        "custom_material": " Tencel Lyocell ",
        "price_band": "",
        "marketing_support": False,
    }
    custom_prod = ui_new_product.build_product(custom_form)
    assert "sku_name" not in custom_prod
    assert custom_prod["colour"] == "Teal"
    assert custom_prod["material"] == "Tencel Lyocell"
    assert custom_prod["price_band"] == catalog.price_band_for("kurtas", 1299)
    assert custom_prod["marketing_spend_flag"] == 0


def test_build_product_validation_errors():
    with pytest.raises(ValueError, match="Monday"):
        ui_new_product.build_product({**_base_form(), "launch_date": dt.date(2026, 8, 4)})

    with pytest.raises(ValueError, match="custom colour"):
        ui_new_product.build_product(
            {**_base_form(), "colour": ui_new_product.OTHER_OPTION, "custom_colour": "   "}
        )

    with pytest.raises(ValueError, match="custom material"):
        ui_new_product.build_product(
            {**_base_form(), "material": ui_new_product.OTHER_OPTION, "custom_material": ""}
        )

    with pytest.raises(ValueError, match="positive"):
        ui_new_product.build_product({**_base_form(), "price_inr": 0})


def test_allowed_mondays_filters_strictly_to_window_mondays():
    resolve_pack_or_skip()
    # Window starting on Wednesday 2026-07-01 and ending Tuesday 2026-07-21
    got = ui_new_product.allowed_mondays(dt.date(2026, 7, 1), dt.date(2026, 7, 21))
    assert got == [dt.date(2026, 7, 6), dt.date(2026, 7, 13), dt.date(2026, 7, 20)]
    assert all(d.weekday() == 0 for d in got)

    assert ui_new_product.allowed_mondays(dt.date(2026, 7, 10), dt.date(2026, 7, 1)) == []

    first_monday, last_monday = catalog.launch_window()
    pack_mondays = ui_new_product.allowed_mondays(first_monday, last_monday)
    assert pack_mondays
    assert all(d.weekday() == 0 and first_monday <= d <= last_monday for d in pack_mondays)


def test_similarity_labels_use_tertiles_or_fixed_thresholds():
    assert ui_new_product._similarity_labels([0.2, 0.4, 0.6, 0.8, 1.0]) == [
        "Very close", "Very close", "Close", "Loose", "Loose",
    ]
    assert ui_new_product._similarity_labels([0.3] * 5) == ["Very close"] * 5
    assert ui_new_product._similarity_labels([0.7] * 5) == ["Close"] * 5
    assert ui_new_product._similarity_labels([1.2] * 5) == ["Loose"] * 5


def _visible_text(at: AppTest) -> list[str]:
    texts = [
        *(str(x.value) for x in at.markdown),
        *(str(x.value) for x in at.caption),
        *(str(x.value) for x in at.warning),
        *(str(x.value) for x in at.info),
        *(str(m.label) for m in at.metric),
        *(str(m.value) for m in at.metric),
    ]
    for frame in at.dataframe:
        texts.extend(str(c) for c in frame.value.columns)
        texts.extend(str(v) for v in frame.value.astype(str).to_numpy().ravel())
    return texts


def test_new_product_submit_shows_statements_and_weekly_chart():
    resolve_pack_or_skip()
    script = "import ui_new_product\nui_new_product.render_new_product_tab()\n"
    at = AppTest.from_string(script, default_timeout=180).run()
    at.button(key="new_prod_submit").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    texts = _visible_text(at)
    assert any("What to expect" in t for t in texts)
    assert any(t.startswith("Expect about") for t in texts)
    assert at.get("vega_lite_chart")  # week-by-week chart
    assert not [t for t in texts if "p50" in t.lower()]
    assert not [t for t in texts if "Distance" in t]
    headers = [str(c) for frame in at.dataframe for c in frame.value.columns]
    assert headers and not [h for h in headers if "_" in h]


def test_new_product_tab_renders_and_handles_submit_and_value_error(monkeypatch: pytest.MonkeyPatch):
    resolve_pack_or_skip()
    import predict

    script = "import ui_new_product\nui_new_product.render_new_product_tab()\n"
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert not at.error

    # Verify plain-English labels (no raw column names shown in widgets)
    labels = [
        *[sb.label for sb in at.selectbox],
        *[ni.label for ni in at.number_input],
        *[ti.label for ti in at.text_input],
        *[tg.label for tg in at.toggle],
    ]
    assert "Category" in labels
    assert "Sub-category" in labels
    assert "Brand tier" in labels
    assert "Colour" in labels
    assert "Material" in labels
    assert "Launch Monday" in labels
    assert "Marketing support" in labels
    joined_labels = " | ".join(labels)
    for raw_name in ("sub_category", "price_inr", "price_band", "brand_tier", "marketing_spend_flag", "launch_date"):
        assert raw_name not in joined_labels

    # Mock predict_one to test Phase 1 results view cleanly without sklearn 1.10 bundle mismatch
    fake_result = {
        "product": ui_new_product.build_product(_base_form()),
        "weeks": [],
        "total": {"p10": 800.0, "p50": 1200.0, "p90": 1650.0},
        "buy": {"qty": 1480, "ratio": 1.233, "low_conf": False},
        "neighbours": [
            {"sku_id": f"HIST-00{i}", "sku_name": f"Kurta {i}", "distance": 0.2 * i, "units_8wk": 1000.0 + 50 * i}
            for i in range(1, 6)
        ],
        "confidence": {"score": 25.0, "level": "High", "reasons": ["Reason A", "Reason B"]},
        "drivers": [],
        "warnings": ["The colour 'Teal' has never been sold in history."],
        "holiday_source": "average lift",
    }
    monkeypatch.setattr(predict, "predict_one", lambda prod: fake_result)

    at.button(key="new_prod_submit").click().run()
    assert not at.exception
    assert not at.error
    assert any("Teal" in w.value for w in at.warning)
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Expected 8-week demand"] == "1,200 units"
    assert metric_map["Recommended buy"] == "1,480 units"
    assert len(at.dataframe) == 1
    assert list(at.dataframe[0].value.columns) == ["SKU", "Product", "Similarity", "8-week units"]
    assert list(at.dataframe[0].value["Similarity"]) == ["Very close", "Very close", "Close", "Loose", "Loose"]

    # ValueError from predict_one renders as a friendly error banner instead of traceback
    monkeypatch.setattr(predict, "predict_one", lambda prod: (_ for _ in ()).throw(ValueError("Missing launch Monday")))
    at.button(key="new_prod_submit").click().run()
    assert not at.exception
    assert any("Missing launch Monday" in e.value for e in at.error)

    # FileNotFoundError for missing model bundle names fit step without leaking a file path
    monkeypatch.setattr(
        predict,
        "predict_one",
        lambda prod: (_ for _ in ()).throw(
            FileNotFoundError(r"Required model artifact not found: C:\secret\artifacts\model_bundle.joblib.")
        ),
    )
    at.button(key="new_prod_submit").click().run()
    assert not at.exception
    assert len(at.error) == 1
    err_msg = at.error[0].value
    assert "not been fitted on this machine" in err_msg
    assert "run.py --mode final" in err_msg
    assert "C:" not in err_msg and "model_bundle.joblib" not in err_msg

    # KeyError from predict_one renders as a plain error banner instead of traceback
    monkeypatch.setattr(predict, "predict_one", lambda prod: (_ for _ in ()).throw(KeyError("price_band")))
    at.button(key="new_prod_submit").click().run()
    assert not at.exception
    assert any("price_band" in e.value for e in at.error)
