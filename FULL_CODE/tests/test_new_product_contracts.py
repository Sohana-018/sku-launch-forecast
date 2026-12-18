"""Phase 0 contract tests for B's new-product stubs."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model as model_mod  # noqa: E402
import similarity  # noqa: E402
import ui_new_product  # noqa: E402
import uncertainty  # noqa: E402
from tests.pack_guard import resolve_pack_or_skip  # noqa: E402

EXPECTED_PRODUCT_KEYS = (
    "sku_id",
    "category",
    "sub_category",
    "colour",
    "material",
    "price_inr",
    "price_band",
    "brand_tier",
    "launch_month",
    "marketing_spend_flag",
)


def _fixture_bundle() -> dict:
    """Build a tiny in-memory analogue bundle so contract checks run without the pack."""
    hist_rows = []
    curve_rows = []
    for i in range(6):
        sku_id = f"FIX-HIST-{i:02d}"
        hist_rows.append(
            {
                "sku_id": sku_id,
                "sku_name": f"Fixture Kurta {i} - Navy Blue",
                "category": "apparel",
                "sub_category": "kurtas",
                "colour": "Navy Blue" if i < 4 else "Black",
                "material": "Cotton",
                "price_inr": 1099 + 100 * i,
                "price_band": "mid",
                "brand_tier": "national_brand",
                "launch_month": (i % 12) + 1,
                "marketing_spend_flag": i % 2,
            }
        )
        for wk in range(1, 9):
            curve_rows.append(
                {
                    "sku_id": sku_id,
                    "week_number": wk,
                    "national_units": float(100 + 20 * i + 5 * wk),
                }
            )
    hist_df = pd.DataFrame(hist_rows)
    curves_df = pd.DataFrame(curve_rows)
    encoder = similarity.fit_encoder(hist_df)
    pool = model_mod.build_analogue_pool(hist_df, curves_df, encoder=encoder)
    pool["attrs"]["sku_name"] = hist_df["sku_name"].to_numpy()
    return {"pool": pool, "encoder": encoder, "settings": {"k": 5}}


def _sample_product() -> dict:
    return {
        "sku_id": "NEW-TEST-001",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Navy Blue",
        "material": "Cotton",
        "price_inr": 1299,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_month": 8,
        "marketing_spend_flag": 1,
    }


def test_sample_product_dict_has_exact_ten_keys():
    product = _sample_product()
    assert tuple(product.keys()) == EXPECTED_PRODUCT_KEYS
    assert len(product) == 10


def test_neighbours_for_signature_and_return_contract():
    sig = inspect.signature(similarity.neighbours_for)
    assert list(sig.parameters) == ["product_row", "bundle"]

    try:
        rows = similarity.neighbours_for(_sample_product(), bundle=_fixture_bundle())
    except FileNotFoundError:
        resolve_pack_or_skip()
        rows = similarity.neighbours_for(_sample_product(), bundle={})
    assert isinstance(rows, list)
    assert len(rows) == 5

    required_keys = {"sku_id", "sku_name", "distance", "units_8wk"}
    for row in rows:
        assert isinstance(row, dict)
        assert set(row.keys()) == required_keys
        assert isinstance(row["sku_id"], str) and row["sku_id"].strip()
        assert isinstance(row["sku_name"], str) and row["sku_name"].strip()
        assert isinstance(row["distance"], (int, float)) and not isinstance(row["distance"], bool) and row["distance"] >= 0.0
        assert isinstance(row["units_8wk"], (int, float)) and not isinstance(row["units_8wk"], bool) and row["units_8wk"] >= 0.0


def test_neighbours_for_exact_keys_and_types():
    try:
        rows = similarity.neighbours_for(_sample_product(), _fixture_bundle())
    except FileNotFoundError:
        resolve_pack_or_skip()
        rows = similarity.neighbours_for(_sample_product(), {})
    assert isinstance(rows, list)
    assert len(rows) == 5
    expected_keys = {"sku_id", "sku_name", "distance", "units_8wk"}
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert "eight_week_units" not in row
        assert type(row["sku_id"]) is str
        assert type(row["sku_name"]) is str
        assert type(row["distance"]) in (int, float)
        assert type(row["units_8wk"]) in (int, float)


def test_score_one_signature_and_return_contract():
    sig = inspect.signature(uncertainty.score_one)
    assert list(sig.parameters) == ["product_row", "prediction", "bundle"]

    try:
        result = uncertainty.score_one(_sample_product(), prediction={}, bundle=_fixture_bundle())
    except FileNotFoundError:
        resolve_pack_or_skip()
        result = uncertainty.score_one(_sample_product(), prediction={}, bundle={})
    assert isinstance(result, dict)
    assert {"score", "level", "reasons"}.issubset(result.keys())
    assert set(result.keys()).issubset({"score", "level", "reasons", "rank"})

    score = result["score"]
    assert isinstance(score, float) and 0.0 <= score <= 100.0
    assert result["level"] in {"High", "Medium", "Low"}

    reasons = result["reasons"]
    assert isinstance(reasons, list) and len(reasons) == 2
    assert all(isinstance(r, str) and r.strip() for r in reasons)

    if "rank" in result:
        rank = result["rank"]
        assert isinstance(rank, int) and not isinstance(rank, bool) and 1 <= rank <= 150


def test_score_one_exact_keys_and_types():
    try:
        result = uncertainty.score_one(_sample_product(), {}, _fixture_bundle())
    except FileNotFoundError:
        resolve_pack_or_skip()
        result = uncertainty.score_one(_sample_product(), {}, {})
    assert isinstance(result, dict)
    assert {"score", "level", "reasons"}.issubset(result.keys())
    assert set(result.keys()).issubset({"score", "level", "reasons", "rank"})
    assert "unsure_score" not in result
    assert type(result["score"]) is float
    assert 0.0 <= result["score"] <= 100.0
    assert type(result["level"]) is str
    assert result["level"] in {"High", "Medium", "Low"}
    assert type(result["reasons"]) is list
    assert len(result["reasons"]) == 2
    assert all(type(r) is str for r in result["reasons"])
    if "rank" in result:
        assert type(result["rank"]) is int


def test_render_new_product_tab_imports_and_runs():
    from streamlit.testing.v1 import AppTest

    sig = inspect.signature(ui_new_product.render_new_product_tab)
    assert len(sig.parameters) == 0

    at = AppTest.from_string("import ui_new_product\nui_new_product.render_new_product_tab()\n", default_timeout=60).run()
    assert not at.exception
    assert not at.error
