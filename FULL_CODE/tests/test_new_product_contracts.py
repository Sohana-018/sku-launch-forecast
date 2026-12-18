"""Phase 0 contract tests for B's new-product stubs."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import similarity  # noqa: E402
import ui_new_product  # noqa: E402
import uncertainty  # noqa: E402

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


def test_render_new_product_tab_imports_and_runs(monkeypatch: pytest.MonkeyPatch):
    sig = inspect.signature(ui_new_product.render_new_product_tab)
    assert len(sig.parameters) == 0

    rendered: list[str] = []
    monkeypatch.setattr(ui_new_product.st, "write", lambda text, *a, **kw: rendered.append(str(text)))
    ui_new_product.render_new_product_tab()
    assert rendered == ["New product, coming soon."]
