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

    required_keys = {"sku_id", "sku_name", "distance", "eight_week_units"}
    for row in rows:
        assert isinstance(row, dict)
        assert set(row.keys()) == required_keys
        assert isinstance(row["sku_id"], str) and row["sku_id"].strip()
        assert isinstance(row["sku_name"], str) and row["sku_name"].strip()
        assert isinstance(row["distance"], (int, float)) and row["distance"] >= 0.0
        assert isinstance(row["eight_week_units"], (int, float)) and row["eight_week_units"] >= 0.0


def test_score_one_signature_and_return_contract():
    sig = inspect.signature(uncertainty.score_one)
    assert list(sig.parameters) == ["product_row", "prediction", "bundle"]

    result = uncertainty.score_one(_sample_product(), prediction={}, bundle={})
    assert isinstance(result, dict)
    assert {"unsure_score", "level", "reasons", "rank"}.issubset(result.keys())

    score = result["unsure_score"]
    assert isinstance(score, (int, float)) and 0.0 <= float(score) <= 100.0
    assert result["level"] in {"High", "Medium", "Low"}

    reasons = result["reasons"]
    assert isinstance(reasons, list) and len(reasons) == 2
    assert all(isinstance(r, str) and r.strip() for r in reasons)

    rank = result["rank"]
    assert isinstance(rank, int) and 1 <= rank <= 150


def test_render_new_product_tab_imports_and_runs(monkeypatch: pytest.MonkeyPatch):
    sig = inspect.signature(ui_new_product.render_new_product_tab)
    assert len(sig.parameters) == 0

    rendered: list[str] = []
    monkeypatch.setattr(ui_new_product.st, "write", lambda text, *a, **kw: rendered.append(str(text)))
    ui_new_product.render_new_product_tab()
    assert rendered == ["New product, coming soon."]
