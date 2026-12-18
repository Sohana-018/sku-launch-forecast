"""Tests for deterministic plain_statement explanations in write_buy_explanations.py and explanations.csv."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import write_buy_explanations as wbe  # noqa: E402

FORBIDDEN_ACRONYMS = ("SKU", "SHAP", "P10", "P50", "P90", "INR", "WAPE", "GBDT", "CQR", "LOO")
EXISTING_EXPL_COLUMNS = [
    "sku_id",
    "p50_total",
    "analogue_blend_units",
    "base_units",
    "driver_1_name",
    "driver_1_units",
    "driver_2_name",
    "driver_2_units",
    "driver_3_name",
    "driver_3_units",
    "driver_4_name",
    "driver_4_units",
    "driver_5_name",
    "driver_5_units",
    "other_drivers_units",
]


def _assert_no_jargon(text: str) -> None:
    assert "_" not in text
    for word in FORBIDDEN_ACRONYMS:
        assert not re.search(rf"\b{re.escape(word)}\b", text), f"Found forbidden acronym {word!r} in: {text}"


def test_plain_statement_fixed_fixture_and_determinism():
    neighbours = [
        {"sku_id": "H-1", "sku_name": "Kurta 1", "distance": 0.15, "units_8wk": 1950.0},
        {"sku_id": "H-2", "sku_name": "Kurta 2", "distance": 0.22, "units_8wk": 2000.0},
        {"sku_id": "H-3", "sku_name": "Kurta 3", "distance": 0.28, "units_8wk": 2050.0},
        {"sku_id": "H-4", "sku_name": "Kurta 4", "distance": 0.31, "units_8wk": 2100.0},
        {"sku_id": "H-5", "sku_name": "Kurta 5", "distance": 0.35, "units_8wk": 1900.0},
    ]
    kwargs = dict(
        p10_total=1400.0,
        p50_total=2150.0,
        p90_total=3100.0,
        is_low_conf=False,
        driver_1_name="price_inr_scaled",
        driver_1_units=-120.5,
        neighbours=neighbours,
        has_unseen=False,
    )
    first = wbe.build_plain_statement(**kwargs)
    second = wbe.build_plain_statement(**kwargs)
    assert first == second

    expected = (
        "This style looks like five past launches that averaged about 2,000 units in eight weeks, "
        "and the forecast is about 2,150 units (with a likely range of 1,400 to 3,100 units). "
        "We are fairly confident because those five past styles agree closely with each other "
        "(1,900 to 2,100 units), and the biggest pull downward comes from its price."
    )
    assert first == expected
    _assert_no_jargon(first)


def test_plain_statement_low_confidence_and_disagreement_wording():
    disagreeing_nbrs = [
        {"sku_id": "H-1", "sku_name": "Kurta 1", "distance": 0.65, "units_8wk": 200.0},
        {"sku_id": "H-2", "sku_name": "Kurta 2", "distance": 0.72, "units_8wk": 1800.0},
        {"sku_id": "H-3", "sku_name": "Kurta 3", "distance": 0.80, "units_8wk": 400.0},
        {"sku_id": "H-4", "sku_name": "Kurta 4", "distance": 0.85, "units_8wk": 2200.0},
        {"sku_id": "H-5", "sku_name": "Kurta 5", "distance": 0.90, "units_8wk": 500.0},
    ]

    low_unseen = wbe.build_plain_statement(
        p10_total=450.0,
        p50_total=950.0,
        p90_total=1900.0,
        is_low_conf=True,
        driver_1_name="colour_Mustard Yellow",
        driver_1_units=145.0,
        neighbours=disagreeing_nbrs,
        has_unseen=True,
    )
    assert "low confidence" in low_unseen.lower()
    assert "never sold before" in low_unseen.lower()
    assert "disagree" in low_unseen.lower()
    assert "mustard yellow colour" in low_unseen.lower()
    _assert_no_jargon(low_unseen)

    low_distant = wbe.build_plain_statement(
        p10_total=100.0,
        p50_total=400.0,
        p90_total=900.0,
        is_low_conf=True,
        driver_1_name="analogue_blend",
        driver_1_units=-250.0,
        neighbours=[{**n, "units_8wk": 500.0} for n in disagreeing_nbrs],
        has_unseen=False,
    )
    assert low_distant.startswith("We have low confidence because ")
    assert "biggest pull" not in low_distant.lower()
    assert "biggest lift" not in low_distant.lower()
    assert "far from past launches" in low_distant.lower()
    _assert_no_jargon(low_distant)

    disagree_only = wbe.build_plain_statement(
        p10_total=600.0,
        p50_total=1100.0,
        p90_total=2100.0,
        is_low_conf=False,
        driver_1_name="brand_tier_private_label",
        driver_1_units=65.0,
        neighbours=disagreeing_nbrs,
        has_unseen=False,
    )
    assert "disagree" in disagree_only.lower()
    assert "cautious" in disagree_only.lower()
    _assert_no_jargon(disagree_only)


def test_explanations_csv_has_nonempty_plain_statement_for_all_150_skus():
    expl_path = ROOT / "explanations.csv"
    df = pd.read_csv(expl_path, dtype={"sku_id": str})

    assert len(df) == 150
    assert list(df.columns) == [*EXISTING_EXPL_COLUMNS, "plain_statement"]
    assert df["plain_statement"].notna().all()
    stripped = df["plain_statement"].astype(str).str.strip()
    assert (stripped != "").all()
    for txt in stripped:
        _assert_no_jargon(txt)
