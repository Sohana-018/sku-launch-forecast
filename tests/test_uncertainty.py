"""Unit tests for uncertainty.py using small in-memory tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import uncertainty  # noqa: E402

CLUSTERS = ["CL-1", "CL-2", "CL-3", "CL-4", "CL-5", "CL-6"]


def _make_history_and_sales(identical_sales: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist_rows = []
    sales_rows = []
    base_launch = pd.Timestamp("2024-01-01")
    for i in range(6):
        sku_id = f"H-{i:02d}"
        hist_rows.append({
            "sku_id": sku_id,
            "sku_name": f"Kurta {i}",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "Black" if i < 4 else "White",
            "material": "Cotton" if i < 5 else "",
            "price_inr": 1000 + 50 * i,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": base_launch.strftime("%Y-%m-%d"),
            "launch_month": 1,
            "marketing_spend_flag": 1,
        })
        weekly_total = 60 if identical_sales else (60 + 30 * i)
        per_cluster = weekly_total // len(CLUSTERS)
        for wk in range(1, 9):
            wk_start = (base_launch + pd.Timedelta(days=7 * (wk - 1))).strftime("%Y-%m-%d")
            for cl in CLUSTERS:
                sales_rows.append({
                    "sku_id": sku_id,
                    "week_start": wk_start,
                    "cluster_id": cl,
                    "units_sold": per_cluster,
                })
    return pd.DataFrame(hist_rows), pd.DataFrame(sales_rows)


def _make_new_sku(sku_id: str, colour: str = "Black", material: str = "Cotton") -> dict:
    return {
        "sku_id": sku_id,
        "sku_name": f"New Kurta - {colour}",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": colour,
        "material": material,
        "price_inr": 1000,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_date": "2026-07-06",
        "launch_month": 7,
        "marketing_spend_flag": 1,
    }


def _make_predictions(sku_specs: dict[str, tuple[float, float, float]]) -> pd.DataFrame:
    rows = []
    for sku_id, (p10, p50, p90) in sku_specs.items():
        for wk in range(1, 9):
            rows.append({
                "sku_id": sku_id,
                "week_number": wk,
                "p10": p10,
                "p50": p50,
                "p90": p90,
            })
    return pd.DataFrame(rows)


def test_unseen_colour_material_and_both():
    hist, sales = _make_history_and_sales()
    new_df = pd.DataFrame([
        _make_new_sku("N-SEEN", colour="Black", material="Cotton"),
        _make_new_sku("N-COL", colour="Lilac", material="Cotton"),
        _make_new_sku("N-MAT", colour="Black", material="Velvet"),
        _make_new_sku("N-BOTH", colour="Lilac", material="Velvet"),
    ])
    preds = _make_predictions({
        "N-SEEN": (10.0, 20.0, 30.0),
        "N-COL": (10.0, 20.0, 30.0),
        "N-MAT": (10.0, 20.0, 30.0),
        "N-BOTH": (10.0, 20.0, 30.0),
    })

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=preds)
    assert is_partial is False
    assert not out["is_partial"].any()

    out = out.set_index("sku_id")
    assert out.loc["N-SEEN", "unseen"] == 0.0
    assert out.loc["N-COL", "unseen"] == 0.5
    assert bool(out.loc["N-COL", "unseen_colour"]) is True
    assert bool(out.loc["N-COL", "unseen_material"]) is False
    assert out.loc["N-MAT", "unseen"] == 0.5
    assert bool(out.loc["N-MAT", "unseen_colour"]) is False
    assert bool(out.loc["N-MAT", "unseen_material"]) is True
    assert out.loc["N-BOTH", "unseen"] == 1.0
    assert bool(out.loc["N-BOTH", "unseen_colour"]) is True
    assert bool(out.loc["N-BOTH", "unseen_material"]) is True
    assert out.loc["N-BOTH", "unsure_score"] > out.loc["N-COL", "unsure_score"] > out.loc["N-SEEN", "unsure_score"]


def test_identical_neighbours_gives_zero_disagreement():
    hist, sales = _make_history_and_sales(identical_sales=True)
    new_df = pd.DataFrame([_make_new_sku("N-IDENT")])
    preds = _make_predictions({"N-IDENT": (10.0, 20.0, 30.0)})

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=preds)
    assert is_partial is False
    assert out.loc[0, "raw_disagreement"] == 0.0
    assert out.loc[0, "disagreement"] == 0.0
    assert np.isfinite(out.loc[0, "unsure_score"])


def test_zero_p50_and_zero_sales_no_nan_or_inf():
    hist, sales = _make_history_and_sales()
    sales_zero = sales.copy()
    sales_zero["units_sold"] = 0
    new_df = pd.DataFrame([
        _make_new_sku("N-ZERO-P50"),
        _make_new_sku("N-NORM"),
    ])
    preds = _make_predictions({
        "N-ZERO-P50": (0.0, 0.0, 5.0),
        "N-NORM": (10.0, 20.0, 20.0),
    })

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales_zero, predictions_df=preds)
    assert is_partial is False
    out = out.set_index("sku_id")
    numeric_cols = ["distance", "disagreement", "range_width", "unseen", "unsure_score"]
    assert np.isfinite(out[numeric_cols].to_numpy()).all()
    assert out.loc["N-ZERO-P50", "disagreement"] == 0.0
    assert out.loc["N-ZERO-P50", "range_width"] == 1.0
    assert out.loc["N-NORM", "range_width"] == 0.0


def test_missing_predictions_returns_partial_without_renormalising():
    hist, sales = _make_history_and_sales(identical_sales=True)
    new_df = pd.DataFrame([_make_new_sku("N-BOTH", colour="Lilac", material="Velvet")])

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=None)
    assert is_partial is True
    assert bool(out["is_partial"].all()) is True

    row = out.iloc[0]
    assert row["range_width"] == 0.0
    # Unrenormalised weights: range_width contributes 0 without dividing remaining weights by 0.70
    expected_score = 100.0 * (
        config.UNCERTAINTY_WEIGHTS["distance"] * row["distance"]
        + config.UNCERTAINTY_WEIGHTS["disagreement"] * row["disagreement"]
        + config.UNCERTAINTY_WEIGHTS["unseen"] * row["unseen"]
    )
    assert np.isclose(row["unsure_score"], expected_score, rtol=0.0, atol=1e-12)
    assert 0.0 <= row["unsure_score"] <= 70.0
