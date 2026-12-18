"""Tests for scripts/evaluate_naive_rule.py shipped-rule comparison and determinism."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import predict  # noqa: E402
from scripts import evaluate_naive_rule  # noqa: E402


def _build_fixture():
    history_df = pd.DataFrame(
        [
            {"sku_id": "H-1", "category": "apparel", "price_band": "mid", "launch_date": "2024-01-01"},
            {"sku_id": "H-2", "category": "footwear", "price_band": "value", "launch_date": "2024-01-08"},
            {"sku_id": "D-1", "category": "apparel", "price_band": "mid", "launch_date": "2025-07-07"},
            {"sku_id": "D-2", "category": "footwear", "price_band": "value", "launch_date": "2025-07-14"},
        ]
    )

    sales_rows = []
    for sku_id, start, weekly in (("H-1", "2024-01-01", 50.0), ("H-2", "2024-01-08", 25.0)):
        dates = pd.date_range(start, periods=8, freq="7D")
        for ws in dates:
            sales_rows.append({"sku_id": sku_id, "week_start": ws.strftime("%Y-%m-%d"), "units_sold": weekly})
    # Post-launch sales for D-1 that must be ignored by pre-launch filtering for D-1
    sales_rows.append({"sku_id": "D-1", "week_start": "2025-07-07", "units_sold": 9999.0})
    sales_df = pd.DataFrame(sales_rows)

    truth_rows = []
    pred_rows = []
    for wk in range(1, 9):
        truth_rows.append({"sku_id": "D-1", "week_number": wk, "actual_units": 60.0})
        truth_rows.append({"sku_id": "D-2", "week_number": wk, "actual_units": 20.0})
        pred_rows.append({"sku_id": "D-1", "week_number": wk, "p10": 30.0, "p50": 50.0, "p90": 80.0, "is_low_conf": False})
        pred_rows.append({"sku_id": "D-2", "week_number": wk, "p10": 10.0, "p50": 25.0, "p90": 45.0, "is_low_conf": True})

    buy_ratios = {
        "reference": {
            "global_quantile": 1.233836,
            "low_conf_quantile": 1.234900,
        }
    }
    return history_df, sales_df, pd.DataFrame(truth_rows), pd.DataFrame(pred_rows), buy_ratios


def test_evaluate_comparison_is_deterministic_on_fixture():
    history_df, sales_df, truth_df, dev_preds, buy_ratios = _build_fixture()

    first = evaluate_naive_rule.evaluate_comparison(history_df, sales_df, truth_df, dev_preds, buy_ratios)
    second = evaluate_naive_rule.evaluate_comparison(history_df, sales_df, truth_df, dev_preds, buy_ratios)

    assert first == second

    expected_d1 = predict._buy(400.0, False, buy_ratios)["qty"]
    expected_d2 = predict._buy(200.0, True, buy_ratios)["qty"]
    assert first["team_shipped_buy_8wk"]["total_ordered_units"] == float(expected_d1 + expected_d2)
    assert first["naive_per_week_times_8"]["total_ordered_units"] == 600.0
