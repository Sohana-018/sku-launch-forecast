"""Evaluate uncertainty.naive_order() against the team's critical-ratio buy on the 107 dev holdout SKUs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import compare_models  # noqa: E402
from config import CO, CU, HORIZON  # noqa: E402
import data as data_mod  # noqa: E402
import decision  # noqa: E402
import uncertainty  # noqa: E402

DEFAULT_DEV_PREDS = CODE_ROOT / "artifacts" / "R4_dev_predictions.csv"
DEFAULT_OUTPUT_JSON = CODE_ROOT / "artifacts" / "naive_rule_dev.json"


def _eval_split(ordered: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Compute stockout units, leftover units, and newsvendor cost at CU and CO."""
    stockout = float(np.maximum(actual - ordered, 0.0).sum())
    leftover = float(np.maximum(ordered - actual, 0.0).sum())
    return {
        "total_ordered_units": float(ordered.sum()),
        "stockout_units": stockout,
        "leftover_units": leftover,
        "total_cost_inr": float(CU * stockout + CO * leftover),
    }


def main() -> int:
    data_dir = data_mod.resolve_data_dir()
    history_df = pd.read_csv(data_dir / "sku_attributes_history.csv", dtype={"sku_id": str})
    history_df["sku_id"] = history_df["sku_id"].astype(str).str.strip()
    history_df["launch_dt"] = pd.to_datetime(history_df["launch_date"])

    sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv", dtype={"sku_id": str})
    sales_df["sku_id"] = sales_df["sku_id"].astype(str).str.strip()
    sales_df["ws_dt"] = pd.to_datetime(sales_df["week_start"])

    truth_df = compare_models.load_truth(data_dir / "dev_truth.csv")
    dev_preds = pd.read_csv(DEFAULT_DEV_PREDS, dtype={"sku_id": str})
    dev_preds["sku_id"] = dev_preds["sku_id"].astype(str).str.strip()

    dev_ids = sorted(truth_df["sku_id"].unique())
    if set(dev_preds["sku_id"].unique()) != set(dev_ids):
        raise ValueError("Dev predictions SKU set does not match dev_truth.csv")

    truth_wk = (
        truth_df.groupby(["sku_id", "week_number"], as_index=False)["actual_units"]
        .sum()
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)
    )
    preds_sorted = dev_preds.sort_values(["sku_id", "week_number"]).reset_index(drop=True)
    preds_sorted["cr_week_buy"] = decision.buy_from_band(preds_sorted["p10"], preds_sorted["p90"])

    actual_sku = truth_wk.groupby("sku_id")["actual_units"].sum().reindex(dev_ids).to_numpy(dtype=float)
    cr_sku = preds_sorted.groupby("sku_id")["cr_week_buy"].sum().reindex(dev_ids).to_numpy(dtype=float)

    dev_attrs = history_df[history_df["sku_id"].isin(dev_ids)].set_index("sku_id").loc[dev_ids]

    naive_8wk = np.zeros(len(dev_ids), dtype=float)
    naive_per_week = np.zeros(len(dev_ids), dtype=float)
    for i, (_, row) in enumerate(dev_attrs.iterrows()):
        launch_dt = row["launch_dt"]
        # Strict pre-launch cutoff (no hindsight): only SKUs and weekly sales strictly before launch_date
        hist_prior = history_df[history_df["launch_dt"] < launch_dt]
        sales_prior = sales_df[sales_df["ws_dt"] < launch_dt]
        order_8wk = float(
            uncertainty.naive_order(
                str(row["category"]),
                str(row["price_band"]),
                history_df=hist_prior,
                weekly_sales_df=sales_prior,
            )
        )
        per_wk = order_8wk / float(HORIZON)
        naive_per_week[i] = per_wk
        naive_8wk[i] = per_wk * float(HORIZON)

    cr_stats_sku = _eval_split(cr_sku, actual_sku)
    naive_stats_sku = _eval_split(naive_8wk, actual_sku)

    cr_stats_wk = _eval_split(
        preds_sorted["cr_week_buy"].to_numpy(dtype=float),
        truth_wk["actual_units"].to_numpy(dtype=float),
    )
    naive_stats_wk = _eval_split(
        np.repeat(naive_per_week, HORIZON),
        truth_wk["actual_units"].to_numpy(dtype=float),
    )

    pct_overbuy_vs_cr = 100.0 * (naive_stats_sku["total_ordered_units"] - cr_stats_sku["total_ordered_units"]) / cr_stats_sku["total_ordered_units"]
    excess_over_cr = np.maximum(naive_8wk - cr_sku, 0.0)
    excess_leftover = np.where(naive_8wk > actual_sku, excess_over_cr, 0.0)

    direction = "more" if pct_overbuy_vs_cr >= 0 else "fewer"
    slide_sentence = (
        f"A flat per-week rule would have ordered {abs(pct_overbuy_vs_cr):.1f}% {direction} units "
        f"than the critical-ratio buy ({naive_stats_sku['total_ordered_units']:,.0f} vs "
        f"{cr_stats_sku['total_ordered_units']:,.0f} total), with "
        f"{naive_stats_sku['leftover_units']:,.0f} units left over and "
        f"{naive_stats_sku['stockout_units']:,.0f} units stocked out "
        f"(costing INR {naive_stats_sku['total_cost_inr'] - cr_stats_sku['total_cost_inr']:+,.0f})."
    )

    report = {
        "scope": "dev_holdout_107_skus_strict_pre_launch",
        "note": (
            "uncertainty.naive_order() returns an 8-week average total per (category, price_band); "
            "the flat per-week rate is naive_order() / 8, so per-week * 8 equals naive_order(). "
            "Because CU=200 > CO=80 gives critical_ratio=200/280 (~0.714), the team CR rule intentionally "
            "orders above the mean (370,545 vs 288,824 naive) to avoid expensive stockouts."
        ),
        "n_dev_skus": len(dev_ids),
        "horizon_weeks": HORIZON,
        "cu": CU,
        "co": CO,
        "critical_ratio": float(decision.CRITICAL_RATIO),
        "actual_total_units": float(actual_sku.sum()),
        "team_critical_ratio_buy_8wk": cr_stats_sku,
        "naive_per_week_times_8": naive_stats_sku,
        "weekly_level_comparison": {
            "team_critical_ratio_buy": cr_stats_wk,
            "naive_flat_per_week": naive_stats_wk,
        },
        "pct_more_units_than_cr": float(pct_overbuy_vs_cr),
        "pct_more_units_than_actual": float(
            100.0 * (naive_stats_sku["total_ordered_units"] - actual_sku.sum()) / actual_sku.sum()
        ),
        "skus_where_naive_exceeds_cr": int((naive_8wk > cr_sku).sum()),
        "excess_units_where_naive_exceeds_cr": float(excess_over_cr.sum()),
        "leftover_from_excess_over_cr": float(excess_leftover.sum()),
        "slide_sentence": slide_sentence,
    }

    DEFAULT_OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Team critical-ratio buy total : {cr_stats_sku['total_ordered_units']:,.0f} units "
          f"(stockout={cr_stats_sku['stockout_units']:,.0f}, leftover={cr_stats_sku['leftover_units']:,.0f}, "
          f"cost=INR {cr_stats_sku['total_cost_inr']:,.0f})")
    print(f"Naive rule (per-week * 8) tot : {naive_stats_sku['total_ordered_units']:,.0f} units "
          f"(stockout={naive_stats_sku['stockout_units']:,.0f}, leftover={naive_stats_sku['leftover_units']:,.0f}, "
          f"cost=INR {naive_stats_sku['total_cost_inr']:,.0f})")
    print(f"Overbuy vs CR (%)             : {pct_overbuy_vs_cr:+.2f}%")
    print(f"Wrote {DEFAULT_OUTPUT_JSON}")
    print(f"Slide sentence: {slide_sentence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
