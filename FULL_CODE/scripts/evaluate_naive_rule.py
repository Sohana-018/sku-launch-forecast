"""Evaluate uncertainty.naive_order() against the shipped buy.csv rule (predict._buy) on the 107 dev SKUs."""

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
import predict  # noqa: E402
import uncertainty  # noqa: E402

DEFAULT_DEV_PREDS = CODE_ROOT / "artifacts" / "R4_dev_predictions.csv"
DEFAULT_OUTPUT_JSON = CODE_ROOT / "artifacts" / "naive_rule_dev.json"


def _eval_split(ordered: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Compute stockout units, leftover units, and newsvendor cost split at CU and CO."""
    stockout = float(np.maximum(actual - ordered, 0.0).sum())
    leftover = float(np.maximum(ordered - actual, 0.0).sum())
    stockout_cost = float(CU * stockout)
    leftover_cost = float(CO * leftover)
    return {
        "total_ordered_units": float(ordered.sum()),
        "stockout_units": stockout,
        "leftover_units": leftover,
        "stockout_cost_inr": stockout_cost,
        "leftover_cost_inr": leftover_cost,
        "total_cost_inr": float(stockout_cost + leftover_cost),
    }


def evaluate_comparison(
    history_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    dev_preds: pd.DataFrame,
    buy_ratios: dict,
) -> dict:
    """Compare the shipped predict._buy() rule against strict pre-launch uncertainty.naive_order()."""
    hist = history_df.copy()
    hist["sku_id"] = hist["sku_id"].astype(str).str.strip()
    hist["launch_dt"] = pd.to_datetime(hist["launch_date"])

    sales = sales_df.copy()
    sales["sku_id"] = sales["sku_id"].astype(str).str.strip()
    sales["ws_dt"] = pd.to_datetime(sales["week_start"])

    truth = truth_df.copy()
    truth["sku_id"] = truth["sku_id"].astype(str).str.strip()

    preds = dev_preds.copy()
    preds["sku_id"] = preds["sku_id"].astype(str).str.strip()

    dev_ids = sorted(truth["sku_id"].unique())
    if set(preds["sku_id"].unique()) != set(dev_ids):
        raise ValueError("Dev predictions SKU set does not match dev_truth.csv")

    truth_wk = (
        truth.groupby(["sku_id", "week_number"], as_index=False)["actual_units"]
        .sum()
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)
    )
    preds_sorted = preds.sort_values(["sku_id", "week_number"]).reset_index(drop=True)
    p50_by_sku = preds_sorted.groupby("sku_id")["p50"].sum()
    low_by_sku = preds_sorted.groupby("sku_id")["is_low_conf"].first().astype(bool)

    actual_sku = truth_wk.groupby("sku_id")["actual_units"].sum().reindex(dev_ids).to_numpy(dtype=float)
    team_8wk = np.array(
        [
            float(
                predict._buy(
                    float(p50_by_sku[sid]),
                    bool(low_by_sku[sid]),
                    buy_ratios,
                )["qty"]
            )
            for sid in dev_ids
        ],
        dtype=float,
    )

    dev_attrs = hist[hist["sku_id"].isin(dev_ids)].set_index("sku_id").loc[dev_ids]

    naive_8wk = np.zeros(len(dev_ids), dtype=float)
    for i, (_, row) in enumerate(dev_attrs.iterrows()):
        launch_dt = row["launch_dt"]
        # Strict pre-launch cutoff (no hindsight): only SKUs and weekly sales strictly before launch_date
        hist_prior = hist[hist["launch_dt"] < launch_dt]
        sales_prior = sales[sales["ws_dt"] < launch_dt]
        order_8wk = float(
            uncertainty.naive_order(
                str(row["category"]),
                str(row["price_band"]),
                history_df=hist_prior,
                weekly_sales_df=sales_prior,
            )
        )
        per_wk = order_8wk / float(HORIZON)
        naive_8wk[i] = per_wk * float(HORIZON)

    team_stats_sku = _eval_split(team_8wk, actual_sku)
    naive_stats_sku = _eval_split(naive_8wk, actual_sku)

    pct_diff_vs_team = (
        100.0
        * (naive_stats_sku["total_ordered_units"] - team_stats_sku["total_ordered_units"])
        / team_stats_sku["total_ordered_units"]
    )
    excess_over_team = np.maximum(naive_8wk - team_8wk, 0.0)
    excess_leftover = np.where(naive_8wk > actual_sku, excess_over_team, 0.0)

    direction = "more" if pct_diff_vs_team >= 0 else "fewer"
    slide_sentence = (
        f"A flat per-week rule would have ordered {abs(pct_diff_vs_team):.1f}% {direction} units "
        f"than the shipped buy rule ({naive_stats_sku['total_ordered_units']:,.0f} vs "
        f"{team_stats_sku['total_ordered_units']:,.0f} total), with "
        f"{naive_stats_sku['leftover_units']:,.0f} units left over and "
        f"{naive_stats_sku['stockout_units']:,.0f} units stocked out "
        f"(vs {team_stats_sku['leftover_units']:,.0f} left over and "
        f"{team_stats_sku['stockout_units']:,.0f} stocked out for the shipped rule; "
        f"cost difference INR {naive_stats_sku['total_cost_inr'] - team_stats_sku['total_cost_inr']:+,.0f})."
    )

    ref = buy_ratios["reference"]
    return {
        "scope": "dev_holdout_strict_pre_launch",
        "team_buy_rule": "predict._buy(round(ratio_used * p50_total))",
        "note": (
            "Team side uses the shipped buy.csv rule (predict._buy: round(ratio_used * p50_total) "
            "from artifacts/buy_ratios.joblib); naive side uses uncertainty.naive_order() with strict "
            "pre-launch history cutoff."
        ),
        "n_dev_skus": len(dev_ids),
        "horizon_weeks": HORIZON,
        "cu": CU,
        "co": CO,
        "global_ratio": float(ref["global_quantile"]),
        "low_conf_ratio": float(ref["low_conf_quantile"]),
        "actual_total_units": float(actual_sku.sum()),
        "team_shipped_buy_8wk": team_stats_sku,
        "naive_per_week_times_8": naive_stats_sku,
        "pct_diff_naive_vs_team": float(pct_diff_vs_team),
        "pct_more_units_than_actual": float(
            100.0 * (naive_stats_sku["total_ordered_units"] - actual_sku.sum()) / actual_sku.sum()
        ),
        "skus_where_naive_exceeds_team": int((naive_8wk > team_8wk).sum()),
        "excess_units_where_naive_exceeds_team": float(excess_over_team.sum()),
        "leftover_from_excess_over_team": float(excess_leftover.sum()),
        "slide_sentence": slide_sentence,
    }


def main() -> int:
    data_dir = data_mod.resolve_data_dir()
    history_df = pd.read_csv(data_dir / "sku_attributes_history.csv", dtype={"sku_id": str})
    sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv", dtype={"sku_id": str})
    truth_df = compare_models.load_truth(data_dir / "dev_truth.csv")
    dev_preds = pd.read_csv(DEFAULT_DEV_PREDS, dtype={"sku_id": str})
    buy_ratios = predict.load_buy_ratios()

    report = evaluate_comparison(history_df, sales_df, truth_df, dev_preds, buy_ratios)
    team_stats_sku = report["team_shipped_buy_8wk"]
    naive_stats_sku = report["naive_per_week_times_8"]
    pct_diff_vs_team = report["pct_diff_naive_vs_team"]

    DEFAULT_OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Team shipped buy total        : {team_stats_sku['total_ordered_units']:,.0f} units "
        f"(stockout={team_stats_sku['stockout_units']:,.0f} [INR {team_stats_sku['stockout_cost_inr']:,.0f}], "
        f"leftover={team_stats_sku['leftover_units']:,.0f} [INR {team_stats_sku['leftover_cost_inr']:,.0f}], "
        f"cost=INR {team_stats_sku['total_cost_inr']:,.0f})"
    )
    print(
        f"Naive rule (per-week * 8) tot : {naive_stats_sku['total_ordered_units']:,.0f} units "
        f"(stockout={naive_stats_sku['stockout_units']:,.0f} [INR {naive_stats_sku['stockout_cost_inr']:,.0f}], "
        f"leftover={naive_stats_sku['leftover_units']:,.0f} [INR {naive_stats_sku['leftover_cost_inr']:,.0f}], "
        f"cost=INR {naive_stats_sku['total_cost_inr']:,.0f})"
    )
    print(f"Naive vs team rule (%)        : {pct_diff_vs_team:+.2f}%")
    print(f"Wrote {DEFAULT_OUTPUT_JSON}")
    print(f"Slide sentence: {report['slide_sentence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
