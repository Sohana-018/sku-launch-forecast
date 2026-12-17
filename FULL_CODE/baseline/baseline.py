#!/usr/bin/env python3
"""R4 baseline: "what did similar launches do?" in its simplest form.

For every past SKU whose launch is visible in the history, take its NATIONAL units in launch
weeks 1..8. Group past SKUs by (sub_category, price_band) and use, per week_number,
    p50 = median, p10 = 10th percentile, p90 = 90th percentile across the group.
Groups with fewer than MIN_GROUP SKUs fall back to sub_category only.

It ignores colour, material, brand tier, launch month, marketing, holidays and trend —
that is your job to improve on.

Writes (relative to the package root):
    submission/R4_dev_predictions.csv   forecasts for the SKUs in data/dev_truth.csv
                                        (trained only on SKUs launched before the dev SKUs)
    submission/R4_predictions.csv       forecasts for data/new_skus.csv (the real test)
    submission/R4_cluster_allocation.csv  optional stretch example: buy = 8-week p50 split by
                                        the sub-category's historical cluster mix
Run:  python baseline/baseline.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submission" / "baseline"
HORIZON = 8
MIN_GROUP = 8
HISTORY_START = "2023-07-03"   # SKUs launched on/after this date have their full launch curve


def launch_curves(attrs: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """National units per SKU for launch weeks 1..8 (only SKUs whose launch is visible)."""
    a = attrs[attrs["launch_date"] >= HISTORY_START][["sku_id", "launch_date"]]
    s = sales.merge(a, on="sku_id")
    s["week_number"] = (pd.to_datetime(s["week_start"]) - pd.to_datetime(s["launch_date"])).dt.days // 7 + 1
    s = s[(s["week_number"] >= 1) & (s["week_number"] <= HORIZON)]
    nat = s.groupby(["sku_id", "week_number"], as_index=False)["units_sold"].sum()
    # keep SKUs with all 8 weeks present
    full = nat.groupby("sku_id")["week_number"].nunique()
    return nat[nat["sku_id"].isin(full[full == HORIZON].index)]


def fit_predict(train_attrs: pd.DataFrame, curves: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    c = curves.merge(train_attrs[["sku_id", "sub_category", "price_band"]], on="sku_id")
    q = lambda p: (lambda x: float(np.percentile(x, p)))  # noqa: E731
    stats_fine = c.groupby(["sub_category", "price_band", "week_number"])["units_sold"].agg(
        n="count", p10=q(10), p50="median", p90=q(90)).reset_index()
    stats_sub = c.groupby(["sub_category", "week_number"])["units_sold"].agg(
        n="count", p10=q(10), p50="median", p90=q(90)).reset_index()
    stats_all = c.groupby(["week_number"])["units_sold"].agg(
        n="count", p10=q(10), p50="median", p90=q(90)).reset_index()
    rows = []
    for _, t in targets.iterrows():
        for w in range(1, HORIZON + 1):
            r = stats_fine[(stats_fine.sub_category == t.sub_category) &
                           (stats_fine.price_band == t.price_band) & (stats_fine.week_number == w)]
            if len(r) == 0 or r["n"].iloc[0] < MIN_GROUP:
                r = stats_sub[(stats_sub.sub_category == t.sub_category) & (stats_sub.week_number == w)]
            if len(r) == 0:
                r = stats_all[stats_all.week_number == w]
            r = r.iloc[0]
            rows.append({"sku_id": t.sku_id, "week_number": w, "p10": round(r.p10, 2),
                         "p50": round(r.p50, 2), "p90": round(r.p90, 2)})
    return pd.DataFrame(rows)


def cluster_mix(train_attrs: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    s = sales.merge(train_attrs[["sku_id", "sub_category"]], on="sku_id")
    g = s.groupby(["sub_category", "cluster_id"])["units_sold"].sum()
    return (g / g.groupby(level=0).transform("sum")).rename("share").reset_index()


def main() -> None:
    attrs = pd.read_csv(DATA / "sku_attributes_history.csv")
    sales = pd.read_csv(DATA / "weekly_sales_history.csv")
    new = pd.read_csv(DATA / "new_skus.csv")
    dev_truth = pd.read_csv(DATA / "dev_truth.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    curves = launch_curves(attrs, sales)

    # ---- dev: honest time split (train only on launches before the first dev launch)
    dev_ids = dev_truth["sku_id"].unique()
    dev_attrs = attrs[attrs["sku_id"].isin(dev_ids)]
    first_dev = dev_attrs["launch_date"].min()
    train_dev = attrs[(attrs["launch_date"] < first_dev) & ~attrs["sku_id"].isin(dev_ids)]
    dev_pred = fit_predict(train_dev, curves[curves.sku_id.isin(train_dev.sku_id)], dev_attrs)
    dev_pred.to_csv(OUT / "R4_dev_predictions.csv", index=False)

    # ---- test: train on everything
    test_pred = fit_predict(attrs, curves, new)
    test_pred.to_csv(OUT / "R4_predictions.csv", index=False)

    # ---- stretch example: cluster allocation
    mix = cluster_mix(attrs, sales)
    tot = test_pred.groupby("sku_id", as_index=False)["p50"].sum().merge(new[["sku_id", "sub_category"]])
    alloc = tot.merge(mix, on="sub_category")
    alloc["buy_qty"] = np.ceil(alloc["p50"] * alloc["share"]).astype(int)
    alloc[["sku_id", "cluster_id", "buy_qty"]].sort_values(["sku_id", "cluster_id"]).to_csv(
        OUT / "R4_cluster_allocation.csv", index=False)

    print(f"Wrote {OUT / 'R4_dev_predictions.csv'} ({len(dev_pred)} rows, "
          f"trained on {train_dev.sku_id.nunique()} SKUs launched before {first_dev})")
    print(f"Wrote {OUT / 'R4_predictions.csv'} ({len(test_pred)} rows)")
    print(f"Wrote {OUT / 'R4_cluster_allocation.csv'} ({len(alloc)} rows, optional stretch)")


if __name__ == "__main__":
    main()
