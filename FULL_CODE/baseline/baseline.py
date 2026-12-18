#!/usr/bin/env python3
"""R4 baseline: "what did similar launches do?" in its simplest form.

For every past SKU whose launch is visible in the history, take its NATIONAL units in launch
weeks 1..8. Group past SKUs by (sub_category, price_band) and use, per week_number,
    p50 = median, p10 = 10th percentile, p90 = 90th percentile across the group.
Groups with fewer than MIN_GROUP SKUs fall back to sub_category only.

It ignores colour, material, brand tier, launch month, marketing, holidays and trend —
that is your job to improve on.

Organisers' baseline from the R4 pack, adapted to this repo: it finds the data like run.py
(R4_DATA, then data/, then pack/data/ at the repo root) and writes LF CSVs to
FULL_CODE/artifacts/baseline/:
    R4_dev_predictions.csv   forecasts for the SKUs in dev_truth.csv
                             (trained only on SKUs launched before the dev SKUs)
    R4_predictions.csv       forecasts for new_skus.csv (the real test)
The pack's optional cluster-allocation stretch example is not included.
Run (from FULL_CODE/):  python baseline/baseline.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]   # FULL_CODE/
REPO_ROOT = CODE_ROOT.parent
INPUTS = ("sku_attributes_history.csv", "weekly_sales_history.csv", "new_skus.csv", "dev_truth.csv")


def _data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/ and pack/data/ at the repo root."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [REPO_ROOT / "data", REPO_ROOT / "pack" / "data"]
    for candidate in candidates:
        if all((candidate / name).is_file() for name in INPUTS):
            return candidate
    raise FileNotFoundError(
        "Pack data not found. Searched: " + ", ".join(str(c) for c in candidates)
        + f" (each needs {', '.join(INPUTS)})"
    )


OUT = CODE_ROOT / "artifacts" / "baseline"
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


def main() -> None:
    DATA = _data_dir()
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
    dev_pred.to_csv(OUT / "R4_dev_predictions.csv", index=False, lineterminator="\n")

    # ---- test: train on everything
    test_pred = fit_predict(attrs, curves, new)
    test_pred.to_csv(OUT / "R4_predictions.csv", index=False, lineterminator="\n")

    print(f"Wrote {OUT / 'R4_dev_predictions.csv'} ({len(dev_pred)} rows, "
          f"trained on {train_dev.sku_id.nunique()} SKUs launched before {first_dev})")
    print(f"Wrote {OUT / 'R4_predictions.csv'} ({len(test_pred)} rows)")


if __name__ == "__main__":
    main()
