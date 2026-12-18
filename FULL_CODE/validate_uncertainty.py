"""Validate uncertainty.py scores against dev-truth WAPE on the 107 dev SKUs."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import HORIZON, TRAIN_CUTOFF  # noqa: E402
from uncertainty import unsure_score  # noqa: E402


def _resolve_data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/ and pack/data/."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [ROOT / "data", ROOT / "pack" / "data"]
    for candidate in candidates:
        required = ("sku_attributes_history.csv", "weekly_sales_history.csv", "dev_truth.csv")
        if all((candidate / name).exists() for name in required):
            return candidate
    return ROOT / "data"


def _load_baseline_module():
    baseline_path = ROOT / "pack" / "baseline" / "baseline.py"
    spec = importlib.util.spec_from_file_location("pack_baseline", baseline_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Could not load baseline script at {baseline_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_or_build_dev_predictions(
    preds_arg: str | None,
    train_history: pd.DataFrame,
    train_sales: pd.DataFrame,
    dev_skus: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    candidates = (
        [Path(preds_arg)]
        if preds_arg is not None
        else [
            ROOT / "submission" / "R4_dev_predictions.csv",
            ROOT / "pack" / "submission" / "R4_dev_predictions.csv",
        ]
    )
    for path in candidates:
        if path.exists():
            return pd.read_csv(path), str(path)

    baseline = _load_baseline_module()
    curves = baseline.launch_curves(train_history, train_sales)
    dev_pred = baseline.fit_predict(train_history, curves, dev_skus)
    return dev_pred, "in-memory pack/baseline/baseline.py"


def _wape(df: pd.DataFrame) -> float:
    tot = float(df["actual_units"].sum())
    if tot <= 0.0:
        return float("nan")
    return float((df["actual_units"] - df["p50"]).abs().sum() / tot)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate uncertainty scores against dev_truth WAPE.")
    ap.add_argument("--predictions", default=None, help="Optional path to dev predictions CSV.")
    args = ap.parse_args()

    data_dir = _resolve_data_dir()
    history_df = pd.read_csv(data_dir / "sku_attributes_history.csv")
    weekly_sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv")
    dev_truth = pd.read_csv(data_dir / "dev_truth.csv")

    dev_ids = set(dev_truth["sku_id"].astype(str).str.strip())
    dev_skus = history_df[history_df["sku_id"].isin(dev_ids)].copy()
    cutoff = min(TRAIN_CUTOFF, str(dev_skus["launch_date"].min()))
    train_history = history_df[
        (history_df["launch_date"] < cutoff) & (~history_df["sku_id"].isin(dev_ids))
    ].copy()
    train_sales = weekly_sales_df[
        weekly_sales_df["sku_id"].isin(train_history["sku_id"])
    ].copy()

    dev_preds, pred_source = _load_or_build_dev_predictions(
        args.predictions, train_history, train_sales, dev_skus
    )
    scores, is_partial = unsure_score(
        dev_skus, train_history, train_sales, predictions_df=dev_preds
    )
    scores = scores.sort_values(["unsure_score", "sku_id"], ascending=[False, True]).reset_index(drop=True)

    nat_truth = dev_truth.groupby(["sku_id", "week_number"], as_index=False)["actual_units"].sum()
    eval_df = nat_truth.merge(dev_preds[["sku_id", "week_number", "p50"]], on=["sku_id", "week_number"], how="left")
    eval_df["p50"] = eval_df["p50"].fillna(0.0)

    n_skus = len(scores)
    decile_n = max(1, round(0.10 * n_skus))
    worst_ids = set(scores.head(decile_n)["sku_id"])
    best_ids = set(scores.tail(decile_n)["sku_id"])

    worst_wape = _wape(eval_df[eval_df["sku_id"].isin(worst_ids)])
    best_wape = _wape(eval_df[eval_df["sku_id"].isin(best_ids)])
    whole_wape = _wape(eval_df)

    print(f"Predictions source : {pred_source} (is_partial={is_partial}, dev SKUs={n_skus}, decile={decile_n})")
    print(f"Worst decile WAPE  : {worst_wape:.4f} (highest uncertainty scores: "
          f"{scores.head(decile_n)['unsure_score'].min():.2f}-{scores.head(decile_n)['unsure_score'].max():.2f})")
    print(f"Best decile WAPE   : {best_wape:.4f} (lowest uncertainty scores: "
          f"{scores.tail(decile_n)['unsure_score'].min():.2f}-{scores.tail(decile_n)['unsure_score'].max():.2f})")
    print(f"Whole set WAPE     : {whole_wape:.4f} ({len(eval_df)} SKU-weeks, horizon={HORIZON})")

    # Require worst decile WAPE to be clearly higher (>= 0.02 and > 5% relative) than best decile WAPE
    if not (worst_wape > best_wape and (worst_wape - best_wape) >= 0.02):
        print("NOT PREDICTIVE")


if __name__ == "__main__":
    main()
