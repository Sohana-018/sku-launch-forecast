"""Write buy.csv and explanations.csv for the new SKUs from the saved artifacts (no training).

buy.csv (one row per new SKU, new_skus.csv order):
  sku_id, buy_qty, p50_total, ratio_used, is_low_conf
  p50_total  = 8-week sum of the submission P50
  ratio_used = buy_ratios.joblib low_conf_quantile if is_low_conf else global_quantile
  buy_qty    = round(ratio_used * p50_total)

explanations.csv (same order): an exact additive split of p50_total.
  P50 = 0.5 * analogue_blend + 0.5 * median_GBDT (model.predict_quantile_bands), so over 8 weeks
  p50_total = analogue_blend_units + base_units + sum(driver_i_units) + other_drivers_units
  analogue_blend_units = 0.5 * sum of the (clipped) analogue blend
  base_units           = 0.5 * 8 * SHAP expected value of the median model
  driver_i             = the 5 features with the largest |0.5 * sum of SHAP over 8 weeks|
  other_drivers_units  = the remaining features' SHAP units

This reproduces the buy.csv / explanations.csv added in commit 0c576da exactly from the
artifacts of that time, and must reproduce the committed submission before writing.

Usage (from FULL_CODE/):  python write_buy_explanations.py --data-dir <pack data dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from config import HORIZON
import model as model_mod
import predict as predict_mod

ROOT = Path(__file__).resolve().parent
DEFAULT_SUBMISSION_PATH = ROOT.parent / "submission" / "R4_predictions.csv"
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
DEFAULT_BUY_PATH = ROOT / "buy.csv"
DEFAULT_EXPLANATIONS_PATH = ROOT / "explanations.csv"
N_DRIVERS = 5


def build_tables(
    new_skus_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    model_bundle: dict,
    q: float,
    buy_ratios: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (buy_df, explanations_df) for new_skus_df using the saved model bundle."""
    import shap  # heavy import, only needed here

    settings = model_bundle["settings"]
    k, fallback = settings["k"], settings["use_confidence_fallback"]
    preds, details = predict_mod.predict_with_details(
        new_skus_df, model_bundle, q, k=k, use_confidence_fallback=fallback
    )
    cmp = submission_df.merge(preds, on=["sku_id", "week_number"], suffixes=("_sub", "_new"), validate="one_to_one")
    if len(cmp) != len(submission_df) or len(cmp) != len(preds) or not all(
        np.allclose(cmp[f"{c}_sub"], cmp[f"{c}_new"], rtol=0, atol=1e-9) for c in ("p10", "p50", "p90")
    ):
        raise ValueError("Saved artifacts do not reproduce the submission; refusing to write buy/explanations.")

    # Rebuild the exact inference feature table predict_with_details used, for SHAP.
    encoder, pool = model_bundle["encoder"], model_bundle["pool"]
    target_features, target_ids, _ = model_mod.build_sku_features(new_skus_df, encoder=encoder, mode="final")
    blends, _, _, _ = model_mod.compute_query_blends(
        new_skus_df, target_features, pool["features"], pool["sales"], pool["sku_ids"], encoder,
        float(model_bundle["conf_threshold"]), model_bundle["cat_avg"], k=k, mode="final",
        use_confidence_fallback=fallback,
    )
    X, _, keys = model_mod.build_training_table(
        target_ids, target_features, blends, sales=None, sim_feature_names=pool["feature_names"]
    )
    explainer = shap.TreeExplainer(model_bundle["models"][0.5])
    shap_values = explainer.shap_values(X)
    expected = float(np.ravel(explainer.expected_value)[0])

    ref = buy_ratios["reference"]
    p50_by_sku = preds.groupby("sku_id")["p50"].sum()
    low_by_sku = details.groupby("sku_id")["is_low_conf"].first().astype(bool)
    key_ids = keys["sku_id"].to_numpy()

    buy_rows, expl_rows = [], []
    for sku in new_skus_df["sku_id"]:
        p50_total = float(p50_by_sku[sku])
        low = bool(low_by_sku[sku])
        ratio = float(ref["low_conf_quantile"] if low else ref["global_quantile"])
        buy_rows.append({
            "sku_id": sku,
            "buy_qty": int(np.round(ratio * p50_total)),
            "p50_total": p50_total,
            "ratio_used": ratio,
            "is_low_conf": low,
        })

        mask = key_ids == sku
        contrib = pd.Series(0.5 * shap_values[mask].sum(axis=0), index=X.columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False, kind="mergesort").index).head(N_DRIVERS)
        row = {
            "sku_id": sku,
            "p50_total": p50_total,
            "analogue_blend_units": 0.5 * float(np.clip(X.loc[mask, "analogue_blend"], 0.0, None).sum()),
            "base_units": 0.5 * HORIZON * expected,
        }
        for i, (name, val) in enumerate(top.items(), 1):
            row[f"driver_{i}_name"] = name
            row[f"driver_{i}_units"] = float(val)
        row["other_drivers_units"] = float(contrib.sum() - top.sum())
        expl_rows.append(row)

    buy_df, expl_df = pd.DataFrame(buy_rows), pd.DataFrame(expl_rows)
    parts = expl_df[["analogue_blend_units", "base_units", "other_drivers_units"]].sum(axis=1) + expl_df[
        [f"driver_{i}_units" for i in range(1, N_DRIVERS + 1)]
    ].sum(axis=1)
    if not np.allclose(parts, expl_df["p50_total"], rtol=0, atol=1e-6):
        raise ValueError("explanations do not add up to p50_total (P50 clipped at 0 for some SKU?)")
    return buy_df, expl_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write buy.csv and explanations.csv from saved artifacts.")
    parser.add_argument("--data-dir", default=None, help="Pack data directory (same resolution as run.py).")
    parser.add_argument("--submission", default=str(DEFAULT_SUBMISSION_PATH))
    parser.add_argument("--model", default=str(DEFAULT_ARTIFACTS_DIR / "model_bundle.joblib"))
    parser.add_argument("--calibration", default=str(DEFAULT_ARTIFACTS_DIR / "calibration.json"))
    parser.add_argument("--buy-ratios", default=None, help="Default: buy_ratios.joblib beside --model.")
    parser.add_argument("--buy-out", default=str(DEFAULT_BUY_PATH))
    parser.add_argument("--explanations-out", default=str(DEFAULT_EXPLANATIONS_PATH))
    args = parser.parse_args(argv)

    import run as run_mod  # lazy: run.py imports this module for its hook

    try:
        paths = run_mod.resolve_data_paths(args.data_dir)
        new_skus_df = predict_mod.validate_new_skus_df(predict_mod.load_new_skus_table(paths["new_skus"]))
        submission_path = Path(args.submission)
        if not submission_path.is_file():
            raise FileNotFoundError(f"Submission not found: {submission_path}")
        submission_df = pd.read_csv(submission_path, dtype={"sku_id": str})
        model_path = Path(args.model)
        buy_ratios_path = Path(args.buy_ratios) if args.buy_ratios else model_path.parent / "buy_ratios.joblib"
        bundle = predict_mod.load_model_bundle(model_path)
        calibration = predict_mod.load_calibration_artifact(args.calibration)
        buy_ratios = predict_mod.load_buy_ratios(buy_ratios_path)
        predict_mod.validate_artifact_set(bundle, calibration, buy_ratios)
        q = predict_mod.load_calibration_offset(args.calibration)
        buy_df, expl_df = build_tables(new_skus_df, submission_df, bundle, q, buy_ratios)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: buy.csv / explanations.csv not written: {exc}", file=sys.stderr)
        return 1

    for df, out in ((buy_df, Path(args.buy_out)), (expl_df, Path(args.explanations_out))):
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, lineterminator="\n")
        print(f"Wrote {out} ({len(df)} SKUs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
