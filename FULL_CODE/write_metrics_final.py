"""Write artifacts/metrics_final.json: the single source for final numbers in the README and slides.

Reads existing outputs only (no retraining):
  - artifacts/dev_holdout.json, artifacts/calibration.json, artifacts/R4_dev_predictions.csv
  - the pack's dev_truth.csv (summed to national per sku_id/week_number, as run.py does)
  - ../submission/baseline/R4_dev_predictions.csv (organizers' baseline on dev), if present
  - artifacts/model_bundle.joblib + new_skus.csv, only to count low-confidence new SKUs

All metrics come from calibrate.interval_metrics(), the same function run.py reports with.

Usage (from FULL_CODE/):
  python write_metrics_final.py --data-dir <pack data dir>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import calibrate
import predict as predict_mod
import run as run_mod

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
DEFAULT_BASELINE_DEV_PATH = DEFAULT_ARTIFACTS_DIR / "baseline" / "R4_dev_predictions.csv"
DEFAULT_SUBMISSION_PATH = ROOT.parent / "submission" / "R4_predictions.csv"

METRIC_FIELDS = ("wape", "coverage", "coverage_error", "scaled_interval_score", "primary_score")
PRED_COLUMNS = ("sku_id", "week_number", "p10", "p50", "p90")
DECIMALS = 4

CONFIDENCE_FALLBACK_TEST = {
    "source": (
        "Measured on 2026-12-17 from two full run.py runs (branch C/tie-fix, after the stable "
        "neighbour tie-break), identical except for --confidence-fallback; metrics are dev holdout 'holdout_after' and the same "
        "calibrate.interval_metrics() on the low-confidence dev SKUs only. Hard-coded, not recomputed."
    ),
    "overall_primary_score": {"off": 0.6747, "on": 0.6704},
    "low_conf_subset": {"n_dev_skus": 15, "primary_score": {"off": 0.6989, "on": 0.6145}},
    "q": {"off": 0.036941, "on": 0.099699},
    "decision": "off",
}


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _pick_metrics(metrics: dict, source: str) -> dict:
    """Select the reported metric fields, rounded; fail on missing or non-finite values."""
    out = {}
    for key in METRIC_FIELDS:
        val = metrics.get(key)
        if val is None or not math.isfinite(float(val)):
            raise ValueError(f"{source}: metric {key!r} is missing or non-finite ({val!r})")
        out[key] = _round(val)
    return out


def _assert_finite(obj, path: str = "metrics_final") -> None:
    """Fail loudly if any NaN or inf appears anywhere in the output."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        raise ValueError(f"Non-finite value at {path}: {obj!r}")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _join_truth(preds: pd.DataFrame, truth: pd.DataFrame, source: str) -> pd.DataFrame:
    """Join predictions 1:1 to national dev actuals; every dev SKU-week must be present."""
    missing = [c for c in PRED_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"{source} is missing column(s): {missing}")
    work = preds.copy()
    work["sku_id"] = work["sku_id"].astype(str).str.strip()
    work["week_number"] = work["week_number"].astype(int)
    merged = truth.merge(work, on=["sku_id", "week_number"], how="left", validate="one_to_one")
    if merged[["p10", "p50", "p90"]].isna().any().any():
        raise ValueError(f"{source} does not cover every dev_truth SKU-week")
    if len(work) != len(truth):
        raise ValueError(f"{source} has {len(work)} rows; dev_truth has {len(truth)} SKU-weeks")
    return merged


def five_worst_dev_skus(merged: pd.DataFrame, n: int = 5) -> list[dict]:
    """Dev SKUs with the largest 8-week absolute error |sum(p50) - sum(actual)|."""
    work = merged.copy()
    work["inside"] = (work["actual_units"] >= work["p10"]) & (work["actual_units"] <= work["p90"])
    agg = work.groupby("sku_id").agg(
        predicted_total=("p50", "sum"),
        actual_total=("actual_units", "sum"),
        inside_band_share=("inside", "mean"),
        is_low_conf=("is_low_conf", "first"),
    )
    agg["error"] = (agg["predicted_total"] - agg["actual_total"]).abs()
    agg = agg.reset_index().sort_values(["error", "sku_id"], ascending=[False, True]).head(n)
    return [
        {
            "sku_id": str(r.sku_id),
            "predicted_total": _round(r.predicted_total),
            "actual_total": _round(r.actual_total),
            "error": _round(r.error),
            "is_low_conf": bool(str(r.is_low_conf).strip().lower() == "true"),
            "inside_band_share": _round(r.inside_band_share),
        }
        for r in agg.itertuples(index=False)
    ]


def _baseline_section(baseline_path: Path, truth: pd.DataFrame) -> dict:
    if not baseline_path.is_file():
        return {"skipped": True, "note": f"baseline dev predictions not found at {baseline_path}"}
    try:
        merged = _join_truth(pd.read_csv(baseline_path, dtype={"sku_id": str}), truth, "baseline dev predictions")
    except ValueError as exc:
        return {"skipped": True, "note": f"baseline dev predictions not scored: {exc}"}
    try:
        source = baseline_path.resolve().relative_to(ROOT.parent).as_posix()
    except ValueError:
        source = baseline_path.name
    return {
        "source": source,
        "n_dev_skus": int(merged["sku_id"].nunique()),
        "metrics": _pick_metrics(calibrate.interval_metrics(merged), "organizers_baseline_dev"),
    }


def _low_conf_new_skus(artifacts_dir: Path, data_dir: Path, submission_path: Path, q: float) -> dict | None:
    """Count low-confidence new SKUs by re-running inference with the saved bundle (no training).

    Returns None (section omitted) when the bundle or new_skus.csv is unavailable. The count is
    only reported if the re-inference reproduces the committed submission.
    """
    bundle_path = artifacts_dir / "model_bundle.joblib"
    new_skus_path = data_dir / "new_skus.csv"
    if not bundle_path.is_file() or not new_skus_path.is_file() or not submission_path.is_file():
        return None
    bundle = predict_mod.load_model_bundle(bundle_path)
    settings = bundle["settings"]
    new_skus = predict_mod.load_new_skus_table(new_skus_path)
    preds, details = predict_mod.predict_with_details(
        new_skus,
        bundle,
        q,
        k=settings["k"],
        use_confidence_fallback=settings["use_confidence_fallback"],
    )
    committed = pd.read_csv(submission_path, dtype={"sku_id": str})
    cmp = committed.merge(preds, on=["sku_id", "week_number"], suffixes=("_sub", "_new"), validate="one_to_one")
    if len(cmp) != len(committed) or len(cmp) != len(preds) or not all(
        np.allclose(cmp[f"{c}_sub"], cmp[f"{c}_new"], rtol=0, atol=1e-9) for c in ("p10", "p50", "p90")
    ):
        raise ValueError(
            "Saved model bundle does not reproduce the committed submission; refusing to report "
            "low_conf_new_skus from mismatched artifacts."
        )
    flags = details.groupby("sku_id")["is_low_conf"].first()
    return {
        "n_low_conf": int(flags.sum()),
        "n_new_skus": int(len(flags)),
        "source": "artifacts/model_bundle.joblib re-inference, verified equal to submission/R4_predictions.csv",
    }


def build_metrics(
    data_dir: str | Path | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    baseline_path: str | Path = DEFAULT_BASELINE_DEV_PATH,
    submission_path: str | Path = DEFAULT_SUBMISSION_PATH,
) -> dict:
    artifacts_dir = Path(artifacts_dir)
    resolved_data_dir = run_mod.resolve_data_dir(data_dir)
    dev = _read_json(artifacts_dir / "dev_holdout.json")
    cal = _read_json(artifacts_dir / "calibration.json")
    truth = run_mod._national_dev_actuals(resolved_data_dir / "dev_truth.csv")

    dev_preds_path = artifacts_dir / "R4_dev_predictions.csv"
    if not dev_preds_path.is_file():
        raise FileNotFoundError(f"Required input not found: {dev_preds_path}")
    dev_merged = _join_truth(pd.read_csv(dev_preds_path, dtype={"sku_id": str}), truth, "R4_dev_predictions.csv")
    if "is_low_conf" not in dev_merged.columns:
        raise ValueError("R4_dev_predictions.csv is missing column 'is_low_conf'")

    # The dev predictions CSV must reproduce dev_holdout.json's holdout_after exactly.
    recomputed = calibrate.interval_metrics(dev_merged)
    for key in METRIC_FIELDS:
        if not np.isclose(recomputed[key], dev["holdout_after"][key], rtol=0, atol=1e-9):
            raise ValueError(
                f"R4_dev_predictions.csv gives {key}={recomputed[key]!r} but dev_holdout.json holdout_after "
                f"has {dev['holdout_after'][key]!r}; artifacts are from different runs."
            )

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "FULL_CODE/write_metrics_final.py",
        "run_ids": {"dev_holdout": dev.get("run_id"), "calibration": cal.get("run_id")},
        "dev_holdout": {
            "n_train_skus": int(dev["n_train_skus"]),
            "n_dev_skus": int(dev["n_dev_skus"]),
            "train_cutoff": dev["train_cutoff"],
            "q": round(float(dev["q"]), 6),
            "holdout_before": _pick_metrics(dev["holdout_before"], "dev_holdout.holdout_before"),
            "holdout_after": _pick_metrics(dev["holdout_after"], "dev_holdout.holdout_after"),
        },
        "train_oof": {
            "q": round(float(cal["q"]), 6),
            "before": _pick_metrics(cal["before"], "calibration.before"),
            "after": _pick_metrics(cal["after"], "calibration.after"),
            "cross_fitted_oof_after": _pick_metrics(cal["cross_fitted_oof_after"], "calibration.cross_fitted_oof_after"),
        },
        "organizers_baseline_dev": _baseline_section(Path(baseline_path), truth),
        "confidence_fallback_test": CONFIDENCE_FALLBACK_TEST,
        "five_worst_dev_skus": five_worst_dev_skus(dev_merged),
    }
    low_conf = _low_conf_new_skus(artifacts_dir, resolved_data_dir, Path(submission_path), float(cal["q"]))
    if low_conf is not None:
        metrics["low_conf_new_skus"] = low_conf

    _assert_finite(metrics)
    return metrics


def write_metrics(metrics: dict, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write artifacts/metrics_final.json from existing artifacts.")
    parser.add_argument("--data-dir", default=None, help="Pack data directory (same resolution as run.py).")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--baseline-dev", default=str(DEFAULT_BASELINE_DEV_PATH))
    parser.add_argument("--submission", default=str(DEFAULT_SUBMISSION_PATH))
    parser.add_argument("--output", default=None, help="Default: <artifacts-dir>/metrics_final.json")
    args = parser.parse_args(argv)

    try:
        metrics = build_metrics(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            baseline_path=args.baseline_dev,
            submission_path=args.submission,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out = write_metrics(metrics, args.output or Path(args.artifacts_dir) / "metrics_final.json")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
