"""Write least_confident_10.csv: the 10 new SKUs we are least sure about, for the presentation.

Reads existing files only (no retraining):
  - new_skus.csv, the full history attributes and weekly_sales_history.csv (resolved like run.py)
  - the committed ../submission/R4_predictions.csv (used as predictions_df and for p50_total)
  - artifacts/model_bundle.joblib + calibration.json, only to read each SKU's is_low_conf flag
    via predict.predict_with_details() (the re-inference must reproduce the submission)
  - buy.csv, to cross-check p50_total and is_low_conf

The score itself comes from uncertainty.unsure_score() (B's file, called unchanged).

Usage (from FULL_CODE/):
  python write_least_confident.py --data-dir <pack data dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from config import K_NEIGHBOURS, UNCERTAINTY_WEIGHTS
import predict as predict_mod
import uncertainty

ROOT = Path(__file__).resolve().parent
DEFAULT_SUBMISSION_PATH = ROOT.parent / "submission" / "R4_predictions.csv"
DEFAULT_MODEL_PATH = ROOT / "artifacts" / "model_bundle.joblib"
DEFAULT_CALIBRATION_PATH = ROOT / "artifacts" / "calibration.json"
DEFAULT_BUY_PATH = ROOT / "buy.csv"
DEFAULT_OUTPUT_PATH = ROOT / "least_confident_10.csv"

OUTPUT_COLUMNS = ["sku_id", "unsure_score", "p50_total", "is_low_conf", "reason", "reason_1", "reason_2"]
SIGNALS = ("distance", "disagreement", "range_width", "unseen")  # fixed order breaks ties
HIGH_SIGNAL = 0.75  # component value treated as "high" in the disagreement report
TOP_N = 10

PHRASES = {
    "distance": "closest past launch is far from this product",
    "disagreement": "similar past launches sold very different amounts",
    "range_width": "forecast range is wide for its size",
}


def _unseen_phrase(row: pd.Series) -> str:
    parts = []
    if bool(row.get("unseen_colour", False)):
        parts.append(f"colour {row['colour']}")
    if bool(row.get("unseen_material", False)):
        parts.append(f"material {row['material']}")
    if not parts:
        return "an attribute never seen before"
    return " and ".join(parts) + " never seen before"


def strongest_signals(row: pd.Series, n: int = 2) -> list[str]:
    """The n signals contributing most to the score (weight x component), ties in SIGNALS order."""
    contrib = [(UNCERTAINTY_WEIGHTS[s] * float(row[s]), -i, s) for i, s in enumerate(SIGNALS)]
    contrib.sort(reverse=True)
    return [s for _, _, s in contrib[:n]]


def build_reason_parts(row: pd.Series) -> tuple[str, str]:
    """Return the two strongest signal explanations as standalone capitalized sentences."""
    phrases = [
        _unseen_phrase(row) if s == "unseen" else PHRASES[s]
        for s in strongest_signals(row)
    ]
    return tuple(f"{p[0].upper()}{p[1:]}." for p in phrases)  # type: ignore[return-value]


def build_reason(row: pd.Series) -> str:
    phrases = [
        _unseen_phrase(row) if s == "unseen" else PHRASES[s]
        for s in strongest_signals(row)
    ]
    text = "; ".join(phrases) + "."
    return text[0].upper() + text[1:]


def build_least_confident(
    new_skus_df: pd.DataFrame,
    history_df: pd.DataFrame,
    weekly_sales_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    low_conf: pd.Series,
    k: int = K_NEIGHBOURS,
    n: int = TOP_N,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (least-confident table, the full scored rows of those SKUs)."""
    scores, is_partial = uncertainty.unsure_score(
        new_skus_df, history_df, weekly_sales_df, predictions_df=submission_df, k=k
    )
    if is_partial:
        raise ValueError("unsure_score returned is_partial=True; range width must be included")

    # unsure_score already sorts by (unsure_score desc, sku_id asc); re-sort to be explicit.
    top = scores.sort_values(["unsure_score", "sku_id"], ascending=[False, True]).head(n).copy()
    p50_total = submission_df.groupby("sku_id")["p50"].sum()
    missing = [s for s in top["sku_id"] if s not in p50_total.index or s not in low_conf.index]
    if missing:
        raise ValueError(f"No submission rows or is_low_conf flag for: {missing}")

    top["p50_total"] = top["sku_id"].map(p50_total)
    top["is_low_conf"] = top["sku_id"].map(low_conf).astype(bool)
    top["reason"] = top.apply(build_reason, axis=1)
    reason_pairs = top.apply(build_reason_parts, axis=1)
    top["reason_1"] = [pair[0] for pair in reason_pairs]
    top["reason_2"] = [pair[1] for pair in reason_pairs]

    table = pd.DataFrame({
        "sku_id": top["sku_id"].astype(str),
        "unsure_score": top["unsure_score"].astype(float).round(1),
        "p50_total": top["p50_total"].astype(float).round(0).astype(int),
        "is_low_conf": top["is_low_conf"],
        "reason": top["reason"],
        "reason_1": top["reason_1"],
        "reason_2": top["reason_2"],
    }).reset_index(drop=True)
    if table.isna().any().any():
        raise ValueError("least-confident table contains missing values")
    return table, top.reset_index(drop=True)


def disagreement_report(top: pd.DataFrame, mean_dist: pd.Series | None = None, threshold: float | None = None) -> list[str]:
    """Lines explaining SKUs in the top list that the is_low_conf flag does not mark."""
    unflagged = top[~top["is_low_conf"].astype(bool)]
    if unflagged.empty:
        return [f"Flag and score agree: all {len(top)} are is_low_conf == True."]
    lines = [
        f"Flag and score disagree for {len(unflagged)} of {len(top)}: {', '.join(unflagged['sku_id'])}",
        "(is_low_conf uses only the mean analogue distance against the 75th-percentile threshold; "
        "unsure_score also uses disagreement, range width and unseen attributes.)",
    ]
    for _, row in unflagged.iterrows():
        high = [f"{s}={float(row[s]):.2f}" for s in SIGNALS if float(row[s]) >= HIGH_SIGNAL]
        dist_txt = ""
        if mean_dist is not None and threshold is not None and row["sku_id"] in mean_dist.index:
            dist_txt = f"; mean analogue distance {mean_dist[row['sku_id']]:.3f} vs flag threshold {threshold:.3f}"
        lines.append(
            f"  {row['sku_id']}: high signals: {', '.join(high) if high else 'none >= 0.75'}{dist_txt}"
        )
    return lines


def _model_low_conf(
    new_skus_df: pd.DataFrame, submission_df: pd.DataFrame, model_path: Path, calibration_path: Path
) -> tuple[pd.Series, pd.Series, float]:
    """is_low_conf per SKU from the saved model (no training); the re-inference must match the submission."""
    bundle = predict_mod.load_model_bundle(model_path)
    calibration = predict_mod.load_calibration_artifact(calibration_path)
    _, settings = predict_mod.validate_artifact_pair(bundle, calibration)
    q = predict_mod.load_calibration_offset(calibration_path)
    preds, details = predict_mod.predict_with_details(
        new_skus_df, bundle, q, k=settings["k"], use_confidence_fallback=settings["use_confidence_fallback"]
    )
    cmp = submission_df.merge(preds, on=["sku_id", "week_number"], suffixes=("_sub", "_new"), validate="one_to_one")
    if len(cmp) != len(submission_df) or len(cmp) != len(preds) or not all(
        np.allclose(cmp[f"{c}_sub"], cmp[f"{c}_new"], rtol=0, atol=1e-9) for c in ("p10", "p50", "p90")
    ):
        raise ValueError("Saved model does not reproduce the submission; is_low_conf would not match it.")
    per_sku = details.groupby("sku_id")
    return per_sku["is_low_conf"].first().astype(bool), per_sku["mean_dist"].first(), float(bundle["conf_threshold"])


def check_against_buy_csv(table_all: pd.DataFrame, buy_path: Path) -> str:
    """Compare p50_total and is_low_conf for every new SKU with buy.csv. Raises on any disagreement.

    table_all has columns sku_id, p50_total (unrounded), is_low_conf for all new SKUs. A buy.csv
    covering none of these SKUs belongs to another dataset and is skipped with a note.
    """
    if not buy_path.is_file():
        return f"buy.csv cross-check skipped: {buy_path} not found"
    buy = pd.read_csv(buy_path, dtype={"sku_id": str})
    missing_cols = [c for c in ("sku_id", "p50_total", "is_low_conf") if c not in buy.columns]
    if missing_cols:
        raise ValueError(f"buy.csv is missing column(s): {missing_cols}")
    ours = table_all.set_index("sku_id")
    overlap = ours.index.intersection(buy["sku_id"])
    if len(overlap) == 0:
        return "buy.csv cross-check skipped: it covers none of these SKUs (different dataset)"
    if len(overlap) != len(ours) or len(buy) != len(ours):
        raise ValueError(f"buy.csv covers {len(overlap)} of {len(ours)} new SKUs ({len(buy)} rows)")
    b = buy.set_index("sku_id").loc[ours.index]
    buy_flag = b["is_low_conf"].astype(str).str.strip().str.lower() == "true"
    bad_p50 = ours.index[~np.isclose(ours["p50_total"].astype(float), b["p50_total"].astype(float), rtol=0, atol=1e-6)]
    bad_flag = ours.index[ours["is_low_conf"].astype(bool).to_numpy() != buy_flag.to_numpy()]
    if len(bad_p50) or len(bad_flag):
        raise ValueError(
            f"buy.csv disagrees: p50_total differs for {list(bad_p50)[:10]}, "
            f"is_low_conf differs for {list(bad_flag)[:10]}"
        )
    return f"buy.csv cross-check passed: p50_total and is_low_conf match for all {len(ours)} SKUs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write least_confident_10.csv from unsure_score (no training).")
    parser.add_argument("--data-dir", default=None, help="Pack data directory (same resolution as run.py).")
    parser.add_argument("--submission", default=str(DEFAULT_SUBMISSION_PATH))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION_PATH))
    parser.add_argument("--buy-csv", default=str(DEFAULT_BUY_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args(argv)

    import run as run_mod  # lazy: run.py imports this module for its hook

    try:
        paths = run_mod.resolve_data_paths(args.data_dir)
        new_skus_df = predict_mod.validate_new_skus_df(predict_mod.load_new_skus_table(paths["new_skus"]))
        history_df = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
        weekly_sales_df = pd.read_csv(paths["weekly_sales_history"])
        submission_path = Path(args.submission)
        if not submission_path.is_file():
            raise FileNotFoundError(f"Submission not found: {submission_path}")
        submission_df = pd.read_csv(submission_path, dtype={"sku_id": str})

        low_conf, mean_dist, threshold = _model_low_conf(
            new_skus_df, submission_df, Path(args.model), Path(args.calibration)
        )
        all_skus = pd.DataFrame({"sku_id": low_conf.index})
        all_skus["p50_total"] = all_skus["sku_id"].map(submission_df.groupby("sku_id")["p50"].sum())
        all_skus["is_low_conf"] = all_skus["sku_id"].map(low_conf)
        buy_note = check_against_buy_csv(all_skus, Path(args.buy_csv))

        table, top = build_least_confident(new_skus_df, history_df, weekly_sales_df, submission_df, low_conf)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: least_confident_10.csv not written: {exc}", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")

    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(table.to_string(index=False))
    print(buy_note)
    for line in disagreement_report(top, mean_dist, threshold):
        print(line)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
