"""Score one or more submission CSVs against pack/data/dev_truth.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from config import (
    ALPHA,
    HORIZON,
    K_INTERVAL,
    TARGET_COVERAGE,
    TOL,
    W_COVERAGE,
    W_INTERVAL,
    W_WAPE,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRUTH = ROOT / "pack" / "data" / "dev_truth.csv"

REQUIRED_SUB = ["sku_id", "week_number", "p10", "p50", "p90"]
REQUIRED_TRUTH = ["sku_id", "week_number", "week_start", "cluster_id", "actual_units"]


def _fail(msg: str, header: str = "SUBMISSION FORMAT ERROR") -> None:
    print(f"\n{header}\n" + "-" * len(header), file=sys.stderr)
    print(msg, file=sys.stderr)
    sys.exit(2)


def _read_csv(path: str | Path, what: str) -> pd.DataFrame:
    hdr = "TRUTH FILE ERROR" if what == "truth" else "SUBMISSION FORMAT ERROR"
    try:
        return pd.read_csv(path, dtype={"sku_id": str, "cluster_id": str})
    except FileNotFoundError:
        _fail(f"Could not find the {what} file: {path}", hdr)
    except Exception as exc:
        _fail(f"Could not read the {what} file {path} as CSV ({type(exc).__name__}: {exc}).", hdr)
    raise AssertionError


def _check_numeric(df: pd.DataFrame, col: str, what: str) -> pd.Series:
    hdr = "TRUTH FILE ERROR" if what == "truth" else "SUBMISSION FORMAT ERROR"
    v = pd.to_numeric(df[col], errors="coerce")
    bad = v.isna() | ~np.isfinite(v.astype(float))
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy())[:5] + 2).tolist()
        _fail(
            f"Column '{col}' in the {what} must contain numbers only. Problem at CSV line(s) {rows}.",
            hdr,
        )
    return v.astype(float)


def validate_submission(sub: pd.DataFrame) -> pd.DataFrame:
    """Validate submission format matching pack/evaluate.py."""
    sub.columns = [str(c).strip() for c in sub.columns]
    missing = [c for c in REQUIRED_SUB if c not in sub.columns]
    if missing:
        _fail(f"The submission is missing column(s): {missing}.")
    if len(sub) == 0:
        _fail("The submission has a header but no rows.")
    sub = sub.copy()
    sub["sku_id"] = sub["sku_id"].astype(str).str.strip()
    if (sub["sku_id"].isin(["", "nan", "None"])).any():
        _fail("Some rows have an empty sku_id.")
    wk = pd.to_numeric(sub["week_number"], errors="coerce").astype(float)
    bad_wk = wk.isna() | ~np.isfinite(wk) | (wk != np.round(wk))
    if bad_wk.any():
        rows = (np.flatnonzero(bad_wk.to_numpy())[:5] + 2).tolist()
        _fail(f"week_number must be a whole number 1..{HORIZON}. Problem at CSV line(s) {rows}.")
    sub["week_number"] = wk.astype(int)
    out_rng = ~sub["week_number"].between(1, HORIZON)
    if out_rng.any():
        rows = (np.flatnonzero(out_rng.to_numpy())[:5] + 2).tolist()
        _fail(f"week_number must be between 1 and {HORIZON}. Problem at CSV line(s) {rows}.")
    for col in ("p10", "p50", "p90"):
        sub[col] = _check_numeric(sub, col, "submission")
        neg = sub[col] < 0
        if neg.any():
            rows = (np.flatnonzero(neg.to_numpy())[:5] + 2).tolist()
            _fail(f"Column '{col}' must be >= 0. Problem at CSV line(s) {rows}.")
    order = (sub["p10"] > sub["p50"] + TOL) | (sub["p50"] > sub["p90"] + TOL)
    if order.any():
        rows = (np.flatnonzero(order.to_numpy())[:5] + 2).tolist()
        _fail(f"Every row needs p10 <= p50 <= p90. Problem at CSV line(s) {rows}.")
    dup = sub.duplicated(["sku_id", "week_number"], keep=False)
    if dup.any():
        ex = sub.loc[dup, ["sku_id", "week_number"]].drop_duplicates().head(5).values.tolist()
        _fail(f"Duplicate (sku_id, week_number) pairs found, e.g. {ex}.")
    return sub[REQUIRED_SUB]


def load_truth(path: str | Path) -> pd.DataFrame:
    """Load and validate truth CSV matching pack/evaluate.py."""
    tr = _read_csv(path, "truth")
    missing = [c for c in REQUIRED_TRUTH if c not in tr.columns]
    if missing:
        _fail(f"The truth file is missing column(s) {missing}.", "TRUTH FILE ERROR")
    tr["sku_id"] = tr["sku_id"].astype(str).str.strip()
    wk = pd.to_numeric(tr["week_number"], errors="coerce").astype(float)
    if (wk.isna() | ~np.isfinite(wk)).any():
        _fail("The truth file has non-numeric week_number values.", "TRUTH FILE ERROR")
    tr["week_number"] = wk.astype(int)
    tr["actual_units"] = _check_numeric(tr, "actual_units", "truth")
    return tr


def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Exact interval score formula copied from pack/evaluate.py."""
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def score(sub: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Exact scoring formulas copied from pack/evaluate.py."""
    nat = truth.groupby(["sku_id", "week_number"], as_index=False)["actual_units"].sum()
    m = nat.merge(sub, on=["sku_id", "week_number"], how="left")
    m[["p10", "p50", "p90"]] = m[["p10", "p50", "p90"]].fillna(0.0)
    y = m["actual_units"].to_numpy()
    p10, p50, p90 = (m[c].to_numpy() for c in ("p10", "p50", "p90"))
    tot = y.sum()
    ybar = y.mean()
    wape = float(np.abs(y - p50).sum() / tot) if tot > 0 else float("nan")
    cover = float(np.mean((y >= p10) & (y <= p90)))
    sis = float(interval_score(p10, p90, y).mean() / ybar) if ybar > 0 else float("nan")
    c_wape = 1.0 - min(wape, 1.0)
    c_cov = max(0.0, 1.0 - abs(cover - TARGET_COVERAGE) / TARGET_COVERAGE)
    c_int = 1.0 - min(sis / K_INTERVAL, 1.0)
    primary = W_WAPE * c_wape + W_COVERAGE * c_cov + W_INTERVAL * c_int
    return {
        "wape": wape,
        "coverage": cover,
        "primary_score": primary,
        "n_scored_skus": int(m["sku_id"].nunique()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare submission CSVs against pack/data/dev_truth.csv."
    )
    parser.add_argument(
        "submissions",
        nargs="+",
        help="One or more submission CSV paths.",
    )
    parser.add_argument(
        "--truth",
        default=str(DEFAULT_TRUTH),
        help=f"Truth CSV path (default: {DEFAULT_TRUTH})",
    )
    args = parser.parse_args(argv)

    truth = load_truth(args.truth)
    names = [Path(p).name for p in args.submissions]
    labels = names if len(set(names)) == len(names) else args.submissions

    rows = []
    for label, sub_path in zip(labels, args.submissions):
        sub = validate_submission(_read_csv(sub_path, "submission"))
        res = score(sub, truth)
        rows.append((label, res["wape"], res["coverage"], res["primary_score"], res["n_scored_skus"]))

    name_w = max(len("file"), *(len(r[0]) for r in rows))
    print(f"{'file':<{name_w}}  {'wape':>8}  {'coverage':>8}  {'primary':>8}  {'skus':>5}")
    for label, wape, cover, primary, n_skus in rows:
        print(f"{label:<{name_w}}  {wape:8.4f}  {cover:8.4f}  {primary:8.4f}  {n_skus:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
