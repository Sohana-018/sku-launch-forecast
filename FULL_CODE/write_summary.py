"""Write FULL_CODE/artifacts/summary.csv (one row per SKU).

Columns (exact):
  sku_id, p10_total, p50_total, p90_total, buy_qty, unsure_score

Totals sum p10/p50/p90 per sku_id from submission/R4_predictions.csv, buy_qty comes
from FULL_CODE/buy.csv, and unsure_score is computed via uncertainty.unsure_score()
exactly the way app.py computes it for the overview.

Usage (from FULL_CODE/):
  python write_summary.py
  python write_summary.py --data-dir <pack data dir> --output artifacts/summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import data as data_mod  # noqa: E402
import uncertainty  # noqa: E402

DEFAULT_SUBMISSION_PATH = ROOT_DIR / "submission" / "R4_predictions.csv"
DEFAULT_BUY_PATH = CODE_DIR / "buy.csv"
DEFAULT_OUTPUT_PATH = CODE_DIR / "artifacts" / "summary.csv"
COLUMNS = ("sku_id", "p10_total", "p50_total", "p90_total", "buy_qty", "unsure_score")


def build_summary_table(
    data_dir: Path,
    submission_path: Path = DEFAULT_SUBMISSION_PATH,
    buy_path: Path = DEFAULT_BUY_PATH,
) -> pd.DataFrame:
    """Build per-SKU summary table matching app.py's overview calculation."""
    preds_df = pd.read_csv(submission_path, dtype={"sku_id": str})
    preds_df["sku_id"] = preds_df["sku_id"].astype(str).str.strip()

    buy_df = pd.read_csv(buy_path, dtype={"sku_id": str})
    buy_df["sku_id"] = buy_df["sku_id"].astype(str).str.strip()

    new_skus_df = data_mod.load_new_skus(data_dir / "new_skus.csv")
    raw_hist = pd.read_csv(data_dir / "sku_attributes_history.csv", dtype={"sku_id": str})
    raw_sales = pd.read_csv(data_dir / "weekly_sales_history.csv", dtype={"sku_id": str})

    unc_scores_df, _ = uncertainty.unsure_score(
        new_skus_df=new_skus_df,
        history_df=raw_hist,
        weekly_sales_df=raw_sales,
        predictions_df=preds_df,
    )
    unc_scores_df = unc_scores_df.copy()
    unc_scores_df["sku_id"] = unc_scores_df["sku_id"].astype(str).str.strip()

    totals = (
        preds_df.groupby("sku_id", as_index=False)
        .agg(
            p10_total=("p10", "sum"),
            p50_total=("p50", "sum"),
            p90_total=("p90", "sum"),
        )
    )

    merged = (
        buy_df[["sku_id", "buy_qty"]]
        .drop_duplicates("sku_id", keep="first")
        .merge(totals, on="sku_id", how="inner")
        .merge(unc_scores_df[["sku_id", "unsure_score"]].drop_duplicates("sku_id", keep="first"), on="sku_id", how="inner")
    )
    if len(merged) != len(buy_df):
        raise ValueError(
            f"Summary merge row count mismatch: got {len(merged)}, expected {len(buy_df)} from {buy_path}"
        )

    out = merged[list(COLUMNS)].sort_values("sku_id", kind="mergesort").reset_index(drop=True)
    out["buy_qty"] = out["buy_qty"].astype(int)
    return out


def write_summary_csv(
    data_dir: str | Path | None = None,
    submission_path: str | Path = DEFAULT_SUBMISSION_PATH,
    buy_path: str | Path = DEFAULT_BUY_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Resolve data_dir, build summary table, and write CSV with LF line endings."""
    resolved = data_mod.resolve_data_dir(data_dir)
    df = build_summary_table(
        data_dir=resolved,
        submission_path=Path(submission_path),
        buy_path=Path(buy_path),
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, lineterminator="\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write artifacts/summary.csv (one row per SKU).")
    parser.add_argument("--data-dir", default=None, help="Optional path to competition data folder.")
    parser.add_argument("--submission", default=str(DEFAULT_SUBMISSION_PATH), help="Submission CSV path.")
    parser.add_argument("--buy-csv", default=str(DEFAULT_BUY_PATH), help="buy.csv path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output CSV path.")
    args = parser.parse_args(argv)

    try:
        out_path = write_summary_csv(
            data_dir=args.data_dir,
            submission_path=args.submission,
            buy_path=args.buy_csv,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"ERROR: could not write summary.csv: {exc}", file=sys.stderr)
        return 1
    print(f"summary        : wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
