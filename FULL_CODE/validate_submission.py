"""Validate a submission CSV by running pack/evaluate.py --check-only."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVALUATE_SCRIPT = ROOT / "pack" / "evaluate.py"
DEFAULT_SUBMISSION = str(ROOT / "submission" / "R4_predictions.csv")


def _count_rows_and_skus(csv_path: Path) -> tuple[int, int]:
    """Return (row_count, sku_count) if csv_path is readable, else (0, 0)."""
    try:
        df = pd.read_csv(csv_path, dtype={"sku_id": str})
    except Exception:
        return 0, 0
    df.columns = [str(c).strip() for c in df.columns]
    row_count = int(len(df))
    if "sku_id" not in df.columns:
        return row_count, 0
    skus = df["sku_id"].dropna().astype(str).str.strip()
    skus = skus[~skus.isin(["", "nan", "None"])]
    return row_count, int(skus.nunique())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate R4 submission CSV via pack/evaluate.py --check-only."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=DEFAULT_SUBMISSION,
        help=f"Path to submission CSV (default: {DEFAULT_SUBMISSION})",
    )
    args = parser.parse_args(argv)
    csv_path = Path(args.csv_path)

    proc = subprocess.run(
        [sys.executable, str(EVALUATE_SCRIPT), "--submission", str(csv_path), "--check-only"],
        capture_output=True,
        text=True,
    )
    passed = proc.returncode == 0
    rows, skus = _count_rows_and_skus(csv_path)

    print("PASS" if passed else "FAIL")
    print(f"Rows: {rows}")
    print(f"SKUs: {skus}")

    if not passed:
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        return 1

    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
