"""Tests for FULL_CODE/artifacts/summary.csv written by write_summary.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import write_summary  # noqa: E402


def test_summary_csv_matches_buy_csv_and_parity_headlines():
    summary_path = ROOT / "artifacts" / "summary.csv"
    buy_path = ROOT / "buy.csv"
    parity_path = REPO_ROOT / "web" / "PARITY.md"

    assert summary_path.is_file(), f"Missing {summary_path}"
    summary = pd.read_csv(summary_path, dtype={"sku_id": str})
    buy = pd.read_csv(buy_path, dtype={"sku_id": str})

    assert tuple(summary.columns) == write_summary.COLUMNS
    assert len(summary) == len(buy)
    assert summary["sku_id"].nunique() == len(summary)
    assert set(summary["sku_id"].str.strip()) == set(buy["sku_id"].astype(str).str.strip())

    # Headline numbers recorded in web/PARITY.md:
    #   expected 8-week units = 336,155 (336155.49)
    #   recommended buy units = 414,799
    parity_text = parity_path.read_text(encoding="utf-8")
    assert "336,155" in parity_text
    assert "414,799" in parity_text
    assert round(float(summary["p50_total"].sum())) == 336155
    assert int(summary["buy_qty"].sum()) == 414799
