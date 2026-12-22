"""Tests for write_least_confident.py with tiny fake inputs (unsure_score stubbed)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uncertainty  # noqa: E402
import write_least_confident as wlc  # noqa: E402

N_SKUS = 12


def _fake_scores() -> pd.DataFrame:
    rows = []
    for i in range(N_SKUS):
        rows.append({
            "sku_id": f"SKU-{i:02d}",
            "colour": "Lilac",
            "material": "Velvet",
            "distance": 0.1,
            "disagreement": 0.1,
            "range_width": 0.1,
            "unseen": 0.0,
            "unseen_colour": False,
            "unseen_material": False,
            "unsure_score": float(90 - 5 * i),
        })
    df = pd.DataFrame(rows)
    # SKU-00: distance + disagreement strongest
    df.loc[0, ["distance", "disagreement"]] = [0.9, 0.8]
    # SKU-01: range width (0.30 x 0.9) beats distance (0.25 x 0.9); unseen colour second
    df.loc[1, ["range_width", "distance", "unseen", "unseen_colour"]] = [0.9, 0.2, 1.0, True]
    # SKU-02: unseen material strongest, then disagreement
    df.loc[2, ["unseen", "unseen_material", "disagreement"]] = [1.0, True, 0.7]
    # ties on score are broken by sku_id: SKU-10 and SKU-11 share a score
    df.loc[11, "unsure_score"] = df.loc[10, "unsure_score"]
    return df


def _fake_submission() -> pd.DataFrame:
    return pd.DataFrame([
        {"sku_id": f"SKU-{i:02d}", "week_number": wk, "p10": 5.0, "p50": 10.0 + i, "p90": 20.0 + i}
        for i in range(N_SKUS)
        for wk in range(1, 9)
    ])


def _low_conf() -> pd.Series:
    # SKU-00 and SKU-03 are high on the score but not flagged
    return pd.Series({f"SKU-{i:02d}": i not in (0, 3) for i in range(N_SKUS)})


@pytest.fixture
def stubbed_scores(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def _stub(new_skus_df, history_df, weekly_sales_df, predictions_df=None, k=5):
        calls.append(predictions_df)
        return _fake_scores().sample(frac=1.0, random_state=1), False

    monkeypatch.setattr(uncertainty, "unsure_score", _stub)
    monkeypatch.setattr(
        wlc,
        "UNCERTAINTY_WEIGHTS",
        {"distance": 0.25, "disagreement": 0.25, "range_width": 0.30, "unseen": 0.20},
    )
    return calls


def test_writes_ten_rows_with_columns_and_two_strongest_signals(stubbed_scores, tmp_path: Path):
    table, top = wlc.build_least_confident(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), _fake_submission(), _low_conf()
    )
    assert stubbed_scores[0] is not None  # predictions passed, so range width is included
    out = tmp_path / "least_confident_10.csv"
    table.to_csv(out, index=False, lineterminator="\n")
    written = pd.read_csv(out)

    assert list(written.columns) == wlc.OUTPUT_COLUMNS
    assert len(written) == 10
    assert not written.isna().any().any()
    assert written["unsure_score"].is_monotonic_decreasing
    # tie on score broken by sku_id; SKU-11 (same score as SKU-10) is the 11th and dropped
    assert written["sku_id"].tolist() == [f"SKU-{i:02d}" for i in range(10)]
    assert written.loc[0, "p50_total"] == 80  # 8 weeks x 10.0
    assert written.loc[0, "is_low_conf"] == False  # noqa: E712

    reasons = dict(zip(written["sku_id"], written["reason"]))
    assert reasons["SKU-00"] == (
        "Closest past launch is far from this product; similar past launches sold very different amounts."
    )
    assert reasons["SKU-01"] == "Forecast range is wide for its size; colour Lilac never seen before."
    assert reasons["SKU-02"] == "Material Velvet never seen before; similar past launches sold very different amounts."
    assert all(r.count(";") == 1 for r in written["reason"])
    assert written.loc[0, "reason_1"] == "Closest past launch is far from this product."
    assert written.loc[0, "reason_2"] == "Similar past launches sold very different amounts."
    assert written.loc[1, "reason_1"] == "Forecast range is wide for its size."
    assert written.loc[1, "reason_2"] == "Colour Lilac never seen before."


def test_reports_flag_score_disagreement(stubbed_scores):
    _, top = wlc.build_least_confident(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), _fake_submission(), _low_conf()
    )
    mean_dist = pd.Series({"SKU-00": 1.2, "SKU-03": 0.9})
    lines = wlc.disagreement_report(top, mean_dist, threshold=1.5)
    assert lines[0] == "Flag and score disagree for 2 of 10: SKU-00, SKU-03"
    sku0 = next(line for line in lines if line.strip().startswith("SKU-00"))
    assert "distance=0.90" in sku0 and "disagreement=0.80" in sku0
    assert "1.200 vs flag threshold 1.500" in sku0
    sku3 = next(line for line in lines if line.strip().startswith("SKU-03"))
    assert "none >= 0.75" in sku3

    all_flagged = top.assign(is_low_conf=True)
    assert wlc.disagreement_report(all_flagged)[0].startswith("Flag and score agree")


def test_partial_score_and_buy_csv_disagreement_fail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(uncertainty, "unsure_score", lambda *a, **k: (_fake_scores(), True))
    with pytest.raises(ValueError, match="is_partial"):
        wlc.build_least_confident(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), _fake_submission(), _low_conf())

    ours = pd.DataFrame({"sku_id": ["A", "B"], "p50_total": [10.0, 20.0], "is_low_conf": [False, True]})
    buy = tmp_path / "buy.csv"
    ours.to_csv(buy, index=False)
    assert "passed" in wlc.check_against_buy_csv(ours, buy)
    ours.assign(p50_total=[10.0, 21.0]).to_csv(buy, index=False)
    with pytest.raises(ValueError, match="p50_total differs for \\['B'\\]"):
        wlc.check_against_buy_csv(ours, buy)
    ours.assign(is_low_conf=[True, True]).to_csv(buy, index=False)
    with pytest.raises(ValueError, match="is_low_conf differs for \\['A'\\]"):
        wlc.check_against_buy_csv(ours, buy)
    pd.DataFrame({"sku_id": ["X"], "p50_total": [1.0], "is_low_conf": [False]}).to_csv(buy, index=False)
    assert "skipped" in wlc.check_against_buy_csv(ours, buy)
