"""Tests for write_metrics_final.py on a tiny fake set of artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate  # noqa: E402
import write_metrics_final as wmf  # noqa: E402

HORIZON = 8
# sku_id -> (weekly actual, weekly p50, is_low_conf); 8-week |error| = 8 * |p50 - actual|
FAKE_SKUS = {
    "SKU-A": (100.0, 110.0, False),  # error 80
    "SKU-B": (100.0, 150.0, True),  # error 400
    "SKU-C": (100.0, 60.0, False),  # error 320
    "SKU-D": (100.0, 100.0, False),  # error 0
    "SKU-E": (50.0, 300.0, True),  # error 2000
    "SKU-F": (100.0, 125.0, False),  # error 200
}
EXPECTED_WORST = ["SKU-E", "SKU-B", "SKU-C", "SKU-F", "SKU-A"]


def _metrics_block(df: pd.DataFrame) -> dict:
    return calibrate.interval_metrics(df)


def _write_fake_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_dir = tmp_path / "data"
    artifacts = tmp_path / "artifacts"
    data_dir.mkdir()
    artifacts.mkdir()
    for name in ("sku_attributes_history.csv", "weekly_sales_history.csv", "holiday_calendar.csv", "new_skus.csv"):
        (data_dir / name).write_text("placeholder\n", encoding="utf-8")

    truth_rows, pred_rows, base_rows = [], [], []
    for sku, (actual, p50, low) in FAKE_SKUS.items():
        for wk in range(1, HORIZON + 1):
            # two clusters per SKU-week; national actual = sum
            truth_rows += [
                {"sku_id": sku, "week_number": wk, "week_start": "2025-07-07", "cluster_id": c, "actual_units": actual / 2}
                for c in ("CL-1", "CL-2")
            ]
            pred_rows.append({
                "sku_id": sku, "week_number": wk,
                "p10": 0.8 * p50, "p50": p50, "p90": 1.2 * p50, "is_low_conf": low,
            })
            base_rows.append({"sku_id": sku, "week_number": wk, "p10": 0.5 * actual, "p50": actual, "p90": 2.0 * actual})
    pd.DataFrame(truth_rows).to_csv(data_dir / "dev_truth.csv", index=False)
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(artifacts / "R4_dev_predictions.csv", index=False)
    baseline = tmp_path / "baseline_dev.csv"
    pd.DataFrame(base_rows).to_csv(baseline, index=False)

    actuals = pd.DataFrame(
        [{"sku_id": s, "week_number": w, "actual_units": FAKE_SKUS[s][0]} for s in FAKE_SKUS for w in range(1, HORIZON + 1)]
    )
    scored = preds.merge(actuals, on=["sku_id", "week_number"])
    after = _metrics_block(scored)
    before = _metrics_block(scored.assign(p10=scored["p50"] * 0.9, p90=scored["p50"] * 1.1))
    (artifacts / "dev_holdout.json").write_text(json.dumps({
        "run_id": "fake-run", "n_train_skus": 30, "n_dev_skus": len(FAKE_SKUS),
        "train_cutoff": "2025-07-07", "q": 0.05,
        "holdout_before": before, "holdout_after": after,
    }), encoding="utf-8")
    (artifacts / "calibration.json").write_text(json.dumps({
        "run_id": "fake-run", "q": 0.04,
        "before": before, "after": after, "cross_fitted_oof_after": after,
    }), encoding="utf-8")
    return data_dir, artifacts, baseline


def _walk_numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_numbers(v)
    elif isinstance(obj, float):
        yield obj


def test_writes_all_keys_no_nan_and_orders_five_worst(tmp_path: Path):
    data_dir, artifacts, baseline = _write_fake_inputs(tmp_path)
    rc = wmf.main([
        "--data-dir", str(data_dir),
        "--artifacts-dir", str(artifacts),
        "--baseline-dev", str(baseline),
        "--submission", str(tmp_path / "no_submission.csv"),
    ])
    assert rc == 0
    text = (artifacts / "metrics_final.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    out = json.loads(text)

    for key in ("generated_at", "run_ids", "dev_holdout", "train_oof", "organizers_baseline_dev",
                "confidence_fallback_test", "five_worst_dev_skus"):
        assert key in out
    assert out["run_ids"] == {"dev_holdout": "fake-run", "calibration": "fake-run"}
    for block in (out["dev_holdout"]["holdout_before"], out["dev_holdout"]["holdout_after"],
                  out["train_oof"]["before"], out["train_oof"]["after"],
                  out["train_oof"]["cross_fitted_oof_after"], out["organizers_baseline_dev"]["metrics"]):
        assert set(block) == set(wmf.METRIC_FIELDS)
    assert all(math.isfinite(x) for x in _walk_numbers(out))
    assert out["confidence_fallback_test"]["decision"] == "off"
    # no submission/bundle available -> section omitted, not invented
    assert "low_conf_new_skus" not in out

    worst = out["five_worst_dev_skus"]
    assert [w["sku_id"] for w in worst] == EXPECTED_WORST
    assert worst[0] == {
        "sku_id": "SKU-E", "predicted_total": 2400.0, "actual_total": 400.0,
        "error": 2000.0, "is_low_conf": True, "inside_band_share": 0.0,
    }
    assert worst[4]["inside_band_share"] == 1.0  # SKU-A: 100 within [88, 132]

    # holdout_after is copied from dev_holdout.json, rounded to 4 decimals
    src = json.loads((artifacts / "dev_holdout.json").read_text(encoding="utf-8"))["holdout_after"]
    for k in wmf.METRIC_FIELDS:
        assert out["dev_holdout"]["holdout_after"][k] == round(src[k], 4)


def test_baseline_missing_is_skipped_and_mismatched_artifacts_fail(tmp_path: Path):
    data_dir, artifacts, _ = _write_fake_inputs(tmp_path)
    out = wmf.build_metrics(
        data_dir=data_dir, artifacts_dir=artifacts,
        baseline_path=tmp_path / "missing.csv", submission_path=tmp_path / "none.csv",
    )
    assert out["organizers_baseline_dev"]["skipped"] is True

    # dev predictions that no longer reproduce holdout_after are rejected
    preds = pd.read_csv(artifacts / "R4_dev_predictions.csv")
    preds[["p10", "p50", "p90"]] *= 1.5
    preds.to_csv(artifacts / "R4_dev_predictions.csv", index=False)
    with pytest.raises(ValueError, match="different runs"):
        wmf.build_metrics(data_dir=data_dir, artifacts_dir=artifacts, submission_path=tmp_path / "none.csv")


def test_non_finite_metric_fails_loudly(tmp_path: Path):
    data_dir, artifacts, _ = _write_fake_inputs(tmp_path)
    cal = json.loads((artifacts / "calibration.json").read_text(encoding="utf-8"))
    cal["before"]["wape"] = None  # what _json_safe_metrics writes for NaN
    (artifacts / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        wmf.build_metrics(data_dir=data_dir, artifacts_dir=artifacts, submission_path=tmp_path / "none.csv")
