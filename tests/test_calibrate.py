"""Unit tests for normalized CQR interval calibration in calibrate.py."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate  # noqa: E402
import compare_models  # noqa: E402
import config  # noqa: E402
import model  # noqa: E402


def _make_pred_df(
    p10: list[float],
    p50: list[float],
    p90: list[float],
    actual_units: list[float] | None = None,
    with_keys: bool = True,
) -> pd.DataFrame:
    data: dict = {
        "p10": p10,
        "p50": p50,
        "p90": p90,
    }
    if actual_units is not None:
        data["actual_units"] = actual_units
    if with_keys:
        n = len(p10)
        data["sku_id"] = [f"SKU-{i // config.HORIZON + 1:03d}" for i in range(n)]
        data["week_number"] = [(i % config.HORIZON) + 1 for i in range(n)]
    return pd.DataFrame(data)


def test_normalized_conformity_scores_across_bounds_and_zero_guard():
    df = _make_pred_df(
        p10=[10.0, 10.0, 10.0, 0.0, 0.2],
        p50=[20.0, 20.0, 20.0, 0.0, 0.5],
        p90=[30.0, 30.0, 30.0, 2.0, 1.5],
        actual_units=[4.0, 18.0, 39.0, 3.5, 2.5],
    )
    scores = calibrate.conformity_scores(df)
    # Row 0: (10 - 4) / 20 = +0.30
    # Row 1: max(-8, -12) / 20 = -0.40
    # Row 2: (39 - 30) / 20 = +0.45
    # Row 3 (p50=0 < 1): (3.5 - 2.0) / max(0.0, 1.0) = +1.50
    # Row 4 (p50=0.5 < 1): (2.5 - 1.5) / max(0.5, 1.0) = +1.00
    np.testing.assert_allclose(scores, [0.30, -0.40, 0.45, 1.50, 1.00], rtol=0.0, atol=1e-12)


def test_fit_offset_exact_finite_sample_order_statistic_no_interpolation():
    # n = 9, target = 0.80 -> k = ceil(10 * 0.80) = 8 -> 8th smallest normalized score
    # p50 = 10.0 everywhere, p10 = 8.0, p90 = 12.0; choose actuals so normalized scores are:
    # [-0.2, 0.5, -0.1, 0.2, 0.0, 0.3, -0.15, 0.1, 1.0]
    p10 = [8.0] * 9
    p50 = [10.0] * 9
    p90 = [12.0] * 9
    raw_res = [-2.0, 5.0, -1.0, 2.0, 0.0, 3.0, -1.5, 1.0, 10.0]
    actual = [12.0 + r for r in raw_res]
    df = _make_pred_df(p10, p50, p90, actual_units=actual, with_keys=False)

    # Sorted scores: [-0.2, -0.15, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0] -> 8th is 0.5 (not interpolated!)
    q_9 = calibrate.fit_offset(df, target_coverage=0.80)
    assert q_9 == pytest.approx(0.5)

    # n = 10, target = 0.80 -> k = ceil(11 * 0.80) = 9 -> 9th smallest score
    # Add normalized score 0.8 (actual = 12 + 8 = 20): 9th of 10 is 0.8.
    df_10 = _make_pred_df(
        p10 + [8.0], p50 + [10.0], p90 + [12.0], actual_units=actual + [20.0], with_keys=False
    )
    q_10 = calibrate.fit_offset(df_10, target_coverage=0.80)
    assert q_10 == pytest.approx(0.8)

    # n = 19, target = 0.80 -> k = ceil(20 * 0.80) = 16 -> exact 16th smallest (0.16), not interpolated
    df_19 = _make_pred_df(
        [80.0] * 19,
        [100.0] * 19,
        [120.0] * 19,
        actual_units=[120.0 + float(s) for s in range(19, 0, -1)],
        with_keys=False,
    )
    assert calibrate.fit_offset(df_19, target_coverage=0.80) == pytest.approx(0.16)


def test_fit_offset_raises_when_k_exceeds_n_including_small_subgroup():
    for n in (1, 2, 3):
        df = _make_pred_df(
            [10.0] * n,
            [20.0] * n,
            [30.0] * n,
            actual_units=[30.0 + float(i + 1) for i in range(n)],
            with_keys=False,
        )
        with pytest.raises(ValueError, match="exceeds sample size"):
            calibrate.fit_offset(df, target_coverage=0.80)

    oof_with_subgroup = _make_pred_df(
        [10.0] * 10,
        [20.0] * 10,
        [30.0] * 10,
        actual_units=[22.0] * 10,
    )
    oof_with_subgroup["sub_category"] = ["kurtas"] * 7 + ["rainwear"] * 3
    rare_subgroup = oof_with_subgroup[oof_with_subgroup["sub_category"] == "rainwear"]
    with pytest.raises(ValueError, match="exceeds sample size"):
        calibrate.fit_offset(rare_subgroup, target_coverage=0.80)

    df_4 = _make_pred_df(
        [10.0] * 4, [20.0] * 4, [30.0] * 4, actual_units=[32.0, 40.0, 34.0, 36.0], with_keys=False
    )
    # max score is (40 - 30) / 20 = 0.5
    assert calibrate.fit_offset(df_4, target_coverage=0.80) == pytest.approx(0.5)


def test_apply_calibration_median_scaled_and_zero_guard():
    # Playbook 2.5 cases:
    # Row 0 (p50 >= 1): delta = 0.25 * 100 = 25 -> p10_cal=max(0, 80-25)=55, p90_cal=120+25=145
    # Row 1 (p50 == 0 < 1): zero guard -> p10_cal=max(0, 0-(0-0))=0.0, p90_cal=0+(2-0)=2.0
    # Row 2 (0 < p50 < 1): zero guard -> p10_cal=max(0, 0.6-(0.6-0.2))=0.2, p90_cal=0.6+(1.5-0.6)=1.5
    # Row 3 (p50 >= 1, clipped lower): delta = 0.25 * 100 = 25 -> p10_cal=max(0, 10-25)=0.0, p90_cal=145
    df = _make_pred_df(
        p10=[80.0, 0.0, 0.2, 10.0],
        p50=[100.0, 0.0, 0.6, 100.0],
        p90=[120.0, 2.0, 1.5, 120.0],
        with_keys=True,
    )
    cal = calibrate.apply_calibration(df, offset=0.25)
    np.testing.assert_array_equal(cal["p50"], df["p50"])
    np.testing.assert_allclose(cal["p10"], [55.0, 0.0, 0.2, 0.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cal["p90"], [145.0, 2.0, 1.5, 145.0], rtol=0.0, atol=1e-12)

    # Negative q also leaves p50 < 1 intervals unchanged under the Playbook zero guard
    cal_neg = calibrate.apply_calibration(df, offset=-0.10)
    np.testing.assert_array_equal(cal_neg["p50"], df["p50"])
    np.testing.assert_allclose(cal_neg["p10"], [90.0, 0.0, 0.2, 20.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cal_neg["p90"], [110.0, 2.0, 1.5, 110.0], rtol=0.0, atol=1e-12)


def test_negative_conformity_correction_when_already_covering():
    # All 10 rows well inside [10, 50] with p50=30.
    # actual in [16..25] -> raw residual in [-6..-15], normalized scores in [-0.20..-0.50]
    df = _make_pred_df(
        p10=[10.0] * 10,
        p50=[30.0] * 10,
        p90=[50.0] * 10,
        actual_units=[16.0 + float(i) for i in range(10)],
        with_keys=False,
    )
    scores = calibrate.conformity_scores(df)
    expected_scores = np.array([-6.0 - i for i in range(10)]) / 30.0
    np.testing.assert_allclose(scores, expected_scores, rtol=0.0, atol=1e-12)

    # Sorted k=9th smallest is -7.0 / 30.0 (NOT clamped to 0.0)
    q = calibrate.fit_offset(df, target_coverage=0.80)
    assert q == pytest.approx(-7.0 / 30.0)

    # delta = (-7/30) * 30 = -7 -> p10=17, p50=30, p90=43
    cal = calibrate.apply_calibration(df, q)
    np.testing.assert_array_equal(cal["p50"], df["p50"])
    np.testing.assert_allclose(cal["p10"], [17.0] * 10)
    np.testing.assert_allclose(cal["p90"], [43.0] * 10)


def test_apply_calibration_preserves_p50_enforces_ordering_nonnegative_and_keys():
    df = pd.DataFrame(
        {
            "sku_id": ["SKU-B", "SKU-A", "SKU-C", "SKU-D"],
            "week_number": [3, 1, 8, 2],
            "actual_units": [1.0, 20.0, 50.0, 0.0],
            "p10": [2.0, 10.0, 10.0, 0.0],
            "p50": [5.0, 12.0, 20.0, 0.0],
            "p90": [10.0, 30.0, 22.0, 4.0],
            "is_low_conf": [True, False, True, False],
        },
        index=[10, 20, 30, 40],
    )
    df_orig = df.copy(deep=True)

    # q = +0.5 -> deltas for p50 >= 1: [2.5, 6.0, 10.0]; row 3 (p50=0 < 1) uses zero guard
    cal_pos = calibrate.apply_calibration(df, offset=0.5)
    pd.testing.assert_frame_equal(df, df_orig)  # input not mutated
    assert cal_pos.index.tolist() == [10, 20, 30, 40]
    assert cal_pos["sku_id"].tolist() == ["SKU-B", "SKU-A", "SKU-C", "SKU-D"]
    assert cal_pos["week_number"].tolist() == [3, 1, 8, 2]
    assert cal_pos["is_low_conf"].tolist() == [True, False, True, False]
    np.testing.assert_array_equal(cal_pos["p50"], df["p50"])
    np.testing.assert_allclose(cal_pos["p10"], [0.0, 4.0, 0.0, 0.0])
    np.testing.assert_allclose(cal_pos["p90"], [12.5, 36.0, 32.0, 4.0])

    # Large negative q = -0.5 -> narrows and clamps to p10 <= p50 <= p90 while keeping p50 exact
    cal_neg = calibrate.apply_calibration(df, offset=-0.5)
    np.testing.assert_array_equal(cal_neg["p50"], df["p50"])
    assert (cal_neg["p10"] >= 0.0).all()
    assert (cal_neg["p10"] <= cal_neg["p50"]).all()
    assert (cal_neg["p50"] <= cal_neg["p90"]).all()
    # Row 0: delta=-2.5 -> p10=4.5, p90=7.5
    # Row 1: delta=-6.0 -> p10=min(16,12)=12, p90=24
    # Row 2: delta=-10.0 -> p10=min(20,20)=20, p90=max(12,20)=20
    # Row 3: p50=0<1 -> zero guard keeps p10=0.0, p90=4.0
    np.testing.assert_allclose(cal_neg["p10"], [4.5, 12.0, 20.0, 0.0])
    np.testing.assert_allclose(cal_neg["p90"], [7.5, 24.0, 20.0, 4.0])


def test_invalid_inputs_and_missing_values_raise_value_error():
    valid = _make_pred_df([5.0, 6.0], [10.0, 12.0], [15.0, 18.0], actual_units=[8.0, 14.0])

    with pytest.raises(ValueError, match="non-empty"):
        calibrate.fit_offset(valid.iloc[0:0])

    with pytest.raises(ValueError, match="Missing required column"):
        calibrate.conformity_scores(valid.drop(columns=["actual_units"]))
    with pytest.raises(ValueError, match="Missing required column"):
        calibrate.apply_calibration(valid.drop(columns=["p90"]), offset=0.1)

    for bad_val in (np.nan, np.inf, -np.inf, "not_a_number"):
        bad_df = valid.copy()
        bad_df["p50"] = bad_df["p50"].astype(object)
        bad_df.iloc[0, bad_df.columns.get_loc("p50")] = bad_val
        with pytest.raises(ValueError):
            calibrate.apply_calibration(bad_df, offset=0.1)

        bad_act = valid.copy()
        bad_act["actual_units"] = bad_act["actual_units"].astype(object)
        bad_act.iloc[1, bad_act.columns.get_loc("actual_units")] = bad_val
        with pytest.raises(ValueError):
            calibrate.conformity_scores(bad_act)

    neg_p10 = valid.copy()
    neg_p10.loc[0, "p10"] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.apply_calibration(neg_p10, offset=0.0)

    neg_actual = valid.copy()
    neg_actual.loc[0, "actual_units"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.conformity_scores(neg_actual)

    inv = valid.copy()
    inv.loc[0, "p10"] = 12.0
    inv.loc[0, "p50"] = 10.0
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        calibrate.apply_calibration(inv, offset=0.0)

    dup = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        calibrate.conformity_scores(dup)

    for bad_off in (np.nan, np.inf, -np.inf, True, "1.0"):
        with pytest.raises(ValueError):
            calibrate.apply_calibration(valid, offset=bad_off)  # type: ignore[arg-type]

    for bad_cov in (0.0, 1.0, -0.2, 1.2, np.nan):
        with pytest.raises(ValueError, match="target_coverage"):
            calibrate.fit_offset(valid, target_coverage=bad_cov)


def test_no_calibration_leakage_and_separate_holdout_evaluation():
    oof_cal = _make_pred_df(
        p10=[10.0] * 10,
        p50=[20.0] * 10,
        p90=[30.0] * 10,
        actual_units=[20.0] * 8 + [35.0, 38.0],
        with_keys=True,
    )
    oof_cal["fold"] = [0] * 5 + [1] * 5

    # Holdout SKUs must not overlap with oof_cal SKU IDs
    heldout = _make_pred_df(
        p10=[12.0, 15.0],
        p50=[22.0, 25.0],
        p90=[32.0, 35.0],
        actual_units=[22.0, 25.0],
        with_keys=False,
    )
    heldout["sku_id"] = ["DEV-001", "DEV-002"]
    heldout["week_number"] = [1, 2]

    heldout_pert = heldout.copy()
    heldout_pert["actual_units"] = [999_999.0, 0.0]

    q_1 = calibrate.fit_offset(oof_cal)
    pred_1 = calibrate.apply_calibration(heldout, q_1)
    pred_2 = calibrate.apply_calibration(heldout_pert, calibrate.fit_offset(oof_cal))
    np.testing.assert_allclose(pred_1[["p10", "p50", "p90"]], pred_2[["p10", "p50", "p90"]])

    # Mutating fold 0 actuals must not change fold 0's cross-fitted q (fitted on fold 1)
    rep_base = calibrate.calibration_report(oof_cal, holdout_df=heldout)
    oof_fold0_pert = oof_cal.copy()
    oof_fold0_pert.loc[oof_fold0_pert["fold"] == 0, "actual_units"] = 999_999.0
    rep_pert = calibrate.calibration_report(oof_fold0_pert, holdout_df=heldout)
    assert rep_base["fold_offsets"]["0"] == pytest.approx(rep_pert["fold_offsets"]["0"])

    # In-sample OOF, cross-fitted, and independent holdout metrics are kept strictly separate
    assert rep_base["evaluation_scope"] == "in_sample_on_fitted_oof"
    assert rep_base["cross_fitted_scope"] == "cross_fitted_oof_diagnostic_not_independent_holdout"
    assert rep_base["holdout_scope"] == "independent_holdout_evaluation"
    assert "holdout_before" in rep_base and "holdout_after" in rep_base
    # Holdout actuals never influence fitted q
    rep_holdout_pert = calibrate.calibration_report(oof_cal, holdout_df=heldout_pert)
    assert rep_base["q"] == pytest.approx(rep_holdout_pert["q"])

    # Overlapping SKU IDs between oof_df and holdout_df must fail loudly to block leakage
    overlapping = oof_cal.iloc[:2].copy()
    with pytest.raises(ValueError, match="overlap"):
        calibrate.calibration_report(oof_cal, holdout_df=overlapping)


def test_interval_metrics_matches_compare_models_and_consumes_model_oof():
    df = _make_pred_df(
        p10=[10.0, 15.0, 20.0, 5.0, 12.0, 18.0, 8.0, 14.0],
        p50=[20.0, 25.0, 30.0, 10.0, 22.0, 28.0, 16.0, 24.0],
        p90=[30.0, 35.0, 40.0, 15.0, 32.0, 38.0, 24.0, 34.0],
        actual_units=[22.0, 10.0, 35.0, 20.0, 25.0, 30.0, 12.0, 40.0],
        with_keys=True,
    )
    truth = df[["sku_id", "week_number", "actual_units"]].copy()
    expected = compare_models.score(df[["sku_id", "week_number", "p10", "p50", "p90"]], truth)
    got = calibrate.interval_metrics(df)

    assert got["wape"] == pytest.approx(expected["wape"])
    assert got["coverage"] == pytest.approx(expected["coverage"])
    assert got["primary_score"] == pytest.approx(expected["primary_score"])

    categories = ["apparel", "footwear", "home_textiles", "kitchenware"]
    subcats = ["kurtas", "sneakers", "bedsheets", "cookware"]
    attr_rows, curve_rows = [], []
    for i in range(10):
        sid = f"CAL-{i:03d}"
        attr_rows.append({
            "sku_id": sid,
            "category": categories[i % 4],
            "sub_category": subcats[i % 4],
            "colour": "Black" if i % 2 == 0 else "White",
            "material": "Cotton",
            "price_inr": 900 + 50 * i,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_month": (i % 12) + 1,
            "marketing_spend_flag": i % 2,
        })
        for wk in range(1, config.HORIZON + 1):
            curve_rows.append({
                "sku_id": sid,
                "week_number": wk,
                "national_units": 30.0 + 5.0 * i + 2.0 * wk,
            })

    oof_df = model.oof_predictions(pd.DataFrame(attr_rows), pd.DataFrame(curve_rows), n_splits=5, mode="final")
    report = calibrate.calibration_report(oof_df)
    assert report["method"] == "cqr_normalized_median"
    assert report["evaluation_scope"] == "in_sample_on_fitted_oof"
    assert report["after_label"] == "in_sample_calibrated_oof"
    assert np.isfinite(report["q"])
    assert report["before"]["wape"] == pytest.approx(report["after"]["wape"])
    for key in ("coverage", "mean_width", "scaled_interval_score", "wape"):
        assert key in report["before"] and key in report["after"]
    assert "cross_fitted_oof_after" in report
    assert report["cross_fitted_scope"] == "cross_fitted_oof_diagnostic_not_independent_holdout"
    assert len(report["fold_offsets"]) == 5


def test_apply_calibration_zero_offset_returns_unchanged_frame():
    df = _make_pred_df(
        p10=[0.0, 0.2, 5.5, 12.0],
        p50=[0.0, 0.6, 10.0, 20.0],
        p90=[2.0, 1.5, 15.5, 30.0],
        actual_units=[1.0, 0.5, 11.0, 18.0],
        with_keys=True,
    )
    cal = calibrate.apply_calibration(df, 0.0)
    pd.testing.assert_frame_equal(cal, df)


def test_calibration_report_json_serializable_and_supplied_offset_provenance():
    oof = _make_pred_df(
        p10=[10.0] * 10,
        p50=[20.0] * 10,
        p90=[30.0] * 10,
        actual_units=[20.0] * 8 + [34.0, 38.0],
        with_keys=True,
    )
    oof["fold"] = [0] * 5 + [1] * 5

    fitted_report = calibrate.calibration_report(oof)
    serialized = json.dumps(fitted_report, allow_nan=False)
    assert json.loads(serialized)["fit_provenance"] == {
        "source": "fitted_on_input",
        "n_samples": 10,
        "k": 9,
        "target_coverage": config.TARGET_COVERAGE,
    }

    zero_actual_oof = oof.copy()
    zero_actual_oof["actual_units"] = 0.0
    zero_report = calibrate.calibration_report(zero_actual_oof)
    json.dumps(zero_report, allow_nan=False)

    small_eval = _make_pred_df(
        p10=[10.0, 12.0],
        p50=[20.0, 22.0],
        p90=[30.0, 32.0],
        actual_units=[15.0, 35.0],
        with_keys=True,
    )
    supplied_report = calibrate.calibration_report(small_eval, offset=0.2)
    json.dumps(supplied_report, allow_nan=False)
    assert supplied_report["offset"] == pytest.approx(0.2)
    assert supplied_report["q"] == pytest.approx(0.2)
    assert supplied_report["offset_source"] == "supplied_external"
    assert supplied_report["evaluation_scope"] == "evaluated_with_supplied_offset"
    assert supplied_report["eval_n_samples"] == 2
    assert supplied_report["n_samples"] is None
    assert supplied_report["k"] is None
    assert supplied_report["fit_provenance"] == {
        "source": "supplied_external",
        "n_samples": None,
        "k": None,
        "target_coverage": None,
    }
    assert "fold_offsets" not in supplied_report
    assert "cross_fitted_oof_after" not in supplied_report


def test_fit_offset_handles_ties_at_kth_conformity_score():
    # n = 10 -> k = 9. With p50=25, p10=20, p90=30:
    # actual = [21..26] give negative scores; 3 rows at 35 give +0.20; row at 42 gives +0.48.
    df = _make_pred_df(
        p10=[20.0] * 10,
        p50=[25.0] * 10,
        p90=[30.0] * 10,
        actual_units=[21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 35.0, 35.0, 35.0, 42.0],
        with_keys=False,
    )
    q = calibrate.fit_offset(df, target_coverage=0.80)
    assert q == pytest.approx(0.20)
    cal = calibrate.apply_calibration(df, q)
    cov = float(np.mean((cal["actual_units"] >= cal["p10"]) & (cal["actual_units"] <= cal["p90"])))
    assert cov >= 0.80


def test_zero_lower_clipping_preserves_coverage_and_reports_diagnostics():
    # Mixed p50 >= 1 and p50 < 1 rows:
    # For q = 0.5:
    # row 0: p50=10 >= 1 -> delta=5 -> 2-5=-3 (<0, clipped at 0)
    # row 1: p50=12 >= 1 -> delta=6 -> 4-6=-2 (<0, clipped at 0)
    # row 2: p50=0.4 (<1, zero guard) -> p10_cal=0.2, p90_cal=1.0 (not shifted by q)
    # row 3: p50=16 >= 1 -> delta=8 -> 6-8=-2 (<0, clipped at 0)
    # rows 4..9: p50=30..40 >= 1 -> p10 - delta >= 5
    df = _make_pred_df(
        p10=[2.0, 4.0, 0.2, 6.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0],
        p50=[10.0, 12.0, 0.4, 16.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0],
        p90=[18.0, 20.0, 1.0, 24.0, 40.0, 42.0, 44.0, 46.0, 48.0, 50.0],
        actual_units=[0.0, 1.0, 1.5, 32.0, 31.0, 33.0, 35.0, 37.0, 39.0, 80.0],
        with_keys=True,
    )
    # Scores: [-0.2, -0.25, +0.5, +0.5, -0.367, -0.344, -0.324, -0.306, -0.289, +0.75] -> k=9th is 0.5
    q = calibrate.fit_offset(df, target_coverage=0.80)
    assert q == pytest.approx(0.5)

    p50_arr = df["p50"].to_numpy()
    p10_arr = df["p10"].to_numpy()
    p90_arr = df["p90"].to_numpy()
    y = df["actual_units"].to_numpy()
    unclipped_lo = np.where(p50_arr >= 1.0, p10_arr - q * p50_arr, p50_arr - (p50_arr - p10_arr))
    unclipped_hi = np.where(p50_arr >= 1.0, p90_arr + q * p50_arr, p50_arr + (p90_arr - p50_arr))
    unclipped_cov = float(np.mean((y >= unclipped_lo) & (y <= unclipped_hi)))

    cal = calibrate.apply_calibration(df, q)
    clipped_cov = float(np.mean((y >= cal["p10"].to_numpy()) & (y <= cal["p90"].to_numpy())))
    assert clipped_cov == pytest.approx(unclipped_cov)
    np.testing.assert_array_equal(cal["p50"], df["p50"])
    # Verify row 2 (p50 < 1) kept Playbook difference-based zero-guard bounds
    assert cal.loc[2, "p10"] == pytest.approx(0.2)
    assert cal.loc[2, "p90"] == pytest.approx(1.0)

    rep_pos = calibrate.calibration_report(df, offset=q)
    assert rep_pos["diagnostics"]["n_zero_guarded"] == 1
    assert rep_pos["diagnostics"]["n_lower_clipped_zero"] == 3
    assert rep_pos["diagnostics"]["n_upper_raised_to_p50"] == 0

    narrow_df = _make_pred_df(
        p10=[8.0, 10.0, 12.0, 14.0],
        p50=[12.0, 14.0, 16.0, 18.0],
        p90=[14.0, 16.0, 25.0, 28.0],
        actual_units=[12.0, 14.0, 16.0, 18.0],
        with_keys=False,
    )
    rep_neg = calibrate.calibration_report(narrow_df, offset=-0.4)
    # Row 0: p50=12 -> delta=-4.8 -> p90+delta = 9.2 < 12 (raised)
    # Row 1: p50=14 -> delta=-5.6 -> p90+delta = 10.4 < 14 (raised)
    # Row 2: p50=16 -> delta=-6.4 -> p90+delta = 18.6 >= 16
    # Row 3: p50=18 -> delta=-7.2 -> p90+delta = 20.8 >= 18
    assert rep_neg["diagnostics"]["n_upper_raised_to_p50"] == 2
    assert rep_neg["diagnostics"]["n_lower_clipped_zero"] == 0


def test_critical_level_exact_fraction_and_cost_validation():
    level = calibrate.critical_level()
    assert isinstance(level, Fraction)
    assert level == Fraction(5, 7)

    assert calibrate.critical_level(cu=100, co=100) == Fraction(1, 2)
    assert calibrate.critical_level(cu=Fraction(3, 2), co=Fraction(1, 2)) == Fraction(3, 4)

    # Valid float and Decimal cost inputs preserve exact rational ratios
    assert calibrate.critical_level(cu=200.0, co=80.0) == Fraction(5, 7)
    assert calibrate.critical_level(cu=np.float64(200.0), co=np.float64(80.0)) == Fraction(5, 7)
    assert calibrate.critical_level(cu=0.2, co=0.8) == Fraction(1, 5)
    assert calibrate.critical_level(cu=Decimal("200"), co=Decimal("80")) == Fraction(5, 7)
    assert calibrate.critical_level(cu=Decimal("0.25"), co=Decimal("0.75")) == Fraction(1, 4)

    for bad_cu, bad_co in [
        (0, 80),
        (0.0, 80.0),
        (-10, 80),
        (200, 0),
        (200, -5),
        (np.nan, 80),
        (-np.inf, 80),
        (200, np.inf),
        (200, -np.inf),
        (Decimal("0"), 80),
        (Decimal("-5"), 80),
        (Decimal("NaN"), 80),
        (200, Decimal("NaN")),
        (Decimal("sNaN"), 80),
        (Decimal("Infinity"), 80),
        (Decimal("-Infinity"), 80),
        (200, Decimal("Infinity")),
        (200, Decimal("-Infinity")),
        (True, 80),
        (200, False),
        ("200", 80),
    ]:
        with pytest.raises(ValueError):
            calibrate.critical_level(cu=bad_cu, co=bad_co)  # type: ignore[arg-type]


def test_ratio_rank_exact_benchmarks_and_exhaustive_range():
    level = calibrate.critical_level()
    assert calibrate.ratio_rank(7, level) == 5
    assert calibrate.ratio_rank(1050, level) == 750

    p, q = level.numerator, level.denominator
    for n in range(1, 20_001):
        rank = calibrate.ratio_rank(n, level)
        assert 1 <= rank <= n
        assert rank * q >= n * p
        assert (rank - 1) * q < n * p

    # Regression proof: float(5/7) rounds up slightly, causing Decimal(str(float(5/7))) to overshoot
    approx_dec = Decimal(str(float(Fraction(5, 7))))
    assert math.ceil(Decimal(7) * approx_dec) == 6
    assert math.ceil(Decimal(1050) * approx_dec) == 751
    assert calibrate.ratio_rank(7, Fraction(5, 7)) == 5
    assert calibrate.ratio_rank(1050, Fraction(5, 7)) == 750

    for bad_n in (0, -1, True, 5.5):
        with pytest.raises(ValueError):
            calibrate.ratio_rank(bad_n, level)  # type: ignore[arg-type]
    for bad_lvl in (Fraction(0, 1), Fraction(1, 1), Fraction(6, 5), 5 / 7, "5/7"):
        with pytest.raises(ValueError):
            calibrate.ratio_rank(10, bad_lvl)  # type: ignore[arg-type]


def test_buy_ratio_quantile_order_statistic_ties_and_validation():
    # One-element ratio inputs return the single finite element
    assert calibrate.buy_ratio_quantile([1.75]) == pytest.approx(1.75, abs=0.0)
    assert calibrate.buy_ratio_quantile(np.array([0.0])) == pytest.approx(0.0, abs=0.0)

    # n = 7 -> k = ceil(7 * 5/7) = 5 -> 5th smallest sorted ratio (exact element, no interpolation)
    ratios = [1.5, 0.8, 2.0, 0.5, 1.1, 0.9, 1.3]
    # Sorted: [0.5, 0.8, 0.9, 1.1, 1.3, 1.5, 2.0] -> index 4 (k=5) is 1.3
    assert calibrate.buy_ratio_quantile(ratios) == pytest.approx(1.3, abs=0.0)

    # Ties across rank boundary (n = 7, k = 5)
    tied = pd.Series([1.2, 0.5, 1.2, 1.2, 2.0, 0.5, 1.2])
    # Sorted: [0.5, 0.5, 1.2, 1.2, 1.2, 1.2, 2.0] -> k=5 is 1.2
    assert calibrate.buy_ratio_quantile(tied) == pytest.approx(1.2, abs=0.0)

    # Custom critical level 1/2 on n=4 -> k=2nd sorted
    assert calibrate.buy_ratio_quantile([10.0, 1.0, 4.0, 2.0], cu=100, co=100) == pytest.approx(2.0)

    for bad_ratios in (
        [],
        [-0.01, 1.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
        [-np.inf, 1.0],
        [True, False],
        [[1.0, 2.0]],
        "not_a_sequence",
    ):
        with pytest.raises(ValueError):
            calibrate.buy_ratio_quantile(bad_ratios)

    with pytest.raises(ValueError):
        calibrate.buy_ratio_quantile([1.0, 1.2], cu=0, co=80)


def _make_oof_buy_ratio_frame(
    sku_specs: list[tuple[str, int, list[float], list[float], bool, bool]],
    raw_p50_override: float | None = None,
) -> pd.DataFrame:
    rows = []
    for sku_id, fold, actuals, preds, is_low_conf, has_unseen in sku_specs:
        assert len(actuals) == config.HORIZON and len(preds) == config.HORIZON
        for wk in range(1, config.HORIZON + 1):
            p50_val = float(preds[wk - 1])
            row = {
                "sku_id": sku_id,
                "week_number": wk,
                "actual_units": float(actuals[wk - 1]),
                "p10": 0.5 * p50_val,
                "p50": p50_val,
                "p90": 1.5 * p50_val,
                "fold": fold,
                "is_low_conf": is_low_conf,
                "has_unseen": has_unseen,
            }
            if raw_p50_override is not None:
                row["raw_p50"] = raw_p50_override
            rows.append(row)
    return pd.DataFrame(rows)


def test_buy_ratio_table_keeps_every_sku_with_denominator_guard():
    oof = _make_oof_buy_ratio_frame(
        [
            # Normal SKU (fold 2): actual_total=160, pred_total=80 -> ratio=2.0
            ("SKU-B", 2, [20.0] * 8, [10.0] * 8, False, False),
            # Small forecast (pred_total=4.99 >= 1) is kept, no guard: 80 / 4.99
            ("SKU-LOW499", 0, [10.0] * 8, [4.99 / 8.0] * 8, True, False),
            # pred_total == 5.0, flags True/True -> ratio 3.0
            ("SKU-EXACT5", 1, [15.0 / 8.0] * 8, [5.0 / 8.0] * 8, True, True),
            # Zero predicted total is kept; Playbook guard uses denominator 1 -> 40 / 1
            ("SKU-ZERO", 0, [5.0] * 8, [0.0] * 8, False, True),
            # Zero actual sales -> ratio = 0.0
            ("SKU-ACT0", 3, [0.0] * 8, [5.0] * 8, False, True),
        ],
        raw_p50_override=1000.0,  # proves p50 is used, not raw_p50
    )
    oof_orig = oof.copy(deep=True)

    table = calibrate.buy_ratio_table(oof)
    pd.testing.assert_frame_equal(oof, oof_orig)  # never mutated

    assert list(table.columns) == calibrate.BUY_RATIO_COLUMNS
    assert table["sku_id"].tolist() == ["SKU-B", "SKU-LOW499", "SKU-EXACT5", "SKU-ZERO", "SKU-ACT0"]
    assert table["fold"].tolist() == [2, 0, 1, 0, 3]
    assert table["is_low_conf"].tolist() == [False, True, True, False, False]
    assert table["has_unseen"].tolist() == [False, False, True, True, True]
    np.testing.assert_allclose(table["actual_total"], [160.0, 80.0, 15.0, 40.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(table["predicted_total"], [80.0, 4.99, 5.0, 0.0, 40.0], atol=1e-12)
    np.testing.assert_allclose(table["ratio"], [2.0, 80.0 / 4.99, 3.0, 40.0, 0.0], atol=1e-12)

    agg = table.attrs["aggregation"]
    assert agg["n_skus"] == 5
    assert agg["n_denominator_guarded"] == 1
    assert agg["guarded_sku_ids"] == ["SKU-ZERO"]
    assert agg["forecast_col"] == "p50"
    assert agg["min_denominator"] == 1.0

    # min_denominator parameter honoured for every SKU below it
    table_denom = calibrate.buy_ratio_table(oof, min_denominator=10.0)
    np.testing.assert_allclose(table_denom["ratio"], [2.0, 8.0, 1.5, 4.0, 0.0], atol=1e-12)
    assert table_denom.attrs["aggregation"]["guarded_sku_ids"] == ["SKU-LOW499", "SKU-EXACT5", "SKU-ZERO"]

    # Report: n=5, k=ceil(5*5/7)=4, sorted ratios [0, 2, 3, 16.03, 40] -> 80/4.99
    report = calibrate.buy_ratio_report(oof)
    json.dumps(report, allow_nan=False)
    assert report["n_skus"] == 5
    assert report["n_denominator_guarded"] == 1
    assert report["critical_level"] == "5/7"
    assert report["rank_k"] == calibrate.ratio_rank(5, Fraction(5, 7)) == 4
    assert report["buy_ratio_quantile"] == pytest.approx(80.0 / 4.99)
    assert "n_excluded" not in report and "min_predicted_total" not in report

    # Shuffled OOF row ordering gives identical per-SKU totals, ratios and report
    shuffled = oof.sample(frac=1.0, random_state=42).reset_index(drop=True)
    table_shuf = calibrate.buy_ratio_table(shuffled)
    pd.testing.assert_frame_equal(
        table.sort_values("sku_id").reset_index(drop=True),
        table_shuf.sort_values("sku_id").reset_index(drop=True),
    )
    report_shuf = calibrate.buy_ratio_report(shuffled)
    assert report_shuf["n_skus"] == report["n_skus"]
    assert set(report_shuf["guarded_sku_ids"]) == set(report["guarded_sku_ids"])
    assert report_shuf["rank_k"] == report["rank_k"]
    assert report_shuf["buy_ratio_quantile"] == pytest.approx(report["buy_ratio_quantile"])


def test_buy_ratio_table_validation_and_tiny_forecast_edge_case():
    valid = _make_oof_buy_ratio_frame(
        [("SKU-1", 0, [10.0] * 8, [10.0] * 8, False, False)]
    )

    # Empty input DataFrame rejected
    with pytest.raises(ValueError, match="non-empty"):
        calibrate.buy_ratio_table(valid.iloc[0:0])
    with pytest.raises(ValueError, match="non-empty"):
        calibrate.buy_ratio_report(valid.iloc[0:0])

    # Missing week
    with pytest.raises(ValueError, match="all 8 weeks"):
        calibrate.buy_ratio_table(valid.iloc[:-1])

    # Duplicate (sku_id, week_number) row
    dup = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        calibrate.buy_ratio_table(dup)

    # Boolean week_number must be rejected (True/False must never coerce to weeks 1/0)
    bool_all = valid.copy()
    bool_all["week_number"] = [True, False] * 4
    with pytest.raises(ValueError):
        calibrate.buy_ratio_table(bool_all)

    bool_obj_true = valid.copy()
    bool_obj_true["week_number"] = bool_obj_true["week_number"].astype(object)
    bool_obj_true.loc[0, "week_number"] = True
    with pytest.raises(ValueError, match="bool"):
        calibrate.buy_ratio_table(bool_obj_true)

    bool_obj_false = valid.copy()
    bool_obj_false["week_number"] = bool_obj_false["week_number"].astype(object)
    bool_obj_false.loc[0, "week_number"] = False
    with pytest.raises(ValueError, match="bool"):
        calibrate.buy_ratio_table(bool_obj_false)

    # Week numbers outside 1..8 and fractional / NaN week numbers rejected
    for bad_wk in (0, 9, 1.5, np.nan):
        bad_wks = valid.copy()
        bad_wks["week_number"] = bad_wks["week_number"].astype(float if isinstance(bad_wk, float) else int)
        bad_wks.loc[0, "week_number"] = bad_wk
        with pytest.raises(ValueError):
            calibrate.buy_ratio_table(bad_wks)

    # Non-finite, boolean, and negative actuals/predictions, plus aggregated overflow to inf
    for numeric_col in ("actual_units", "p50"):
        for bool_val in (True, False, np.bool_(True), np.bool_(False)):
            bool_col_all = valid.copy()
            bool_col_all[numeric_col] = bool_val
            with pytest.raises(ValueError, match="not booleans"):
                calibrate.buy_ratio_table(bool_col_all)

            bool_col_obj = valid.copy()
            bool_col_obj[numeric_col] = bool_col_obj[numeric_col].astype(object)
            bool_col_obj.loc[0, numeric_col] = bool_val
            with pytest.raises(ValueError, match="not booleans"):
                calibrate.buy_ratio_table(bool_col_obj)

    custom_bool = valid.copy()
    custom_bool["alt_forecast"] = [True, False] * 4
    with pytest.raises(ValueError, match="not booleans"):
        calibrate.buy_ratio_table(custom_bool, forecast_col="alt_forecast")

    int_valid = valid.copy()
    int_valid["actual_units"] = [15] * 8
    int_valid["p50"] = [5] * 8
    int_table = calibrate.buy_ratio_table(int_valid)
    np.testing.assert_allclose(int_table["actual_total"], [120.0])
    np.testing.assert_allclose(int_table["predicted_total"], [40.0])
    np.testing.assert_allclose(int_table["ratio"], [3.0])

    bad_nan = valid.copy()
    bad_nan.loc[0, "p50"] = np.nan
    with pytest.raises(ValueError):
        calibrate.buy_ratio_table(bad_nan)

    bad_inf = valid.copy()
    bad_inf.loc[0, "actual_units"] = np.inf
    with pytest.raises(ValueError):
        calibrate.buy_ratio_table(bad_inf)

    bad_overflow_act = valid.copy()
    bad_overflow_act["actual_units"] = 1e308
    with pytest.raises(ValueError, match="finite"):
        calibrate.buy_ratio_table(bad_overflow_act)

    bad_overflow_pred = valid.copy()
    bad_overflow_pred["p50"] = 1e308
    with pytest.raises(ValueError, match="finite"):
        calibrate.buy_ratio_table(bad_overflow_pred)

    bad_neg_pred = valid.copy()
    bad_neg_pred.loc[0, "p50"] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.buy_ratio_table(bad_neg_pred)

    bad_neg_act = valid.copy()
    bad_neg_act.loc[0, "actual_units"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.buy_ratio_table(bad_neg_act)

    # Split fold across weeks of same SKU and invalid fold values (bool, NaN, fractional) rejected
    split_fold = valid.copy()
    split_fold.loc[0, "fold"] = 1
    with pytest.raises(ValueError, match="multiple folds"):
        calibrate.buy_ratio_table(split_fold)

    bool_fold_all = valid.copy()
    bool_fold_all["fold"] = True
    with pytest.raises(ValueError):
        calibrate.buy_ratio_table(bool_fold_all)

    bool_fold_obj = valid.copy()
    bool_fold_obj["fold"] = bool_fold_obj["fold"].astype(object)
    bool_fold_obj.loc[0, "fold"] = False
    with pytest.raises(ValueError):
        calibrate.buy_ratio_table(bool_fold_obj)

    for bad_fold in (np.nan, 1.5):
        bad_fold_df = valid.copy()
        bad_fold_df["fold"] = bad_fold_df["fold"].astype(float)
        bad_fold_df.loc[0, "fold"] = bad_fold
        with pytest.raises(ValueError):
            calibrate.buy_ratio_table(bad_fold_df)

    # Inconsistent and invalid boolean flags (is_low_conf and has_unseen) rejected
    split_low_conf = valid.copy()
    split_low_conf.loc[0, "is_low_conf"] = True
    with pytest.raises(ValueError, match="constant across all weeks"):
        calibrate.buy_ratio_table(split_low_conf)

    split_unseen = valid.copy()
    split_unseen.loc[0, "has_unseen"] = True
    with pytest.raises(ValueError, match="constant across all weeks"):
        calibrate.buy_ratio_table(split_unseen)

    nan_unseen = valid.copy()
    nan_unseen["has_unseen"] = nan_unseen["has_unseen"].astype(object)
    nan_unseen.loc[0, "has_unseen"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        calibrate.buy_ratio_table(nan_unseen)

    for bad_flag_val in (1, "False"):
        nonbool_unseen = valid.copy()
        nonbool_unseen["has_unseen"] = bad_flag_val
        with pytest.raises(ValueError, match="boolean values"):
            calibrate.buy_ratio_table(nonbool_unseen)

    # Invalid min_denominator values (zero, negative, NaN, inf, booleans) rejected
    for bad_denom in (0.0, -1.0, np.nan, np.inf, -np.inf, True, False, np.bool_(True)):
        with pytest.raises(ValueError):
            calibrate.buy_ratio_table(valid, min_denominator=bad_denom)  # type: ignore[arg-type]

    # A single tiny-forecast SKU is kept (no exclusion); denominator guard gives 16 / 1
    all_low = _make_oof_buy_ratio_frame(
        [("SKU-ONLY-LOW", 0, [2.0] * 8, [0.1] * 8, False, False)]
    )
    tiny_table = calibrate.buy_ratio_table(all_low)
    assert len(tiny_table) == 1
    assert list(tiny_table.columns) == calibrate.BUY_RATIO_COLUMNS
    assert tiny_table["ratio"].tolist() == pytest.approx([16.0])
    assert tiny_table.attrs["aggregation"]["n_denominator_guarded"] == 1
    tiny_report = calibrate.buy_ratio_report(all_low)
    json.dumps(tiny_report, allow_nan=False)
    assert tiny_report["rank_k"] == 1
    assert tiny_report["buy_ratio_quantile"] == pytest.approx(16.0)
    with pytest.raises(ValueError, match="empty"):
        calibrate.buy_ratio_quantile([])
