"""Unit tests for conformal interval calibration in calibrate.py."""

from __future__ import annotations

import json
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


def test_conformity_scores_covers_below_inside_and_above_bounds():
    df = _make_pred_df(
        p10=[10.0, 10.0, 10.0, 10.0],
        p50=[20.0, 20.0, 20.0, 20.0],
        p90=[30.0, 30.0, 30.0, 30.0],
        actual_units=[4.0, 18.0, 39.0, 10.0],
    )
    scores = calibrate.conformity_scores(df)
    # Row 0: below p10 -> 10 - 4 = +6
    # Row 1: inside [10, 30] -> max(10 - 18, 18 - 30) = max(-8, -12) = -8
    # Row 2: above p90 -> 39 - 30 = +9
    # Row 3: exactly on p10 -> max(0, -20) = 0
    np.testing.assert_allclose(scores, [6.0, -8.0, 9.0, 0.0], rtol=0.0, atol=1e-12)


def test_fit_offset_exact_finite_sample_order_statistic():
    # n = 9, target = 0.80 -> k = ceil(10 * 0.80) = 8 -> 8th smallest score
    # Unsorted scores: [-5, 12, -1, 4, 0, 7, -3, 2, 20] -> sorted: [-5, -3, -1, 0, 2, 4, 7, 12, 20]
    # 8th smallest (index 7) is 12.0.
    p10 = [20.0] * 9
    p50 = [25.0] * 9
    p90 = [30.0] * 9
    actual = [25.0, 42.0, 21.0, 34.0, 30.0, 37.0, 23.0, 32.0, 50.0]
    # Scores: [-5, 12, -1, 4, 0, 7, -3, 2, 20]
    df = _make_pred_df(p10, p50, p90, actual_units=actual, with_keys=False)

    offset_9 = calibrate.fit_offset(df, target_coverage=0.80)
    assert offset_9 == pytest.approx(12.0)

    # n = 10, target = 0.80 -> k = ceil(11 * 0.80) = ceil(8.8) = 9 -> 9th smallest score
    # Add score 15.0 (actual=45.0): sorted [-5, -3, -1, 0, 2, 4, 7, 12, 15, 20] -> 9th is 15.0.
    df_10 = _make_pred_df(
        p10 + [20.0], p50 + [25.0], p90 + [30.0], actual_units=actual + [45.0], with_keys=False
    )
    offset_10 = calibrate.fit_offset(df_10, target_coverage=0.80)
    assert offset_10 == pytest.approx(15.0)

    # n = 19, target = 0.80 -> k = ceil(20 * 0.80) = 16 (not 17 from float rounding!)
    # Scores 1.0..19.0 -> 16th smallest is 16.0.
    df_19 = _make_pred_df(
        [20.0] * 19,
        [25.0] * 19,
        [30.0] * 19,
        actual_units=[30.0 + float(s) for s in range(19, 0, -1)],
        with_keys=False,
    )
    assert calibrate.fit_offset(df_19, target_coverage=0.80) == pytest.approx(16.0)


def test_fit_offset_raises_when_k_exceeds_n_including_small_subgroup():
    # n = 1, 2, 3 have ceil((n + 1) * 0.80) = 2, 3, 4 > n -> must raise ValueError (never clamp)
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

    # Small subgroup calibration attempt (e.g. 3 rows in a rare subgroup) must fail loudly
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

    # n = 4 has ceil(5 * 0.80) = 4 <= n -> succeeds with exact max score
    df_4 = _make_pred_df(
        [10.0] * 4, [20.0] * 4, [30.0] * 4, actual_units=[31.0, 35.0, 32.0, 34.0], with_keys=False
    )
    assert calibrate.fit_offset(df_4, target_coverage=0.80) == pytest.approx(5.0)


def test_negative_conformity_correction_when_already_covering():
    # All 10 observations sit strictly inside [10, 50];
    # actual in [16..25] -> 10 - y in [-6..-15], y - 50 in [-34..-25] -> scores [-6..-15].
    df = _make_pred_df(
        p10=[10.0] * 10,
        p50=[30.0] * 10,
        p90=[50.0] * 10,
        actual_units=[16.0 + float(i) for i in range(10)],
        with_keys=False,
    )
    scores = calibrate.conformity_scores(df)
    np.testing.assert_allclose(scores, [-6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0, -13.0, -14.0, -15.0])

    # Sorted: [-15, -14, -13, -12, -11, -10, -9, -8, -7, -6], k=9 -> -7.0 (NOT clamped to 0!)
    offset = calibrate.fit_offset(df, target_coverage=0.80)
    assert offset == pytest.approx(-7.0)

    cal = calibrate.apply_calibration(df, offset)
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

    # Positive offset clips p10 at 0.0 without altering p50 or keys
    cal_pos = calibrate.apply_calibration(df, offset=6.0)
    pd.testing.assert_frame_equal(df, df_orig)  # input not mutated
    assert cal_pos.index.tolist() == [10, 20, 30, 40]
    assert cal_pos["sku_id"].tolist() == ["SKU-B", "SKU-A", "SKU-C", "SKU-D"]
    assert cal_pos["week_number"].tolist() == [3, 1, 8, 2]
    assert cal_pos["is_low_conf"].tolist() == [True, False, True, False]
    np.testing.assert_array_equal(cal_pos["p50"], df["p50"])
    np.testing.assert_allclose(cal_pos["p10"], [0.0, 4.0, 4.0, 0.0])
    np.testing.assert_allclose(cal_pos["p90"], [16.0, 36.0, 28.0, 10.0])

    # Large negative offset narrows but clamps p10 <= p50 <= p90 while keeping p50 exact
    cal_neg = calibrate.apply_calibration(df, offset=-5.0)
    np.testing.assert_array_equal(cal_neg["p50"], df["p50"])
    np.testing.assert_allclose(cal_neg["p10"], [5.0, 12.0, 15.0, 0.0])
    np.testing.assert_allclose(cal_neg["p90"], [5.0, 25.0, 20.0, 0.0])
    assert (cal_neg["p10"] >= 0.0).all()
    assert (cal_neg["p10"] <= cal_neg["p50"]).all()
    assert (cal_neg["p50"] <= cal_neg["p90"]).all()


def test_invalid_inputs_and_missing_values_raise_value_error():
    valid = _make_pred_df([5.0, 6.0], [10.0, 12.0], [15.0, 18.0], actual_units=[8.0, 14.0])

    # Empty frame
    with pytest.raises(ValueError, match="non-empty"):
        calibrate.fit_offset(valid.iloc[0:0])

    # Missing required columns
    with pytest.raises(ValueError, match="Missing required column"):
        calibrate.conformity_scores(valid.drop(columns=["actual_units"]))
    with pytest.raises(ValueError, match="Missing required column"):
        calibrate.apply_calibration(valid.drop(columns=["p90"]), offset=1.0)

    # NaN / Inf / non-numeric
    for bad_val in (np.nan, np.inf, -np.inf, "not_a_number"):
        bad_df = valid.copy()
        bad_df["p50"] = bad_df["p50"].astype(object)
        bad_df.iloc[0, bad_df.columns.get_loc("p50")] = bad_val
        with pytest.raises(ValueError):
            calibrate.apply_calibration(bad_df, offset=1.0)

        bad_act = valid.copy()
        bad_act["actual_units"] = bad_act["actual_units"].astype(object)
        bad_act.iloc[1, bad_act.columns.get_loc("actual_units")] = bad_val
        with pytest.raises(ValueError):
            calibrate.conformity_scores(bad_act)

    # Negative predictions or actuals
    neg_p10 = valid.copy()
    neg_p10.loc[0, "p10"] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.apply_calibration(neg_p10, offset=0.0)

    neg_actual = valid.copy()
    neg_actual.loc[0, "actual_units"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        calibrate.conformity_scores(neg_actual)

    # Inverted quantile ordering
    inv = valid.copy()
    inv.loc[0, "p10"] = 12.0
    inv.loc[0, "p50"] = 10.0
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        calibrate.apply_calibration(inv, offset=0.0)

    # Duplicate (sku_id, week_number)
    dup = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        calibrate.conformity_scores(dup)

    # Invalid offsets and target_coverage
    for bad_off in (np.nan, np.inf, -np.inf, True, "1.0"):
        with pytest.raises(ValueError):
            calibrate.apply_calibration(valid, offset=bad_off)  # type: ignore[arg-type]

    for bad_cov in (0.0, 1.0, -0.2, 1.2, np.nan):
        with pytest.raises(ValueError, match="target_coverage"):
            calibrate.fit_offset(valid, target_coverage=bad_cov)


def test_no_calibration_leakage_from_heldout_actuals_or_across_oof_folds():
    oof_cal = _make_pred_df(
        p10=[10.0] * 10,
        p50=[20.0] * 10,
        p90=[30.0] * 10,
        actual_units=[20.0] * 8 + [35.0, 38.0],
        with_keys=True,
    )
    oof_cal["fold"] = [0] * 5 + [1] * 5

    heldout = _make_pred_df(
        p10=[12.0, 15.0],
        p50=[22.0, 25.0],
        p90=[32.0, 35.0],
        actual_units=[22.0, 25.0],
        with_keys=True,
    )
    heldout_pert = heldout.copy()
    heldout_pert["actual_units"] = [999_999.0, 0.0]

    off_1 = calibrate.fit_offset(oof_cal)
    pred_1 = calibrate.apply_calibration(heldout, off_1)
    pred_2 = calibrate.apply_calibration(heldout_pert, calibrate.fit_offset(oof_cal))
    np.testing.assert_allclose(pred_1[["p10", "p50", "p90"]], pred_2[["p10", "p50", "p90"]])

    # Cross-fitted fold diagnostic: mutating fold 0 actuals must not change fold 0's fold offset (fitted on fold 1)
    rep_base = calibrate.calibration_report(oof_cal)
    oof_fold0_pert = oof_cal.copy()
    oof_fold0_pert.loc[oof_fold0_pert["fold"] == 0, "actual_units"] = 999_999.0
    rep_pert = calibrate.calibration_report(oof_fold0_pert)
    assert rep_base["fold_offsets"]["0"] == pytest.approx(rep_pert["fold_offsets"]["0"])


def test_interval_metrics_matches_compare_models_and_consumes_model_oof():
    # Verify exact parity with compare_models.score() / pack/evaluate.py formulas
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

    # End-to-end integration with model.oof_predictions()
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
    assert report["method"] == "cqr_global_additive"
    assert report["evaluation_scope"] == "in_sample_on_fitted_oof"
    assert report["after_label"] == "in_sample_calibrated_oof"
    assert np.isfinite(report["offset"])
    assert report["before"]["wape"] == pytest.approx(report["after"]["wape"])
    assert "cross_fitted_oof_after" in report
    assert report["cross_fitted_scope"] == "cross_fitted_oof_diagnostic_not_independent_holdout"
    assert len(report["fold_offsets"]) == 5


def test_apply_calibration_zero_offset_returns_unchanged_frame():
    df = _make_pred_df(
        p10=[0.0, 5.5, 12.0],
        p50=[3.0, 10.0, 20.0],
        p90=[6.0, 15.5, 30.0],
        actual_units=[2.0, 11.0, 18.0],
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

    # Even with all-zero actual_units (where WAPE/SIS divide by 0), report remains JSON compliant
    zero_actual_oof = oof.copy()
    zero_actual_oof["actual_units"] = 0.0
    zero_report = calibrate.calibration_report(zero_actual_oof)
    json.dumps(zero_report, allow_nan=False)

    # Supplied external offset evaluated on a small 2-row frame (where fit_offset would fail k > n)
    # must succeed and mark fit provenance as unavailable rather than inventing k / n_samples.
    small_eval = _make_pred_df(
        p10=[10.0, 12.0],
        p50=[20.0, 22.0],
        p90=[30.0, 32.0],
        actual_units=[15.0, 35.0],
        with_keys=True,
    )
    supplied_report = calibrate.calibration_report(small_eval, offset=4.0)
    json.dumps(supplied_report, allow_nan=False)
    assert supplied_report["offset"] == pytest.approx(4.0)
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
    # n = 10 -> k = 9. Scores contain repeated ties [5.0, 5.0, 5.0] across ranks 7, 8, 9, and 12.0 at rank 10.
    df = _make_pred_df(
        p10=[20.0] * 10,
        p50=[25.0] * 10,
        p90=[30.0] * 10,
        actual_units=[21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 35.0, 35.0, 35.0, 42.0],
        with_keys=False,
    )
    # Scores: [-1, -2, -3, -4, -5, -4, 5, 5, 5, 12] -> sorted: [-5, -4, -4, -3, -2, -1, 5, 5, 5, 12]
    # 9th smallest is 5.0; calibrated intervals cover 9/10 = 90% >= 80%.
    offset = calibrate.fit_offset(df, target_coverage=0.80)
    assert offset == pytest.approx(5.0)
    cal = calibrate.apply_calibration(df, offset)
    cov = float(np.mean((cal["actual_units"] >= cal["p10"]) & (cal["actual_units"] <= cal["p90"])))
    assert cov >= 0.80


def test_zero_lower_clipping_preserves_coverage_and_reports_diagnostics():
    # Rows 0..3 have p10 - offset < 0 (clipped at zero), with nonnegative actual_units
    df = _make_pred_df(
        p10=[2.0, 4.0, 6.0, 8.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0],
        p50=[10.0, 12.0, 14.0, 16.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0],
        p90=[18.0, 20.0, 22.0, 24.0, 40.0, 42.0, 44.0, 46.0, 48.0, 50.0],
        actual_units=[0.0, 1.0, 30.0, 34.0, 31.0, 33.0, 35.0, 37.0, 39.0, 65.0],
        with_keys=True,
    )
    # Conformity scores: [-2, -3, 8, 10, -9, -9, -9, -9, -9, 15] -> k=9th smallest is 10.0.
    offset = calibrate.fit_offset(df, target_coverage=0.80)
    assert offset == pytest.approx(10.0)

    y = df["actual_units"].to_numpy()
    unclipped_lo = df["p10"].to_numpy() - offset
    unclipped_hi = df["p90"].to_numpy() + offset
    unclipped_cov = float(np.mean((y >= unclipped_lo) & (y <= unclipped_hi)))

    cal = calibrate.apply_calibration(df, offset)
    clipped_cov = float(np.mean((y >= cal["p10"].to_numpy()) & (y <= cal["p90"].to_numpy())))
    assert clipped_cov == pytest.approx(unclipped_cov)
    np.testing.assert_array_equal(cal["p50"], df["p50"])

    rep_pos = calibrate.calibration_report(df, offset=offset)
    assert rep_pos["diagnostics"]["n_lower_clipped_zero"] == 4
    assert rep_pos["diagnostics"]["n_upper_raised_to_p50"] == 0

    # Check upper-bound raised diagnostic when negative offset shrinks past p50
    narrow_df = _make_pred_df(
        p10=[8.0, 10.0, 12.0, 14.0],
        p50=[12.0, 14.0, 16.0, 18.0],
        p90=[14.0, 16.0, 25.0, 28.0],
        actual_units=[12.0, 14.0, 16.0, 18.0],
        with_keys=False,
    )
    rep_neg = calibrate.calibration_report(narrow_df, offset=-5.0)
    # p90 + (-5) < p50 on rows 0 (9 < 12) and 1 (11 < 14) -> raised to preserve p90 >= p50
    assert rep_neg["diagnostics"]["n_upper_raised_to_p50"] == 2
    assert rep_neg["diagnostics"]["n_lower_clipped_zero"] == 0
