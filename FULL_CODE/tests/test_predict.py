"""Unit tests for final-mode prediction pipeline in predict.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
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
import predict  # noqa: E402
import similarity  # noqa: E402


class _WeekConditionalModel:
    """Stub quantile predictor keyed by week_number for zero-guard integration tests."""

    def __init__(self, values_by_week: dict[int, float], default: float = 20.0):
        self.values_by_week = dict(values_by_week)
        self.default = float(default)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        weeks = X["week_number"].to_numpy(dtype=int)
        return np.array([self.values_by_week.get(int(w), self.default) for w in weeks], dtype=float)


def _make_110_dim_history(n_skus: int = 50, start_idx: int = 0, prefix: str = "HIST") -> pd.DataFrame:
    """Build synthetic SKU attribute table spanning all 110 final-mode dimensions."""
    categories = ["apparel", "footwear", "home_textiles", "kitchenware"]
    sub_categories = [
        "bedsheets", "cookware", "curtains", "dinnerware",
        "ethnic_footwear", "jeans", "kurtas", "rainwear",
        "sarees", "sneakers", "t_shirts", "winterwear",
    ]
    price_bands = ["value", "mid", "premium"]
    brand_tiers = ["private_label", "national_brand", "premium_brand"]
    colours = [
        "Black", "White", "Navy Blue", "Off White", "Multicolour",
        "Light Wash Blue", "Pastel Pink", "Charcoal Grey", "Mustard Yellow", "Grey",
        "Red", "Blue", "Green", "Yellow", "Pink",
        "Maroon", "Olive", "Beige", "Brown", "Purple",
        "Peach", "Coral", "Mint", "Gold", "Silver",
        "Steel Silver", "Cream", "Orange", "Rust", "Khaki",
        "Wine", "Lavender", "Turquoise", "Magenta",
    ]
    materials = [""] + [f"Material_{i:02d}" for i in range(1, 50)]

    rows = []
    for offset in range(n_skus):
        i = start_idx + offset
        rows.append({
            "sku_id": f"{prefix}-{i + 1:04d}",
            "sku_name": f"Product {i + 1} - {colours[i % len(colours)]}",
            "category": categories[i % len(categories)],
            "sub_category": sub_categories[i % len(sub_categories)],
            "colour": colours[i % len(colours)],
            "material": materials[i % len(materials)],
            "price_inr": 500 + 25 * (i % 40),
            "price_band": price_bands[i % len(price_bands)],
            "brand_tier": brand_tiers[i % len(brand_tiers)],
            "launch_date": "2024-06-03",
            "launch_month": (i % 12) + 1,
            "marketing_spend_flag": i % 2,
        })
    return pd.DataFrame(rows)


def _make_curves(sku_ids: pd.Series | list[str]) -> pd.DataFrame:
    rows = []
    for idx, sid in enumerate(sku_ids):
        base = 40.0 + 12.0 * (idx % 6)
        for wk in range(1, config.HORIZON + 1):
            rows.append({
                "sku_id": sid,
                "week_number": wk,
                "national_units": base + 3.0 * wk,
            })
    return pd.DataFrame(rows)


def _fit_synthetic_bundle_oof_and_q() -> tuple[dict, pd.DataFrame, float, pd.DataFrame]:
    """Fit a small 110-D final model bundle, OOF frame, and CQR calibration quantile q."""
    full_attrs = _make_110_dim_history(n_skus=60, prefix="HIST")
    eligible_attrs = full_attrs.iloc[:50].reset_index(drop=True)
    curves = _make_curves(eligible_attrs["sku_id"])

    bundle = model.fit_full_model(full_attrs, curves, mode="final")
    oof_df = model.oof_predictions(eligible_attrs, curves, n_splits=5, mode="final")
    q = calibrate.fit_offset(oof_df)
    return bundle, oof_df, q, full_attrs


def _fit_synthetic_bundle_and_q() -> tuple[dict, float, pd.DataFrame]:
    """Fit a small 110-D final model bundle and CQR calibration quantile q."""
    bundle, _, q, full_attrs = _fit_synthetic_bundle_oof_and_q()
    return bundle, q, full_attrs


def _stamp_artifact_pair(
    bundle: dict,
    cal_report: dict,
    run_id: str = "synthetic-run-001",
    **setting_overrides,
) -> tuple[dict, dict]:
    """Attach matching provenance run_id and settings to bundle and calibration report."""
    settings = predict.build_artifact_settings(**setting_overrides)
    return (
        {**bundle, "run_id": run_id, "settings": dict(settings)},
        {**cal_report, "run_id": run_id, "settings": dict(settings)},
    )


def test_predict_150_skus_creates_valid_1200_row_submission(tmp_path: Path):
    bundle, q, _ = _fit_synthetic_bundle_and_q()
    new_skus_150 = _make_110_dim_history(n_skus=150, start_idx=0, prefix="NEW")
    # Inject unseen colour & material on one SKU to confirm inference works without encoder refit
    new_skus_150.loc[0, "colour"] = "Lilac"
    new_skus_150.loc[0, "material"] = "Velvet"

    out_path = tmp_path / "nested_out" / "submission" / "R4_predictions.csv"
    preds_df, saved_path = predict.run_prediction_pipeline(
        new_skus_df=new_skus_150,
        model_bundle=bundle,
        calibration_offset=q,
        output_path=out_path,
        expected_skus=150,
    )

    assert saved_path == out_path
    assert out_path.exists()
    assert list(preds_df.columns) == ["sku_id", "week_number", "p10", "p50", "p90"]
    assert len(preds_df) == 1200
    assert preds_df["sku_id"].nunique() == 150
    assert (preds_df.groupby("sku_id")["week_number"].count() == config.HORIZON).all()
    assert not preds_df.duplicated(["sku_id", "week_number"]).any()
    assert np.isfinite(preds_df[["p10", "p50", "p90"]].to_numpy()).all()
    assert (preds_df["p10"] >= 0.0).all()
    assert (preds_df["p10"] <= preds_df["p50"]).all()
    assert (preds_df["p50"] <= preds_df["p90"]).all()

    written = pd.read_csv(out_path, dtype={"sku_id": str})
    assert list(written.columns) == ["sku_id", "week_number", "p10", "p50", "p90"]
    assert len(written) == 1200
    validated = compare_models.validate_submission(written)
    assert len(validated) == 1200


def test_predict_applies_calibration_and_preserves_p50_and_diagnostics():
    bundle, q, _ = _fit_synthetic_bundle_and_q()
    new_skus = _make_110_dim_history(n_skus=8, start_idx=100, prefix="EVAL")
    new_skus.loc[0, "colour"] = "Neon Green"
    new_skus.loc[0, "material"] = "Bamboo Blend"

    preds_uncal = predict.predict_new_skus(
        new_skus, bundle, calibration_offset=0.0, expected_skus=8
    )
    preds_cal, details = predict.predict_with_details(
        new_skus, bundle, calibration_offset=q, expected_skus=8
    )
    expected_cal = calibrate.apply_calibration(preds_uncal, q)

    np.testing.assert_array_equal(preds_cal["p50"], preds_uncal["p50"])
    np.testing.assert_allclose(preds_cal["p10"], expected_cal["p10"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(preds_cal["p90"], expected_cal["p90"], rtol=0.0, atol=1e-12)

    # Unseen SKU is flagged in details while default fallback remains False
    unseen_rows = details[details["sku_id"] == "EVAL-0101"]
    assert bool(unseen_rows["has_unseen"].all()) is True
    assert bool(unseen_rows["is_low_conf"].all()) is True


def test_artifact_roundtrip_and_cli_execution(tmp_path: Path):
    bundle, oof_df, _, _ = _fit_synthetic_bundle_oof_and_q()
    cal_report = calibrate.calibration_report(oof_df)
    bundle_art, cal_art = _stamp_artifact_pair(bundle, cal_report, run_id="cli-roundtrip-001")
    new_skus_150 = _make_110_dim_history(n_skus=150, prefix="CLI")

    new_csv = tmp_path / "new_skus.csv"
    model_path = tmp_path / "artifacts" / "model_bundle.joblib"
    cal_path = tmp_path / "artifacts" / "calibration.json"
    out_csv = tmp_path / "submission" / "R4_predictions.csv"

    model_path.parent.mkdir(parents=True, exist_ok=True)
    new_skus_150.to_csv(new_csv, index=False)
    joblib.dump(bundle_art, model_path)
    cal_path.write_text(json.dumps(cal_art, allow_nan=False), encoding="utf-8")

    rc = predict.main([
        "--new-skus", str(new_csv),
        "--model", str(model_path),
        "--calibration", str(cal_path),
        "--output", str(out_csv),
        "--expected-skus", "150",
    ])
    assert rc == 0
    assert out_csv.exists()
    out_df = pd.read_csv(out_csv, dtype={"sku_id": str})
    assert len(out_df) == 1200
    assert out_df["sku_id"].nunique() == 150


def test_missing_inputs_and_artifacts_raise_useful_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="new_skus.csv|not found"):
        predict.load_new_skus_table(tmp_path / "missing_new_skus.csv")

    with pytest.raises(FileNotFoundError, match="model artifact"):
        predict.load_model_bundle(tmp_path / "missing_model.joblib")

    with pytest.raises(FileNotFoundError, match="calibration artifact"):
        predict.load_calibration_offset(tmp_path / "missing_cal.json")

    bad_cal = tmp_path / "bad_cal.json"
    bad_cal.write_text(
        json.dumps({"method": "cqr_normalized_median", "q": None}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="numeric"):
        predict.load_calibration_offset(bad_cal)

    rc = predict.main([
        "--new-skus", str(tmp_path / "missing.csv"),
        "--model", str(tmp_path / "missing.joblib"),
        "--calibration", str(tmp_path / "missing.json"),
        "--output", str(tmp_path / "out.csv"),
    ])
    assert rc == 1


def test_validation_rejects_baseline_wrong_sku_count_and_invalid_frames():
    bundle, q, _ = _fit_synthetic_bundle_and_q()
    small_skus = _make_110_dim_history(n_skus=10, prefix="SMALL")

    with pytest.raises(ValueError, match="final"):
        predict.predict_new_skus(small_skus, bundle, q, mode="baseline")

    with pytest.raises(ValueError, match="150"):
        predict.predict_new_skus(small_skus, bundle, q, expected_skus=150)

    with pytest.raises(ValueError, match="missing required attribute"):
        predict.validate_new_skus_df(small_skus.drop(columns=["price_inr"]))

    dup_skus = pd.concat([small_skus, small_skus.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate sku_id"):
        predict.validate_new_skus_df(dup_skus)

    nan_skus = small_skus.copy()
    nan_skus.loc[0, "price_inr"] = np.nan
    with pytest.raises(ValueError, match="missing or non-finite"):
        predict.validate_new_skus_df(nan_skus)

    with pytest.raises(ValueError, match="must be finite"):
        predict.predict_new_skus(small_skus, bundle, calibration_offset=float("nan"))

    with pytest.raises(ValueError, match="missing required keys"):
        predict.validate_model_bundle({"models": {}})

    # Check validate_predictions catches ordering/negative/incomplete-week bugs
    bad_preds = pd.DataFrame({
        "sku_id": ["S1"] * 8,
        "week_number": [1, 2, 3, 4, 5, 6, 7, 8],
        "p10": [10.0] * 8,
        "p50": [5.0] * 8,  # p10 > p50
        "p90": [15.0] * 8,
    })
    with pytest.raises(ValueError, match="p10 <= p50 <= p90"):
        predict.validate_predictions(bad_preds)

    short_preds = bad_preds.iloc[:7].copy()
    short_preds["p10"] = 2.0
    with pytest.raises(ValueError, match="8 forecast weeks"):
        predict.validate_predictions(short_preds)


def test_load_calibration_offset_from_calibration_report_and_method_checks(tmp_path: Path):
    bundle, oof_df, q, _ = _fit_synthetic_bundle_oof_and_q()
    report = calibrate.calibration_report(oof_df)
    assert report["method"] == "cqr_normalized_median"

    _, stamped_report = _stamp_artifact_pair(bundle, report, run_id="cal-test-001")
    report_path = tmp_path / "calibration.json"
    report_path.write_text(json.dumps(stamped_report, allow_nan=False), encoding="utf-8")
    assert predict.load_calibration_offset(report_path) == pytest.approx(q, rel=0.0, abs=1e-12)

    offset_only_payload = {
        "method": "cqr_normalized_median",
        "offset": q,
        "run_id": "cal-test-002",
        "settings": predict.build_artifact_settings(),
    }
    offset_only_path = tmp_path / "cal_offset_only.json"
    offset_only_path.write_text(json.dumps(offset_only_payload, allow_nan=False), encoding="utf-8")
    assert predict.load_calibration_offset(offset_only_path) == pytest.approx(q, rel=0.0, abs=1e-12)

    # Missing run_id / settings fail clearly rather than bypassing artifact pairing
    legacy_no_meta = tmp_path / "legacy_no_meta.json"
    legacy_no_meta.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required provenance metadata"):
        predict.load_calibration_offset(legacy_no_meta)

    missing_method = tmp_path / "missing_method.json"
    missing_method.write_text(
        json.dumps({"q": q, "offset": q, "run_id": "r1", "settings": predict.build_artifact_settings()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required 'method'"):
        predict.load_calibration_offset(missing_method)

    scalar_cal = tmp_path / "scalar.json"
    scalar_cal.write_text(json.dumps(0.25), encoding="utf-8")
    with pytest.raises(ValueError, match="cqr_normalized_median"):
        predict.load_calibration_offset(scalar_cal)

    incompat = tmp_path / "incompat_method.json"
    incompat.write_text(
        json.dumps({
            "method": "cqr_global_additive",
            "q": q,
            "offset": q,
            "run_id": "r1",
            "settings": predict.build_artifact_settings(),
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incompatible calibration method"):
        predict.load_calibration_offset(incompat)

    blank_method = tmp_path / "blank_method.json"
    blank_method.write_text(
        json.dumps({"method": "", "q": q, "run_id": "r1", "settings": predict.build_artifact_settings()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required 'method'"):
        predict.load_calibration_offset(blank_method)

    mismatch = tmp_path / "mismatch.json"
    mismatch.write_text(
        json.dumps({
            "method": "cqr_normalized_median",
            "q": 0.1,
            "offset": 0.5,
            "run_id": "r1",
            "settings": predict.build_artifact_settings(),
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mismatched"):
        predict.load_calibration_offset(mismatch)


def test_validate_model_bundle_checks_sales_encoder_and_models():
    bundle, _, _ = _fit_synthetic_bundle_and_q()
    predict.validate_model_bundle(bundle)

    # Pool sales must be 2D with HORIZON columns
    bad_sales_1d = {**bundle, "pool": {**bundle["pool"], "sales": bundle["pool"]["sales"].ravel()}}
    with pytest.raises(ValueError, match="2D array"):
        predict.validate_model_bundle(bad_sales_1d)

    bad_sales_horizon = {
        **bundle,
        "pool": {**bundle["pool"], "sales": bundle["pool"]["sales"][:, : config.HORIZON - 1]},
    }
    with pytest.raises(ValueError, match=str(config.HORIZON)):
        predict.validate_model_bundle(bad_sales_horizon)

    # Encoder schema checks
    enc_missing_stats = {
        **bundle,
        "encoder": {k: v for k, v in bundle["encoder"].items() if k != "price_stats"},
    }
    with pytest.raises(ValueError, match="missing required fields"):
        predict.validate_model_bundle(enc_missing_stats)

    enc_empty_colour = {**bundle, "encoder": {**bundle["encoder"], "colour": []}}
    with pytest.raises(ValueError, match="non-empty list"):
        predict.validate_model_bundle(enc_empty_colour)

    first_sub = next(iter(bundle["encoder"]["price_stats"]))
    bad_stats = {
        **bundle["encoder"]["price_stats"],
        first_sub: {"mean": 500.0, "std": 0.0},
    }
    enc_bad_std = {**bundle, "encoder": {**bundle["encoder"], "price_stats": bad_stats}}
    with pytest.raises(ValueError, match="positive"):
        predict.validate_model_bundle(enc_bad_std)

    # Quantile model callable checks
    missing_q = {**bundle, "models": {k: v for k, v in bundle["models"].items() if k != 0.9}}
    with pytest.raises(ValueError, match="quantile models"):
        predict.validate_model_bundle(missing_q)

    bad_pred = {**bundle, "models": {**bundle["models"], 0.5: "not-a-model"}}
    with pytest.raises(ValueError, match="callable predict"):
        predict.validate_model_bundle(bad_pred)

    # Mismatched feature_columns & cat_avg shape checks
    bad_fcols = {**bundle, "feature_columns": bundle["feature_columns"][:-1]}
    with pytest.raises(ValueError, match="feature_columns"):
        predict.validate_model_bundle(bad_fcols)

    bad_cat_avg = {**bundle, "cat_avg": {"__overall__": np.ones(config.HORIZON - 1)}}
    with pytest.raises(ValueError, match="length 8"):
        predict.validate_model_bundle(bad_cat_avg)


def test_load_new_skus_table_reads_csv_and_validates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    bundle, q, _ = _fit_synthetic_bundle_and_q()
    valid_skus = _make_110_dim_history(n_skus=6, prefix="CSVNEW")
    valid_skus.loc[0, "colour"] = "Baby Pink"
    valid_skus.loc[1, "colour"] = "Off-White"
    valid_skus.loc[2, "colour"] = "Gray"
    valid_skus.loc[3, "material"] = ""
    valid_skus["discontinued_date"] = ""

    csv_path = tmp_path / "new_skus.csv"
    valid_skus.to_csv(csv_path, index=False)

    loaded = predict.load_new_skus_table(csv_path)
    assert list(loaded.columns) == predict.REQUIRED_NEW_SKU_ATTRS
    assert "discontinued_date" not in loaded.columns
    assert loaded.loc[3, "material"] == "unknown"

    monkeypatch.setenv("R4_DATA", str(tmp_path))
    discovered = predict.load_new_skus_table(None)
    pd.testing.assert_frame_equal(loaded, discovered)

    out_path = tmp_path / "csv_sub.csv"
    preds_df, saved_path = predict.run_prediction_pipeline(
        loaded, bundle, q, output_path=out_path, expected_skus=6
    )
    assert saved_path == out_path
    assert len(preds_df) == 6 * config.HORIZON

    # Missing required column
    no_colour_csv = tmp_path / "no_colour.csv"
    valid_skus.drop(columns=["colour"]).to_csv(no_colour_csv, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        predict.load_new_skus_table(no_colour_csv)

    # All-blank colour column (previously crashed data._clean_attributes with AttributeError)
    nan_colour = valid_skus.copy()
    nan_colour["colour"] = np.nan
    nan_colour_csv = tmp_path / "nan_colour.csv"
    nan_colour.to_csv(nan_colour_csv, index=False)
    with pytest.raises(ValueError, match="colour"):
        predict.load_new_skus_table(nan_colour_csv)

    # Numeric colour values
    num_colour = valid_skus.copy()
    num_colour["colour"] = 123
    num_colour_csv = tmp_path / "num_colour.csv"
    num_colour.to_csv(num_colour_csv, index=False)
    with pytest.raises(ValueError, match="colour"):
        predict.load_new_skus_table(num_colour_csv)

    mixed_num_colour = valid_skus.copy()
    mixed_num_colour.loc[1, "colour"] = "456"
    mixed_num_csv = tmp_path / "mixed_num_colour.csv"
    mixed_num_colour.to_csv(mixed_num_csv, index=False)
    with pytest.raises(ValueError, match="colour"):
        predict.load_new_skus_table(mixed_num_csv)

    # Empty, header-only, and malformed CSV files
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        predict.load_new_skus_table(empty_csv)

    header_only_csv = tmp_path / "header_only.csv"
    valid_skus.iloc[:0].to_csv(header_only_csv, index=False)
    with pytest.raises(ValueError, match="no data rows"):
        predict.load_new_skus_table(header_only_csv)

    bad_utf8_csv = tmp_path / "bad_bytes.csv"
    bad_utf8_csv.write_bytes(b"\xff\xfe\x00\x00bad,csv")
    with pytest.raises(ValueError, match="Malformed"):
        predict.load_new_skus_table(bad_utf8_csv)


def test_predict_pipeline_p50_below_one_zero_guard():
    full_attrs = _make_110_dim_history(n_skus=45, prefix="ZHIST")
    eligible_attrs = full_attrs.iloc[:35].reset_index(drop=True)
    curves = _make_curves(eligible_attrs["sku_id"])
    # Week 1 = 0.0, Week 2 = 0.6, Weeks 3..8 = 20.0 across all pool SKUs
    curves.loc[curves["week_number"] == 1, "national_units"] = 0.0
    curves.loc[curves["week_number"] == 2, "national_units"] = 0.6
    curves.loc[curves["week_number"] >= 3, "national_units"] = 20.0

    bundle = model.fit_full_model(full_attrs, curves, mode="final")
    bundle["models"] = {
        0.1: _WeekConditionalModel({1: 0.0, 2: 0.1}, default=12.0),
        0.5: _WeekConditionalModel({1: 0.0, 2: 0.4}, default=20.0),
        0.9: _WeekConditionalModel({1: 0.0, 2: 0.9}, default=28.0),
    }

    eval_skus = _make_110_dim_history(n_skus=3, start_idx=0, prefix="ZNEW")
    q = 1.5
    preds_cal, details = predict.predict_with_details(
        eval_skus, bundle, calibration_offset=q, expected_skus=3
    )

    assert np.isfinite(preds_cal[["p10", "p50", "p90"]].to_numpy()).all()
    assert (preds_cal["p10"] >= 0.0).all()
    assert (preds_cal["p10"] <= preds_cal["p50"]).all()
    assert (preds_cal["p50"] <= preds_cal["p90"]).all()
    np.testing.assert_allclose(preds_cal["p50"], details["uncalibrated_p50"], atol=1e-12)

    # Week 1: blend=0.0, raw_q50=0.0 -> p50 == 0.0 (zero-guarded)
    wk1 = details[details["week_number"] == 1]
    np.testing.assert_allclose(wk1["p50"], 0.0, atol=1e-12)
    np.testing.assert_allclose(wk1["p10"], 0.0, atol=1e-12)
    np.testing.assert_allclose(wk1["p90"], 0.0, atol=1e-12)

    # Week 2: blend=0.6, raw=(0.1, 0.4, 0.9) -> uncal_p50=0.5 < 1.0, uncal_p10=0.2, uncal_p90=1.0
    # Zero-guard ignores q*p50 scaling and preserves exact difference spreads
    wk2 = details[details["week_number"] == 2]
    np.testing.assert_allclose(wk2["uncalibrated_p50"], 0.5, atol=1e-12)
    np.testing.assert_allclose(wk2["p10"], wk2["uncalibrated_p10"], atol=1e-12)
    np.testing.assert_allclose(wk2["p90"], wk2["uncalibrated_p90"], atol=1e-12)

    # Weeks 3..8: p50 == 20.0 >= 1.0 -> median-scaled delta = q * p50 = 30.0
    wk3 = details[details["week_number"] >= 3]
    np.testing.assert_allclose(wk3["p50"], 20.0, atol=1e-12)
    np.testing.assert_allclose(wk3["p10"], 0.0, atol=1e-12)
    np.testing.assert_allclose(wk3["p90"], wk3["uncalibrated_p90"] + q * 20.0, atol=1e-12)


def test_low_confidence_sku_retains_unadjusted_blend_when_fallback_disabled():
    bundle, _, q, _ = _fit_synthetic_bundle_oof_and_q()
    eval_skus = _make_110_dim_history(n_skus=4, start_idx=200, prefix="LOWCONF")
    eval_skus.loc[0, "category"] = "apparel"
    eval_skus.loc[0, "colour"] = "Neon Green"
    eval_skus.loc[0, "material"] = "Bamboo Blend"
    eval_skus.loc[0, "price_inr"] = 9500

    # Default use_confidence_fallback=False
    _, details_default = predict.predict_with_details(
        eval_skus, bundle, calibration_offset=q, expected_skus=4
    )
    _, details_fallback = predict.predict_with_details(
        eval_skus,
        bundle,
        calibration_offset=q,
        use_confidence_fallback=True,
        expected_skus=4,
    )

    sku_row = eval_skus.iloc[0]
    pool = bundle["pool"]
    target_vec = similarity.features(sku_row, encoder=bundle["encoder"], mode="final")
    near_idx, dists = similarity.find_neighbours(
        target_vec,
        pool["features"],
        k=config.K_NEIGHBOURS,
        mode="final",
        pool_sku_ids=pool["sku_ids"],
    )
    pure_knn_blend = similarity.blend(
        pool["sales"][near_idx], dists, is_low_conf=False, mode="final"
    )
    cat_curve = bundle["cat_avg"]["apparel"]
    expected_fallback_blend = 0.5 * pure_knn_blend + 0.5 * cat_curve

    assert not np.allclose(pure_knn_blend, expected_fallback_blend)

    default_rows = details_default[details_default["sku_id"] == sku_row["sku_id"]].sort_values("week_number")
    fallback_rows = details_fallback[details_fallback["sku_id"] == sku_row["sku_id"]].sort_values("week_number")

    assert bool(default_rows["is_low_conf"].all()) is True
    assert bool(default_rows["has_unseen"].all()) is True
    np.testing.assert_allclose(default_rows["analogue_blend"], pure_knn_blend, atol=1e-12)
    np.testing.assert_allclose(fallback_rows["analogue_blend"], expected_fallback_blend, atol=1e-12)


def test_explicit_final_mode_ignores_conflicting_global_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    bundle, oof_df, q, _ = _fit_synthetic_bundle_oof_and_q()
    cal_report = calibrate.calibration_report(oof_df)
    bundle_art, cal_art = _stamp_artifact_pair(bundle, cal_report, run_id="mode-override-001")
    eval_skus = _make_110_dim_history(n_skus=6, start_idx=50, prefix="MCONF")

    ref_preds = predict.predict_new_skus(
        eval_skus, bundle, calibration_offset=q, mode="final", expected_skus=6
    )

    csv_path = tmp_path / "new_skus.csv"
    model_path = tmp_path / "model_bundle.joblib"
    cal_path = tmp_path / "calibration.json"
    out_art = tmp_path / "sub_art.csv"
    out_cli = tmp_path / "sub_cli.csv"

    eval_skus.to_csv(csv_path, index=False)
    joblib.dump(bundle_art, model_path)
    cal_path.write_text(json.dumps(cal_art, allow_nan=False), encoding="utf-8")

    # Simulate conflicting global MODE="baseline" across config/model/predict
    monkeypatch.setattr(config, "MODE", "baseline")
    monkeypatch.setattr(model, "MODE", "baseline")
    monkeypatch.setattr(predict, "MODE", "baseline")

    predict._validate_pool(
        bundle["pool"], bundle["encoder"], bundle["feature_columns"], mode="final"
    )
    with pytest.raises(ValueError, match="final"):
        predict._validate_pool(
            bundle["pool"], bundle["encoder"], bundle["feature_columns"], mode="baseline"
        )

    predict.validate_model_bundle(bundle, mode="final")
    reloaded = predict.load_model_bundle(model_path, mode="final")

    preds_direct, _ = predict.predict_with_details(
        eval_skus, reloaded, q, mode="final", expected_skus=6
    )
    pd.testing.assert_frame_equal(preds_direct, ref_preds)

    preds_art, _ = predict.predict_from_artifacts(
        new_skus_path=csv_path,
        model_path=model_path,
        calibration_path=cal_path,
        output_path=out_art,
        mode="final",
        expected_skus=6,
    )
    pd.testing.assert_frame_equal(preds_art, ref_preds)

    rc_explicit = predict.main([
        "--new-skus", str(csv_path),
        "--model", str(model_path),
        "--calibration", str(cal_path),
        "--output", str(out_cli),
        "--expected-skus", "6",
        "--mode", "final",
    ])
    assert rc_explicit == 0
    pd.testing.assert_frame_equal(
        pd.read_csv(out_cli, dtype={"sku_id": str}),
        ref_preds,
    )

    rc_default = predict.main([
        "--new-skus", str(csv_path),
        "--model", str(model_path),
        "--calibration", str(cal_path),
        "--output", str(tmp_path / "sub_fail.csv"),
        "--expected-skus", "6",
    ])
    assert rc_default == 1


def test_artifact_pair_provenance_validation(tmp_path: Path):
    bundle, oof_df, q, _ = _fit_synthetic_bundle_oof_and_q()
    cal_report = calibrate.calibration_report(oof_df)
    eval_skus = _make_110_dim_history(n_skus=6, start_idx=20, prefix="PAIR")
    expected_preds = predict.predict_new_skus(
        eval_skus, bundle, calibration_offset=q, mode="final", expected_skus=6
    )

    csv_path = tmp_path / "new_skus.csv"
    eval_skus.to_csv(csv_path, index=False)

    # 1. Valid matching pair predicts identically
    good_bundle, good_cal = _stamp_artifact_pair(bundle, cal_report, run_id="pair-ok-001")
    good_model_path = tmp_path / "good_model.joblib"
    good_cal_path = tmp_path / "good_cal.json"
    joblib.dump(good_bundle, good_model_path)
    good_cal_path.write_text(json.dumps(good_cal, allow_nan=False), encoding="utf-8")

    paired_preds, _ = predict.predict_from_artifacts(
        new_skus_path=csv_path,
        model_path=good_model_path,
        calibration_path=good_cal_path,
        output_path=tmp_path / "good_sub.csv",
        expected_skus=6,
    )
    pd.testing.assert_frame_equal(paired_preds, expected_preds)

    # 2. Missing metadata on saved artifacts fails clearly
    raw_model_path = tmp_path / "raw_model.joblib"
    raw_cal_path = tmp_path / "raw_cal.json"
    joblib.dump(bundle, raw_model_path)
    raw_cal_path.write_text(json.dumps(cal_report, allow_nan=False), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required provenance metadata"):
        predict.load_model_bundle(raw_model_path)
    with pytest.raises(ValueError, match="missing required provenance metadata"):
        predict.predict_from_artifacts(
            new_skus_path=csv_path,
            model_path=raw_model_path,
            calibration_path=good_cal_path,
            output_path=tmp_path / "sub_err1.csv",
            expected_skus=6,
        )
    with pytest.raises(ValueError, match="missing required provenance metadata"):
        predict.predict_from_artifacts(
            new_skus_path=csv_path,
            model_path=good_model_path,
            calibration_path=raw_cal_path,
            output_path=tmp_path / "sub_err2.csv",
            expected_skus=6,
        )

    # Partial settings dict missing a required key fails clearly
    incomplete_settings_cal = {
        **good_cal,
        "settings": {k: v for k, v in good_cal["settings"].items() if k != "target_coverage"},
    }
    incomplete_cal_path = tmp_path / "incomplete_cal.json"
    incomplete_cal_path.write_text(json.dumps(incomplete_settings_cal, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key"):
        predict.load_calibration_offset(incomplete_cal_path)

    # 3. Mismatched run_id between model_bundle and calibration.json
    _, other_run_cal = _stamp_artifact_pair(bundle, cal_report, run_id="pair-other-999")
    other_cal_path = tmp_path / "other_cal.json"
    other_cal_path.write_text(json.dumps(other_run_cal, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="run_id mismatch"):
        predict.predict_from_artifacts(
            new_skus_path=csv_path,
            model_path=good_model_path,
            calibration_path=other_cal_path,
            output_path=tmp_path / "sub_err3.csv",
            expected_skus=6,
        )

    # 4. Mismatched settings with identical run_id
    for key, bad_value in [
        ("k", 3),
        ("percentile", 80.0),
        ("use_confidence_fallback", True),
        ("target_coverage", 0.90),
    ]:
        bad_cal = {
            **good_cal,
            "settings": {**good_cal["settings"], key: bad_value},
        }
        if key == "target_coverage":
            bad_cal["target_coverage"] = bad_value
        bad_cal_path = tmp_path / f"mismatch_{key}.json"
        bad_cal_path.write_text(json.dumps(bad_cal, allow_nan=False), encoding="utf-8")
        with pytest.raises(ValueError, match=f"Incompatible settings.*{key}"):
            predict.predict_from_artifacts(
                new_skus_path=csv_path,
                model_path=good_model_path,
                calibration_path=bad_cal_path,
                output_path=tmp_path / f"sub_mismatch_{key}.csv",
                expected_skus=6,
            )

    # 5. Caller inference flags conflicting with artifact metadata fail clearly
    with pytest.raises(ValueError, match="Incompatible prediction setting 'k'"):
        predict.predict_from_artifacts(
            new_skus_path=csv_path,
            model_path=good_model_path,
            calibration_path=good_cal_path,
            output_path=tmp_path / "sub_bad_k.csv",
            k=3,
            expected_skus=6,
        )
    with pytest.raises(ValueError, match="use_confidence_fallback"):
        predict.predict_from_artifacts(
            new_skus_path=csv_path,
            model_path=good_model_path,
            calibration_path=good_cal_path,
            output_path=tmp_path / "sub_bad_fb.csv",
            use_confidence_fallback=True,
            expected_skus=6,
        )
