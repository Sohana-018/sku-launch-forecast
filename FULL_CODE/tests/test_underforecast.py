"""Tests for log1p target transform with smearing and volume-weighted training."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
import model


def _sample_inputs(n_skus: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.SEED)
    sku_ids = np.array([f"SKU_{i}" for i in range(n_skus)])
    feats = rng.normal(size=(n_skus, 4))
    scales = np.linspace(10.0, 200.0, n_skus)
    sales = np.vstack([scale * np.linspace(0.8, 1.3, config.HORIZON) for scale in scales])
    blends = sales * 0.95
    return sku_ids, feats, blends, sales


def test_raw_fit_unchanged_and_log1p_smearing_bounds() -> None:
    sku_ids, feats, blends, sales = _sample_inputs()
    X, y, keys = model.build_training_table(sku_ids, feats, blends, sales=sales, volume_weighted=False)
    assert "sample_weight" not in keys.columns

    raw_default = model.fit_quantile_models(X, y)
    raw_explicit = model.fit_quantile_models(X, y, target_transform="raw")
    assert set(raw_default.keys()) == set(config.QUANTILES)
    assert set(raw_explicit.keys()) == set(config.QUANTILES)

    preds_default = model.predict_quantile_bands(raw_default, X, X["analogue_blend"])
    preds_explicit = model.predict_quantile_bands(raw_explicit, X, X["analogue_blend"])
    pd.testing.assert_frame_equal(preds_default, preds_explicit)

    # Exact log1p <-> expm1 mathematical round-trip leaves raw targets unchanged.
    y_arr = y.to_numpy(dtype=float)
    np.testing.assert_allclose(np.expm1(np.log1p(y_arr)), y_arr, rtol=1e-12, atol=1e-12)

    log_models = model.fit_quantile_models(X, y, target_transform="log1p")
    assert log_models["transform"] == "log1p"
    smearing = float(log_models["smearing"])
    assert math.isfinite(smearing) and smearing >= 1.0

    log_preds = model.predict_quantile_bands(log_models, X, X["analogue_blend"])
    assert np.isfinite(log_preds.to_numpy()).all()
    assert (log_preds["p10"] >= 0.0).all()
    assert (log_preds["p10"] <= log_preds["p50"]).all()
    assert (log_preds["p50"] <= log_preds["p90"]).all()


def test_volume_weights_positive_and_sum_to_row_count() -> None:
    sku_ids, feats, blends, sales = _sample_inputs(n_skus=10)
    X, y, keys = model.build_training_table(sku_ids, feats, blends, sales=sales, volume_weighted=True)
    assert "sample_weight" in keys.columns
    weights = keys["sample_weight"].to_numpy(dtype=float)
    assert len(weights) == len(X)
    assert np.isfinite(weights).all()
    assert (weights > 0.0).all()
    assert np.isclose(weights.mean(), 1.0, rtol=1e-12, atol=1e-12)
    assert np.isclose(weights.sum(), float(len(X)), rtol=1e-12, atol=1e-12)

    # All 8 weekly rows of each SKU carry identical weight proportional to 8-week total.
    per_sku = keys.groupby("sku_id", sort=False)["sample_weight"].nunique()
    assert (per_sku == 1).all()

    models_w_raw = model.fit_quantile_models(X, y, sample_weight=weights, target_transform="raw")
    models_w_log = model.fit_quantile_models(X, y, sample_weight=weights, target_transform="log1p")
    assert math.isfinite(float(models_w_log["smearing"])) and float(models_w_log["smearing"]) >= 1.0

    for fitted in (models_w_raw, models_w_log):
        preds = model.predict_quantile_bands(fitted, X, X["analogue_blend"])
        assert np.isfinite(preds.to_numpy()).all()
        assert (preds["p10"] >= 0.0).all()
        assert (preds["p10"] <= preds["p50"]).all()
        assert (preds["p50"] <= preds["p90"]).all()


def test_full_bundle_and_predict_core_under_both_switches() -> None:
    import calibrate
    import predict
    from tests.test_model import _make_synthetic_dataset

    attrs_df, curves_df = _make_synthetic_dataset(n_skus=12)
    encoder = model.fit_history_encoder(attrs_df)
    new_df = attrs_df.iloc[:4].copy()

    for transform, weighted in (("raw", True), ("log1p", False), ("log1p", True)):
        bundle = model.fit_full_model(
            attrs_df,
            curves_df,
            encoder=encoder,
            mode="final",
            target_transform=transform,
            volume_weighted=weighted,
        )
        predict.validate_model_bundle(bundle)
        oof = model.oof_predictions(
            attrs_df,
            curves_df,
            n_splits=3,
            mode="final",
            target_transform=transform,
            volume_weighted=weighted,
        )
        assert (oof["p10"] <= oof["p50"]).all()
        assert (oof["p50"] <= oof["p90"]).all()
        q = calibrate.fit_offset(oof)
        sub_df, _, _ = predict._predict_core(new_df, bundle, q, expected_skus=len(new_df))
        assert (sub_df["p10"] >= 0.0).all()
        assert (sub_df["p10"] <= sub_df["p50"]).all()
        assert (sub_df["p50"] <= sub_df["p90"]).all()
