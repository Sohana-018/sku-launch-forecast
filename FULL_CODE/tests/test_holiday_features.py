"""Tests for optional holiday calendar model features and bundle flag checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import calibrate
import config
import model
import predict


def _make_synthetic_with_calendar(n_skus: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.SEED)
    categories = ["apparel", "footwear", "home"]
    sub_cats = ["kurtas", "sneakers", "curtains"]
    seasons = list(config.IMD_SEASONS)

    attr_rows = []
    curve_rows = []
    for i in range(n_skus):
        sku_id = f"SKU_HOL_{i:02d}"
        g = i % 3
        attr_rows.append(
            {
                "sku_id": sku_id,
                "category": categories[g],
                "sub_category": sub_cats[g],
                "colour": "Blue" if i % 2 == 0 else "Black",
                "material": "Cotton",
                "price_inr": float(500 + 250 * g + 15 * i),
                "price_band": "mid",
                "brand_tier": "national",
                "launch_month": float(1 + (i % 12)),
                "marketing_spend_flag": int(i % 2),
            }
        )
        base = 60.0 + 20.0 * g
        for week in range(1, config.HORIZON + 1):
            row = {
                "sku_id": sku_id,
                "week_number": week,
                "national_units": float(base + rng.uniform(0.0, 20.0)),
                "imd_season": seasons[(i + week) % len(seasons)],
            }
            for col in config.HOLIDAY_COLS:
                row[col] = int((i + week) % 4 == 0)
            curve_rows.append(row)
    return pd.DataFrame(attr_rows), pd.DataFrame(curve_rows)


def test_off_arm_is_identical_and_on_arm_adds_exact_expected_columns() -> None:
    attrs_df, curves_df = _make_synthetic_with_calendar(n_skus=6)
    sku_ids = attrs_df["sku_id"].to_numpy()
    feats = np.arange(6 * 4, dtype=float).reshape(6, 4)
    blends = np.full((6, config.HORIZON), 50.0, dtype=float)
    sales = curves_df.sort_values(["sku_id", "week_number"])["national_units"].to_numpy().reshape(6, config.HORIZON)

    X_default, _, keys_default = model.build_training_table(sku_ids, feats, blends, sales=sales)
    X_off, _, keys_off = model.build_training_table(
        sku_ids, feats, blends, sales=sales, calendar=curves_df, use_holidays=False
    )
    pd.testing.assert_frame_equal(X_default, X_off)
    pd.testing.assert_frame_equal(keys_default, keys_off)

    X_on, _, _ = model.build_training_table(
        sku_ids, feats, blends, sales=sales, calendar=curves_df, use_holidays=True
    )
    expected_extra = model.holiday_feature_columns()
    assert list(X_on.columns) == [*list(X_off.columns), *expected_extra]
    assert len(expected_extra) == len(config.HOLIDAY_COLS) + len(config.IMD_SEASONS)
    for col in expected_extra:
        vals = X_on[col].to_numpy(dtype=float)
        assert X_on[col].dtype == float
        assert set(np.unique(vals)).issubset({0.0, 1.0})

    # Missing calendar row raises clearly
    incomplete_cal = curves_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="missing"):
        model.build_training_table(
            sku_ids, feats, blends, sales=sales, calendar=incomplete_cal, use_holidays=True
        )


def test_bundle_with_holiday_flags_refuses_to_predict_without_them() -> None:
    attrs_df, curves_df = _make_synthetic_with_calendar(n_skus=12)
    encoder = model.fit_history_encoder(attrs_df)
    new_df = attrs_df.iloc[:3].copy()
    new_cal = curves_df[curves_df["sku_id"].isin(set(new_df["sku_id"]))].copy()

    bundle_on = model.fit_full_model(
        attrs_df, curves_df, encoder=encoder, mode="final", use_holidays=True
    )
    assert bundle_on["use_holidays"] is True
    predict.validate_model_bundle(bundle_on)

    oof_on = model.oof_predictions(attrs_df, curves_df, n_splits=3, mode="final", use_holidays=True)
    q_on = calibrate.fit_offset(oof_on)

    # Predicting without holiday flags must fail loudly.
    with pytest.raises(ValueError, match="use_holidays"):
        predict._predict_core(
            new_df, bundle_on, q_on, expected_skus=len(new_df), use_holidays=False
        )

    # Predicting with holiday flags and matching calendar succeeds cleanly.
    sub_df, _, X_new = predict._predict_core(
        new_df, bundle_on, q_on, expected_skus=len(new_df), calendar=new_cal, use_holidays=True
    )
    assert list(X_new.columns) == bundle_on["feature_columns"]
    assert (sub_df["p10"] <= sub_df["p50"]).all()
    assert (sub_df["p50"] <= sub_df["p90"]).all()

    # Converse: bundle without holiday flags refuses use_holidays=True.
    bundle_off = model.fit_full_model(
        attrs_df, curves_df, encoder=encoder, mode="final", use_holidays=False
    )
    assert bundle_off["use_holidays"] is False
    with pytest.raises(ValueError, match="use_holidays"):
        predict._predict_core(
            new_df, bundle_off, q_on, expected_skus=len(new_df), calendar=new_cal, use_holidays=True
        )
