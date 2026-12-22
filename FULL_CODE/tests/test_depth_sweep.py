"""Tests for per-fit max_depth and n_estimators overrides in model.fit_quantile_models()."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
import model


def _sample_xy(n_skus: int = 8) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(config.SEED)
    sku_ids = np.array([f"SKU_D_{i}" for i in range(n_skus)])
    feats = rng.normal(size=(n_skus, 4))
    scales = np.linspace(20.0, 150.0, n_skus)
    sales = np.vstack([s * np.linspace(0.8, 1.2, config.HORIZON) for s in scales])
    blends = sales * 0.9
    X, y, _ = model.build_training_table(sku_ids, feats, blends, sales=sales)
    return X, y


def test_override_leaves_config_unchanged_and_depth2_matches_default() -> None:
    X, y = _sample_xy()
    orig_params = dict(config.GBDT_PARAMS)
    assert config.DEPTH_SWEEP == (2, 3, 4, 6)
    assert config.TREE_COUNT_BY_DEPTH == {2: 120, 3: 200, 4: 300, 6: 300}

    deep_models = model.fit_quantile_models(X, y, max_depth=4, n_estimators=25)
    assert config.GBDT_PARAMS == orig_params
    for alpha in config.QUANTILES:
        assert deep_models[alpha].max_depth == 4
        assert deep_models[alpha].n_estimators == 25

    default_models = model.fit_quantile_models(X, y)
    depth2_models = model.fit_quantile_models(X, y, max_depth=2, n_estimators=120)
    assert config.GBDT_PARAMS == orig_params

    preds_default = model.predict_quantile_bands(default_models, X, X["analogue_blend"])
    preds_depth2 = model.predict_quantile_bands(depth2_models, X, X["analogue_blend"])
    pd.testing.assert_frame_equal(preds_default, preds_depth2)
