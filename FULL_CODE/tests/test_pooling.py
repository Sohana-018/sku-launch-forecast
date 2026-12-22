"""Tests for season bucketing, group mean curves, partial pooling, and bundle validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
import model
import predict
import similarity


class _ConstModel:
    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


def _make_query_frame(sku_ids: list[str], sub_cats: list[str], months: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    attrs = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "sub_category": sub_cats,
            "launch_month": months,
        }
    )
    rows = []
    for sku_id in sku_ids:
        for week in range(1, config.HORIZON + 1):
            rows.append({"sku_id": sku_id, "week_number": week})
    X = pd.DataFrame(rows)
    return attrs, X


def test_season_bucket_quarters() -> None:
    expected = {
        1: "Q1",
        2: "Q1",
        3: "Q1",
        4: "Q2",
        5: "Q2",
        6: "Q2",
        7: "Q3",
        8: "Q3",
        9: "Q3",
        10: "Q4",
        11: "Q4",
        12: "Q4",
    }
    for month, quarter in expected.items():
        assert similarity.season_bucket(float(month)) == quarter
        assert similarity.season_bucket(month) == quarter

    with pytest.raises(ValueError):
        similarity.season_bucket(0)
    with pytest.raises(ValueError):
        similarity.season_bucket(13)


def test_thin_cell_pulled_further_than_fat_cell_and_ordering_preserved() -> None:
    models = {
        0.1: _ConstModel(40.0),
        0.5: _ConstModel(100.0),
        0.9: _ConstModel(180.0),
    }
    group_mean = np.full(config.HORIZON, 200.0, dtype=float)
    group_curves = {
        ("Q1", "thin_sub"): (group_mean, 2),
        ("Q1", "fat_sub"): (group_mean, 50),
        "__overall__": (np.full(config.HORIZON, 120.0, dtype=float), 52),
    }
    query_attrs, X = _make_query_frame(
        sku_ids=["SKU_THIN", "SKU_FAT"],
        sub_cats=["thin_sub", "fat_sub"],
        months=[2.0, 2.0],
    )
    blends = np.full(len(X), 100.0, dtype=float)

    unpooled = model.predict_quantile_bands(models, X, blends)
    pooled = model.predict_quantile_bands(
        models,
        X,
        blends,
        group_curves=group_curves,
        query_attrs=query_attrs,
        row_sku_ids=X["sku_id"],
        pool_k=10,
    )

    assert (pooled["p10"] >= 0.0).all()
    assert (pooled["p10"] <= pooled["p50"]).all()
    assert (pooled["p50"] <= pooled["p90"]).all()

    thin_shift = abs(float(pooled.loc[0, "p50"]) - float(unpooled.loc[0, "p50"]))
    fat_shift = abs(float(pooled.loc[config.HORIZON, "p50"]) - float(unpooled.loc[config.HORIZON, "p50"]))
    assert thin_shift > fat_shift

    # Thin cell (n=2, K=10): w=2/12 -> 1-w = 10/12 shift from 100 toward 200.
    assert np.isclose(float(pooled.loc[0, "p50"]), 100.0 * (2.0 / 12.0) + 200.0 * (10.0 / 12.0))
    # Band width ratio around p50 is preserved when clipping does not bind.
    old_width = float(unpooled.loc[0, "p90"] - unpooled.loc[0, "p10"])
    old_lower = float(unpooled.loc[0, "p50"] - unpooled.loc[0, "p10"])
    new_width = float(pooled.loc[0, "p90"] - pooled.loc[0, "p10"])
    new_lower = float(pooled.loc[0, "p50"] - pooled.loc[0, "p10"])
    assert np.isclose(new_lower / new_width, old_lower / old_width)


def test_missing_cell_falls_back_to_overall_without_raising() -> None:
    models = {
        0.1: _ConstModel(20.0),
        0.5: _ConstModel(50.0),
        0.9: _ConstModel(90.0),
    }
    overall_curve = np.full(config.HORIZON, 150.0, dtype=float)
    group_curves = {
        ("Q1", "seen_sub"): (np.full(config.HORIZON, 80.0, dtype=float), 5),
        "__overall__": (overall_curve, 5),
    }
    query_attrs, X = _make_query_frame(
        sku_ids=["SKU_UNSEEN_CELL"],
        sub_cats=["never_seen_sub"],
        months=[11.0],  # Q4
    )
    blends = np.full(len(X), 50.0, dtype=float)

    pooled = model.predict_quantile_bands(
        models,
        X,
        blends,
        group_curves=group_curves,
        query_attrs=query_attrs,
        row_sku_ids=X["sku_id"],
        pool_k=10,
    )
    w = 5.0 / (5.0 + 10.0)
    expected_p50 = w * 50.0 + (1.0 - w) * 150.0
    assert np.allclose(pooled["p50"].to_numpy(), expected_p50)
    assert (pooled["p10"] <= pooled["p50"]).all()
    assert (pooled["p50"] <= pooled["p90"]).all()


def test_group_mean_curves_and_bundle_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    attrs = pd.DataFrame(
        {
            "sku_id": ["S1", "S2", "S3"],
            "sub_category": ["tees", "tees", "jeans"],
            "launch_month": [1.0, 2.0, 7.0],
        }
    )
    sales = np.array(
        [
            np.full(config.HORIZON, 10.0),
            np.full(config.HORIZON, 20.0),
            np.full(config.HORIZON, 30.0),
        ]
    )
    groups = model.group_mean_curves(attrs, sales)
    assert "__overall__" in groups
    assert groups[("Q1", "tees")][1] == 2
    assert np.allclose(groups[("Q1", "tees")][0], 15.0)
    assert groups[("Q3", "jeans")][1] == 1
    assert np.allclose(groups[("__overall__")][0], 20.0)

    predict._validate_group_curves(groups)
    with pytest.raises(ValueError, match="__overall__"):
        predict._validate_group_curves({("Q1", "tees"): (np.ones(config.HORIZON), 1)})
    with pytest.raises(ValueError, match="tuple"):
        predict._validate_group_curves(
            {"__overall__": (np.ones(config.HORIZON), 1), "bad_key": (np.ones(config.HORIZON), 1)}
        )
    with pytest.raises(ValueError, match="length 8"):
        predict._validate_group_curves({"__overall__": (np.ones(config.HORIZON - 1), 1)})
    with pytest.raises(ValueError, match="numeric|finite|positive"):
        predict._validate_group_curves({"__overall__": (np.full(config.HORIZON, np.nan), 1)})
    with pytest.raises(ValueError, match="positive integer"):
        predict._validate_group_curves({"__overall__": (np.ones(config.HORIZON), 0)})

    from tests.test_predict import _fit_synthetic_bundle_and_q

    bundle, q, new_df = _fit_synthetic_bundle_and_q()
    predict.validate_model_bundle(bundle)
    old_bundle = {k: v for k, v in bundle.items() if k != "group_curves"}

    # Pre-pooling bundles stay valid when USE_PARTIAL_POOLING is False.
    monkeypatch.setattr(predict, "USE_PARTIAL_POOLING", False)
    predict.validate_model_bundle(old_bundle)

    # Missing group_curves fails loudly when USE_PARTIAL_POOLING is True.
    monkeypatch.setattr(predict, "USE_PARTIAL_POOLING", True)
    with pytest.raises(ValueError, match="group_curves"):
        predict.validate_model_bundle(old_bundle)

    # Serving path works end-to-end with pooling toggled on
    sub_df, _, _ = predict._predict_core(new_df, bundle, q, use_pooling=True)
    assert (sub_df["p10"] <= sub_df["p50"]).all()
    assert (sub_df["p50"] <= sub_df["p90"]).all()
