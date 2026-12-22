"""Tests for deterministic cluster assignments, cluster-grouped CV folds, and settings gating."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
import data as data_mod
import model as model_mod
import predict as predict_mod


def _make_clustered_dataset(n_skus: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    categories = ["apparel", "footwear", "home", "beauty"]
    sub_cats = ["kurtas", "sneakers", "curtains", "serum"]
    price_bands = ["low", "mid", "high", "mid"]
    brand_tiers = ["value", "national", "premium", "national"]
    colours = ["Black", "White", "Blue", "Red"]
    materials = ["Cotton", "Mesh", "Linen", "Liquid"]

    attr_rows = []
    curve_rows = []
    for i in range(n_skus):
        g = i % 4
        sku_id = f"SKU_CL_{i:02d}"
        attr_rows.append(
            {
                "sku_id": sku_id,
                "category": categories[g],
                "sub_category": sub_cats[g],
                "colour": colours[g],
                "material": materials[g],
                "price_inr": float(400 + 300 * g + (i * 7)),
                "price_band": price_bands[g],
                "brand_tier": brand_tiers[g],
                "launch_month": float(1 + 3 * g),
                "marketing_spend_flag": int(g % 2),
            }
        )
        base = 50.0 + 30.0 * g
        for week in range(1, config.HORIZON + 1):
            curve_rows.append(
                {
                    "sku_id": sku_id,
                    "week_number": week,
                    "national_units": base + 5.0 * week,
                }
            )
    return pd.DataFrame(attr_rows), pd.DataFrame(curve_rows)


def test_cluster_assignments_deterministic_under_fixed_seed_and_row_shuffle() -> None:
    attrs, _ = _make_clustered_dataset(n_skus=20)
    first = data_mod.cluster_assignments(attrs, n_clusters=4, seed=config.SEED)
    second = data_mod.cluster_assignments(attrs, n_clusters=4, seed=config.SEED)
    pd.testing.assert_series_equal(first, second)
    assert first.nunique() == 4
    assert list(first.index) == list(attrs["sku_id"])

    # Shuffling input row order leaves each sku_id's cluster assignment invariant.
    shuffled = attrs.sample(frac=1.0, random_state=7).reset_index(drop=True)
    reordered = data_mod.cluster_assignments(shuffled, n_clusters=4, seed=config.SEED)
    pd.testing.assert_series_equal(reordered.loc[first.index], first)


def test_no_cluster_straddles_a_fold_in_cluster_oof() -> None:
    attrs, curves = _make_clustered_dataset(n_skus=16)
    clusters = data_mod.cluster_assignments(attrs, n_clusters=4, seed=config.SEED)

    oof = model_mod.oof_predictions(
        attrs,
        curves,
        n_splits=4,
        k=3,
        mode="final",
        cv_strategy="cluster",
        n_clusters=4,
    )
    sku_folds = oof.groupby("sku_id")["fold"].unique()
    assert (sku_folds.map(len) == 1).all()

    sku_fold_map = oof.drop_duplicates("sku_id").set_index("sku_id")["fold"]
    cluster_df = pd.DataFrame({"cluster": clusters, "fold": sku_fold_map})
    # Every cluster must belong to strictly one held-out fold (no cluster straddles folds).
    folds_per_cluster = cluster_df.groupby("cluster")["fold"].nunique()
    assert (folds_per_cluster == 1).all()


def test_single_cluster_input_raises_clear_error() -> None:
    attrs, curves = _make_clustered_dataset(n_skus=8)
    # Collapse all SKUs onto identical final-mode clustering attributes.
    identical = attrs.copy()
    identical["category"] = "apparel"
    identical["sub_category"] = "kurtas"
    identical["price_band"] = "mid"
    identical["brand_tier"] = "national"
    identical["launch_month"] = 7.0
    identical["marketing_spend_flag"] = 1

    with pytest.raises(ValueError, match="[Ss]ingle cluster"):
        data_mod.cluster_assignments(identical, n_clusters=4)

    with pytest.raises(ValueError, match="[Cc]luster"):
        data_mod.cluster_assignments(attrs, n_clusters=1)

    with pytest.raises(ValueError, match="[Ss]ingle cluster|[Cc]luster"):
        model_mod.oof_predictions(
            identical,
            curves,
            n_splits=4,
            k=3,
            mode="final",
            cv_strategy="cluster",
            n_clusters=4,
        )


def test_validate_artifact_settings_rejects_mismatched_cv_strategy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sku_settings = predict_mod.build_artifact_settings(cv_strategy="sku")
    cluster_settings = predict_mod.build_artifact_settings(cv_strategy="cluster")
    assert sku_settings["cv_strategy"] == "sku"
    assert cluster_settings["cv_strategy"] == "cluster"

    monkeypatch.setattr(predict_mod.config_mod, "CV_STRATEGY", "sku")
    predict_mod.validate_artifact_settings(sku_settings)
    with pytest.raises(ValueError, match="cv_strategy"):
        predict_mod.validate_artifact_settings(cluster_settings)

    monkeypatch.setattr(predict_mod.config_mod, "CV_STRATEGY", "cluster")
    predict_mod.validate_artifact_settings(cluster_settings)
    with pytest.raises(ValueError, match="cv_strategy"):
        predict_mod.validate_artifact_settings(sku_settings)
