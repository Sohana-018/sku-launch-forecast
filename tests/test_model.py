"""Unit tests for final-mode model.py feature tables, quantile bands, and OOF CV."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import model  # noqa: E402
import similarity  # noqa: E402


class _ConstModel:
    """Minimal regressor stub returning fixed predictions per row."""

    def __init__(self, values: list[float] | np.ndarray):
        self._values = np.asarray(values, dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert len(X) == len(self._values)
        return self._values.copy()


def _make_110_dim_history(n_skus: int = 50, start_idx: int = 0) -> pd.DataFrame:
    """Build synthetic history covering 4 cats, 12 subcats, 3 bands, 3 tiers, 34 colours, 50 materials."""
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
    ]  # 34 canonical colours
    materials = [""] + [f"Material_{i:02d}" for i in range(1, 50)]  # "" -> "unknown" + 49 = 50

    rows = []
    for offset in range(n_skus):
        i = start_idx + offset
        rows.append({
            "sku_id": f"HIST-{start_idx + n_skus - offset:04d}",  # descending order to verify no silent sort
            "category": categories[i % len(categories)],
            "sub_category": sub_categories[i % len(sub_categories)],
            "colour": colours[i % len(colours)],
            "material": materials[i % len(materials)],
            "price_inr": 500 + 25 * (i % 40),
            "price_band": price_bands[i % len(price_bands)],
            "brand_tier": brand_tiers[i % len(brand_tiers)],
            "launch_month": (i % 12) + 1,
            "marketing_spend_flag": i % 2,
        })
    return pd.DataFrame(rows)


def _make_curves_for_skus(sku_ids: list[str] | pd.Series, base_offset: float = 50.0) -> pd.DataFrame:
    """Generate complete 8-week curves for a list of SKU IDs."""
    rows = []
    for idx, sid in enumerate(sku_ids):
        base = base_offset + 10.0 * (idx % 6)
        for wk in range(1, config.HORIZON + 1):
            rows.append({
                "sku_id": sid,
                "week_number": wk,
                "national_units": base + 4.0 * wk,
            })
    return pd.DataFrame(rows)


def _make_synthetic_dataset(
    n_skus: int = 16,
    incomplete_skus: int = 0,
    include_unseen_last: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic attribute and 8-week national curve tables."""
    categories = ["apparel", "footwear", "home_textiles", "kitchenware"]
    subcats = ["kurtas", "sneakers", "bedsheets", "cookware"]
    bands = ["value", "mid", "premium"]
    tiers = ["private_label", "national_brand", "premium_brand"]
    colours = ["Black", "White", "Navy", "Gray"]
    materials = ["Cotton", "Polyester", "Mesh", ""]

    attr_rows = []
    curve_rows = []
    total_skus = n_skus + incomplete_skus

    for i in range(total_skus):
        # Mix unsorted SKU IDs to verify row order and tie-breaking are respected
        sku_id = f"SKU-{total_skus - i:03d}"
        cat_idx = i % len(categories)
        colour = "Lilac" if (include_unseen_last and i == n_skus - 1) else colours[i % len(colours)]
        material = "Velvet" if (include_unseen_last and i == n_skus - 1) else materials[i % len(materials)]

        attr_rows.append({
            "sku_id": sku_id,
            "category": categories[cat_idx],
            "sub_category": subcats[cat_idx],
            "colour": colour,
            "material": material,
            "price_inr": 800 + 100 * (i % 6),
            "price_band": bands[i % len(bands)],
            "brand_tier": tiers[i % len(tiers)],
            "launch_month": (i % 12) + 1,
            "marketing_spend_flag": i % 2,
        })

        n_weeks = config.HORIZON if i < n_skus else (config.HORIZON - 3)
        base_units = 40.0 + 15.0 * (i % 5)
        for wk in range(1, n_weeks + 1):
            curve_rows.append({
                "sku_id": sku_id,
                "week_number": wk,
                "national_units": base_units + 5.0 * wk,
            })

    return pd.DataFrame(attr_rows), pd.DataFrame(curve_rows)


def test_final_feature_vector_has_110_values():
    attrs_df = _make_110_dim_history(n_skus=50)
    encoder = model.fit_history_encoder(attrs_df)
    matrix, sku_ids, returned_enc = model.build_sku_features(attrs_df, encoder=encoder, mode="final")

    assert returned_enc is encoder
    assert matrix.shape == (50, 110)
    assert matrix.dtype == float
    assert np.isfinite(matrix).all()
    assert len(model.feature_names(encoder, mode="final")) == 110
    assert sku_ids.tolist() == attrs_df["sku_id"].tolist()


def test_historical_feature_rows_align_with_sku_ids_and_exclude_incomplete():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=10, incomplete_skus=3)
    full_encoder = similarity.fit_encoder(attrs_df)
    matrix, sku_ids, _ = model.build_sku_features(attrs_df, encoder=full_encoder, mode="final")

    # Verify exact row-by-row order preservation without silent sorting
    assert sku_ids.tolist() == attrs_df["sku_id"].tolist()
    for i, row in attrs_df.iterrows():
        expected = similarity.features(row, encoder=full_encoder, mode="final")
        np.testing.assert_allclose(matrix[i], expected, rtol=0.0, atol=1e-12)

    pool = model.build_analogue_pool(
        attrs_df,
        curves_df,
        encoder=full_encoder,
        sku_features=matrix,
        sku_ids=sku_ids,
        mode="final",
    )
    assert len(pool["sku_ids"]) == 10
    assert len(pool["features"]) == 10
    assert pool["sales"].shape == (10, config.HORIZON)

    expected_ids = attrs_df["sku_id"].iloc[:10].tolist()
    assert pool["sku_ids"].tolist() == expected_ids
    for i, sid in enumerate(pool["sku_ids"]):
        sku_curve = (
            curves_df[curves_df["sku_id"] == sid]
            .sort_values("week_number")["national_units"]
            .to_numpy(dtype=float)
        )
        np.testing.assert_allclose(pool["sales"][i], sku_curve, rtol=0.0, atol=1e-12)


def test_training_table_has_eight_rows_per_sku_and_separates_keys():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=12)
    encoder = model.fit_history_encoder(attrs_df)
    pool = model.build_analogue_pool(attrs_df, curves_df, encoder=encoder, mode="final")
    loo_blends = similarity.analogue_blends(
        pool["features"],
        pool["sales"],
        k=config.K_NEIGHBOURS,
        mode="final",
        pool_sku_ids=pool["sku_ids"],
    )

    X, y, keys = model.build_training_table(
        pool["sku_ids"],
        pool["features"],
        loo_blends,
        sales=pool["sales"],
        sim_feature_names=pool["feature_names"],
    )

    assert len(X) == len(y) == len(keys) == 12 * config.HORIZON
    assert "sku_id" not in X.columns
    assert "national_units" not in X.columns
    assert "week_number" in X.columns
    assert "analogue_blend" in X.columns
    assert all(dtype == float for dtype in X.dtypes)
    assert (keys.groupby("sku_id")["week_number"].count() == config.HORIZON).all()
    for sid in pool["sku_ids"]:
        assert keys.loc[keys["sku_id"] == sid, "week_number"].tolist() == list(range(1, config.HORIZON + 1))


def test_models_fit_and_predict_quantiles_with_ordering():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=12)
    encoder = model.fit_history_encoder(attrs_df)
    bundle = model.fit_full_model(attrs_df, curves_df, encoder=encoder, mode="final")

    models = bundle["models"]
    assert set(models.keys()) == set(config.QUANTILES)

    pool = bundle["pool"]
    blends = similarity.analogue_blends(
        pool["features"],
        pool["sales"],
        k=config.K_NEIGHBOURS,
        mode="final",
        pool_sku_ids=pool["sku_ids"],
    )
    X, _, _ = model.build_training_table(
        pool["sku_ids"],
        pool["features"],
        blends,
        sim_feature_names=pool["feature_names"],
    )

    for alpha in config.QUANTILES:
        raw = models[alpha].predict(X)
        assert raw.shape == (len(X),)
        assert np.isfinite(raw).all()

    preds = model.predict_quantile_bands(models, X, X["analogue_blend"])
    assert list(preds.columns[:3]) == ["p10", "p50", "p90"]
    assert np.isfinite(preds.to_numpy()).all()
    assert (preds["p10"] >= 0.0).all()
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()


def test_predict_quantile_bands_preserves_exact_p50_and_raw_outputs_across_edge_cases():
    # Cases:
    # 0: Crossing quantiles: P10=250, P50=400, P90=200, blend=300 -> p50=350 (NOT sorted 250!)
    # 1: Negative P10: P10=-20, P50=100, P90=140, blend=80 -> p50=90
    # 2: Negative P10 & P50 with non-negative centered mid: P10=-30, P50=-10, P90=20, blend=40 -> p50=15
    # 3: All negative raw quantiles: P10=-12, P50=-3, P90=-1, blend=10 -> p50=3.5
    # 4: Identical predictions: P10=120, P50=120, P90=120, blend=80 -> p50=100
    # 5: Zero P50: P10=0, P50=0, P90=4, blend=10 -> p50=5
    # 6: Sub-unit P50 (< 1): P10=0.2, P50=0.5, P90=3.5, blend=8 -> p50=4.25 (differences, no 1/0.5 ratio)
    # 7: Near-zero P50: P10=0, P50=1e-9, P90=2.0, blend=10 -> finite, no division explosion
    blends = np.array([300.0, 80.0, 40.0, 10.0, 80.0, 10.0, 8.0, 10.0])
    raw_q10 = np.array([250.0, -20.0, -30.0, -12.0, 120.0, 0.0, 0.2, 0.0])
    raw_q50 = np.array([400.0, 100.0, -10.0, -3.0, 120.0, 0.0, 0.5, 1e-9])
    raw_q90 = np.array([200.0, 140.0, 20.0, -1.0, 120.0, 4.0, 3.5, 2.0])

    X = pd.DataFrame({
        "f_0": np.zeros(len(blends)),
        "week_number": np.arange(1, len(blends) + 1, dtype=float),
        "analogue_blend": blends,
    })
    dummy_models = {
        0.1: _ConstModel(raw_q10),
        0.5: _ConstModel(raw_q50),
        0.9: _ConstModel(raw_q90),
    }

    preds = model.predict_quantile_bands(dummy_models, X, X["analogue_blend"])
    assert np.isfinite(preds.to_numpy()).all()
    assert (preds["p10"] >= 0.0).all()
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()

    # Genuine raw model predictions must be preserved unmodified
    np.testing.assert_allclose(preds["raw_p10"], raw_q10, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(preds["raw_p50"], raw_q50, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(preds["raw_p90"], raw_q90, rtol=0.0, atol=1e-12)

    # Person D contract: p50 == 0.5 * analogue_blend + 0.5 * raw_p50 across all cases
    expected_p50 = 0.5 * blends + 0.5 * preds["raw_p50"].to_numpy()
    np.testing.assert_allclose(preds["p50"], expected_p50, rtol=0.0, atol=1e-12)

    # Spot-check exact interval values on key edge cases
    np.testing.assert_allclose(preds.loc[0, ["p10", "p50", "p90"]], [175.0, 350.0, 350.0])
    np.testing.assert_allclose(preds.loc[1, ["p10", "p50", "p90"]], [0.0, 90.0, 126.0])
    np.testing.assert_allclose(preds.loc[4, ["p10", "p50", "p90"]], [100.0, 100.0, 100.0])
    np.testing.assert_allclose(preds.loc[5, ["p10", "p50", "p90"]], [5.0, 5.0, 9.0])
    np.testing.assert_allclose(preds.loc[6, ["p10", "p50", "p90"]], [3.95, 4.25, 7.25])
    assert preds.loc[7, "p90"] < 20.0


def test_predict_quantile_bands_clips_negative_centered_demand_to_zero():
    X = pd.DataFrame({
        "f_0": [0.0],
        "week_number": [1.0],
        "analogue_blend": [0.0],
    })
    dummy_models = {
        0.1: _ConstModel([-10.0]),
        0.5: _ConstModel([-4.0]),
        0.9: _ConstModel([-1.0]),
    }
    preds = model.predict_quantile_bands(dummy_models, X, X["analogue_blend"])
    np.testing.assert_allclose(preds.loc[0, ["p10", "p50", "p90"]], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(preds.loc[0, ["raw_p10", "raw_p50", "raw_p90"]], [-10.0, -4.0, -1.0])


def test_default_disables_confidence_fallback_and_explicit_enables_it():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=10, include_unseen_last=True)
    encoder = model.fit_history_encoder(attrs_df.iloc[:9])
    pool = model.build_analogue_pool(attrs_df.iloc[:9], curves_df, encoder=encoder, mode="final")
    cat_avg = model.compute_category_averages(pool["attrs"], pool["sales"])
    thresh = similarity.confidence_threshold(
        pool["features"], k=config.K_NEIGHBOURS, mode="final", pool_sku_ids=pool["sku_ids"]
    )

    # Target SKU-001 (index 9) has unseen colour/material so is_low_conf=True
    target_attrs = attrs_df.iloc[[9]].reset_index(drop=True)
    target_feats, _, _ = model.build_sku_features(target_attrs, encoder=encoder, mode="final")

    near_idx, dists = similarity.find_neighbours(
        target_feats[0], pool["features"], k=config.K_NEIGHBOURS, mode="final", pool_sku_ids=pool["sku_ids"]
    )
    pure_blend = similarity.blend(pool["sales"][near_idx], dists, is_low_conf=False, mode="final")
    fallback_blend = similarity.blend(
        pool["sales"][near_idx],
        dists,
        cat_avg=cat_avg[str(target_attrs.loc[0, "category"]).strip()],
        is_low_conf=True,
        mode="final",
    )
    assert not np.allclose(pure_blend, fallback_blend)

    # Default compute_query_blends must NOT apply fallback
    blends_default, low_conf_default, _, unseen_default = model.compute_query_blends(
        target_attrs, target_feats, pool["features"], pool["sales"], pool["sku_ids"],
        encoder, thresh, cat_avg, mode="final",
    )
    np.testing.assert_allclose(blends_default[0], pure_blend, rtol=0.0, atol=1e-12)
    assert bool(low_conf_default[0]) is True
    assert bool(unseen_default[0]) is True

    # Explicitly enabling fallback must apply the 50/50 category blend
    blends_fb, low_conf_fb, _, unseen_fb = model.compute_query_blends(
        target_attrs, target_feats, pool["features"], pool["sales"], pool["sku_ids"],
        encoder, thresh, cat_avg, mode="final", use_confidence_fallback=True,
    )
    np.testing.assert_allclose(blends_fb[0], fallback_blend, rtol=0.0, atol=1e-12)
    assert bool(low_conf_fb[0]) is True
    assert bool(unseen_fb[0]) is True

    # Default oof_predictions must match explicit use_confidence_fallback=False
    oof_default = model.oof_predictions(attrs_df, curves_df, n_splits=5, mode="final")
    oof_off = model.oof_predictions(
        attrs_df, curves_df, n_splits=5, mode="final", use_confidence_fallback=False
    )
    oof_on = model.oof_predictions(
        attrs_df, curves_df, n_splits=5, mode="final", use_confidence_fallback=True
    )
    np.testing.assert_allclose(oof_default["analogue_blend"], oof_off["analogue_blend"], rtol=0.0, atol=1e-12)
    unseen_default = oof_default[oof_default["sku_id"] == "SKU-001"]
    unseen_on = oof_on[oof_on["sku_id"] == "SKU-001"]
    assert bool(unseen_default["is_low_conf"].all()) is True
    assert bool(unseen_default["has_unseen"].all()) is True
    assert not np.allclose(unseen_default["analogue_blend"], unseen_on["analogue_blend"])


def test_confidence_detection_independent_of_fallback_and_preserves_unseen_flag():
    # Construct training pool with identical tight attributes so thresh ~ 0,
    # plus 3 query SKUs:
    # 1. Q-HIGH: exact match to pool (seen attrs, mean_dist <= thresh -> is_low_conf=False, has_unseen=False)
    # 2. Q-DIST: seen attrs, far distance (mean_dist > thresh -> is_low_conf=True, has_unseen=False)
    # 3. Q-UNSEEN: unseen colour & material, close distance -> is_low_conf=True, has_unseen=True
    base_row = {
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Black",
        "material": "Cotton",
        "price_inr": 1000,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_month": 1,
        "marketing_spend_flag": 1,
    }
    # 7 identical apparel SKUs (7/9 > 75th percentile -> conf_threshold == 0.0),
    # 1 distinct apparel SKU with high sales (shifts apparel category avg to 200.0),
    # and 1 distinct footwear SKU.
    tr_rows = [{**base_row, "sku_id": f"TR-{i:02d}"} for i in range(7)]
    tr_rows.append({
        **base_row,
        "sku_id": "TR-07",
        "colour": "White",
        "material": "Mesh",
        "price_inr": 3000,
        "price_band": "premium",
        "brand_tier": "premium_brand",
        "launch_month": 7,
        "marketing_spend_flag": 0,
    })
    tr_rows.append({
        **base_row,
        "sku_id": "TR-08",
        "category": "footwear",
        "sub_category": "sneakers",
        "colour": "White",
        "material": "Mesh",
        "price_inr": 3000,
        "price_band": "premium",
        "brand_tier": "premium_brand",
        "launch_month": 7,
        "marketing_spend_flag": 0,
    })
    tr_attrs = pd.DataFrame(tr_rows)
    tr_sales = np.vstack([
        np.full((7, config.HORIZON), 100.0),
        np.full((1, config.HORIZON), 900.0),
        np.full((1, config.HORIZON), 500.0),
    ])

    val_attrs = pd.DataFrame([
        {**base_row, "sku_id": "Q-HIGH"},
        {
            **base_row,
            "sku_id": "Q-DIST",
            "category": "footwear",
            "sub_category": "sneakers",
            "colour": "White",
            "material": "Mesh",
            "price_inr": 3000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_month": 7,
            "marketing_spend_flag": 0,
        },
        {**base_row, "sku_id": "Q-UNSEEN", "colour": "Lilac", "material": "Velvet"},
    ])
    val_sales = np.full((3, config.HORIZON), 150.0)

    fold_off = model.prepare_fold_datasets(
        tr_attrs, tr_sales, val_attrs, val_sales, mode="final", use_confidence_fallback=False
    )
    fold_on = model.prepare_fold_datasets(
        tr_attrs, tr_sales, val_attrs, val_sales, mode="final", use_confidence_fallback=True
    )

    # Confidence flags, unseen flags, mean_dist, and threshold must be identical regardless of fallback
    assert fold_off["val_low_conf"].tolist() == [False, True, True]
    assert fold_on["val_low_conf"].tolist() == [False, True, True]
    assert fold_off["val_has_unseen"].tolist() == [False, False, True]
    assert fold_on["val_has_unseen"].tolist() == [False, False, True]
    np.testing.assert_allclose(fold_off["val_mean_dist"], fold_on["val_mean_dist"], rtol=0.0, atol=1e-12)
    assert fold_off["conf_threshold"] == pytest.approx(fold_on["conf_threshold"])

    # High-confidence SKU blend must not change when fallback is enabled
    np.testing.assert_allclose(fold_off["val_blends"][0], fold_on["val_blends"][0], rtol=0.0, atol=1e-12)
    # Low-confidence SKUs must keep pure analogue blend when fallback is OFF, and change only when ON
    assert not np.allclose(fold_off["val_blends"][1], fold_on["val_blends"][1])
    assert not np.allclose(fold_off["val_blends"][2], fold_on["val_blends"][2])
    # Verify exact 50/50 category average formula on Q-DIST and Q-UNSEEN when fallback is ON
    expected_apparel_avg = fold_on["cat_avg"]["apparel"]
    expected_footwear_avg = fold_on["cat_avg"]["footwear"]
    np.testing.assert_allclose(
        fold_on["val_blends"][1], 0.5 * fold_off["val_blends"][1] + 0.5 * expected_footwear_avg
    )
    np.testing.assert_allclose(
        fold_on["val_blends"][2], 0.5 * fold_off["val_blends"][2] + 0.5 * expected_apparel_avg
    )


def test_1200_row_history_with_1050_eligible_curves_encoder_and_pool():
    attrs_1200 = _make_110_dim_history(n_skus=1200)
    eligible_attrs_1050 = attrs_1200.iloc[:1050].reset_index(drop=True)
    curves_1050 = _make_curves_for_skus(eligible_attrs_1050["sku_id"])

    # Passing all 1,200 historical attributes + 1,050 eligible curves fits 110-D encoder on 1,200 rows
    # and restricts the analogue pool strictly to the 1,050 eligible SKUs.
    pool = model.build_analogue_pool(attrs_1200, curves_1050, mode="final")
    assert len(pool["sku_ids"]) == 1050
    assert pool["features"].shape == (1050, 110)
    assert pool["sales"].shape == (1050, config.HORIZON)

    bundle = model.fit_full_model(attrs_1200, curves_1050, mode="final")
    assert len(bundle["pool"]["sku_ids"]) == 1050
    assert len(bundle["feature_columns"]) == 112  # 110 similarity + week_number + analogue_blend

    # Also works when passing 1,050 eligible rows + explicit full_history_attrs=1,200 rows
    bundle_explicit = model.fit_full_model(
        eligible_attrs_1050,
        curves_1050,
        full_history_attrs=attrs_1200,
        mode="final",
    )
    assert len(bundle_explicit["pool"]["sku_ids"]) == 1050
    assert bundle_explicit["encoder"] == bundle["encoder"]


def test_curveless_historical_sku_unique_colour_remains_in_encoder():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=10)
    curveless_sku = pd.DataFrame([{
        "sku_id": "HIST-NOCURVE-1",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Cerulean",
        "material": "Cotton",
        "price_inr": 1200,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_month": 5,
        "marketing_spend_flag": 1,
    }])
    full_attrs = pd.concat([attrs_df, curveless_sku], ignore_index=True)

    bundle = model.fit_full_model(full_attrs, curves_df, mode="final")
    assert "Cerulean" in bundle["encoder"]["colour"]
    assert "HIST-NOCURVE-1" not in set(bundle["pool"]["sku_ids"])
    assert len(bundle["pool"]["sku_ids"]) == 10


def test_1050_eligible_only_without_encoder_raises_value_error():
    attrs_1200 = _make_110_dim_history(n_skus=1200)
    attrs_1050 = attrs_1200.iloc[:1050].reset_index(drop=True)
    curves_1050 = _make_curves_for_skus(attrs_1050["sku_id"])

    with pytest.raises(ValueError, match="Cannot fit production encoder"):
        model.build_analogue_pool(attrs_1050, curves_1050, mode="final")

    with pytest.raises(ValueError, match="Cannot fit production encoder"):
        model.fit_full_model(attrs_1050, curves_1050, mode="final")


def test_new_sku_features_cannot_fit_encoder_implicitly():
    attrs_1200 = _make_110_dim_history(n_skus=1200)
    new_skus_150 = _make_110_dim_history(n_skus=150, start_idx=2000)

    with pytest.raises(ValueError, match="encoder is required"):
        model.build_sku_features(new_skus_150, mode="final")

    prod_encoder = model.fit_history_encoder(attrs_1200)
    new_feats, new_ids, used_enc = model.build_sku_features(
        new_skus_150, encoder=prod_encoder, mode="final"
    )
    assert used_enc is prod_encoder
    assert new_feats.shape == (150, 110)
    assert new_ids.tolist() == new_skus_150["sku_id"].tolist()


def test_oof_predictions_keeps_skus_grouped_and_retains_actuals():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=16, incomplete_skus=2, include_unseen_last=True)
    oof = model.oof_predictions(attrs_df, curves_df, n_splits=config.CV_FOLDS, mode="final")

    assert list(oof.columns) == model.OOF_COLUMNS
    assert len(oof) == 16 * config.HORIZON
    assert oof["fold"].nunique() == config.CV_FOLDS
    assert (oof.groupby("sku_id")["fold"].nunique() == 1).all()
    assert (oof["p10"] >= 0.0).all()
    assert (oof["p10"] <= oof["p50"]).all()
    assert (oof["p50"] <= oof["p90"]).all()
    assert np.isfinite(oof[["actual_units", "p10", "p50", "p90", "analogue_blend"]].to_numpy()).all()

    eligible_curves = curves_df[curves_df["sku_id"].isin(oof["sku_id"].unique())]
    merged = oof.merge(eligible_curves, on=["sku_id", "week_number"], how="inner")
    assert len(merged) == 16 * config.HORIZON
    np.testing.assert_allclose(merged["actual_units"], merged["national_units"], rtol=0.0, atol=1e-12)


def test_training_blends_exclude_own_sales_and_val_blends_use_train_only():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=10)
    encoder = model.fit_history_encoder(attrs_df)
    pool = model.build_analogue_pool(attrs_df, curves_df, encoder=encoder, mode="final")

    tr_attrs = pool["attrs"].iloc[:8].reset_index(drop=True)
    tr_sales = pool["sales"][:8].copy()
    val_attrs = pool["attrs"].iloc[8:].reset_index(drop=True)
    val_sales = pool["sales"][8:].copy()

    val_attrs.loc[1, val_attrs.columns.drop("sku_id")] = val_attrs.loc[0, val_attrs.columns.drop("sku_id")]

    base_fold = model.prepare_fold_datasets(
        tr_attrs, tr_sales, val_attrs, val_sales, mode="final", use_confidence_fallback=False
    )

    tr_sales_perturbed = tr_sales.copy()
    tr_sales_perturbed[0] = tr_sales_perturbed[0] + 1_000_000.0
    perturbed_tr_fold = model.prepare_fold_datasets(
        tr_attrs, tr_sales_perturbed, val_attrs, val_sales, mode="final", use_confidence_fallback=False
    )
    np.testing.assert_allclose(
        base_fold["tr_blends"][0], perturbed_tr_fold["tr_blends"][0], rtol=0.0, atol=1e-12
    )

    val_sales_perturbed = val_sales.copy()
    val_sales_perturbed[0] = 500_000.0
    val_sales_perturbed[1] = 900_000.0
    perturbed_val_fold = model.prepare_fold_datasets(
        tr_attrs, tr_sales, val_attrs, val_sales_perturbed, mode="final", use_confidence_fallback=False
    )
    np.testing.assert_allclose(
        base_fold["val_blends"], perturbed_val_fold["val_blends"], rtol=0.0, atol=1e-12
    )

    oof_base = model.oof_predictions(attrs_df, curves_df, n_splits=5, mode="final")
    target_fold = int(oof_base["fold"].iloc[0])
    fold_val_sids = set(oof_base.loc[oof_base["fold"] == target_fold, "sku_id"])

    curves_fold_perturbed = curves_df.copy()
    curves_fold_perturbed.loc[
        curves_fold_perturbed["sku_id"].isin(fold_val_sids), "national_units"
    ] = 999_999.0

    oof_pert = model.oof_predictions(attrs_df, curves_fold_perturbed, n_splits=5, mode="final")
    base_fold_rows = oof_base[oof_base["fold"] == target_fold].reset_index(drop=True)
    pert_fold_rows = oof_pert[oof_pert["fold"] == target_fold].reset_index(drop=True)

    for col in ("analogue_blend", "p10", "p50", "p90", "mean_dist", "conf_threshold"):
        np.testing.assert_allclose(base_fold_rows[col], pert_fold_rows[col], rtol=0.0, atol=1e-12)
    assert (base_fold_rows["is_low_conf"] == pert_fold_rows["is_low_conf"]).all()
    assert (base_fold_rows["has_unseen"] == pert_fold_rows["has_unseen"]).all()


def test_rejects_non_final_mode_and_supports_long_frame_split():
    attrs_df, curves_df = _make_synthetic_dataset(n_skus=8)
    encoder = model.fit_history_encoder(attrs_df)
    with pytest.raises(ValueError, match="final"):
        model.build_sku_features(attrs_df, encoder=encoder, mode="baseline")
    with pytest.raises(ValueError, match="final"):
        model.oof_predictions(attrs_df, curves_df, mode="baseline")

    long_df = curves_df.merge(attrs_df, on="sku_id", how="inner")
    split_attrs, split_curves = model.split_long_training_frame(long_df)
    assert len(split_attrs) == 8
    assert len(split_curves) == 8 * config.HORIZON
