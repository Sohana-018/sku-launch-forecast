"""Final-mode cold-start demand model: feature tables, GBDT quantiles, and OOF predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import config as config_mod
from config import (
    CONF_PERCENTILE,
    CV_FOLDS,
    GBDT_PARAMS,
    HORIZON,
    K_NEIGHBOURS,
    MODE,
    POOL_K,
    QUANTILES,
    USE_PARTIAL_POOLING,
)
import data as data_mod
import similarity

MODEL_EXTRA_COLS = ["week_number", "analogue_blend"]
OOF_COLUMNS = [
    "sku_id",
    "week_number",
    "actual_units",
    "p10",
    "p50",
    "p90",
    "fold",
    "analogue_blend",
    "is_low_conf",
    "has_unseen",
    "mean_dist",
    "conf_threshold",
    "raw_p10",
    "raw_p50",
    "raw_p90",
]


def _validate_final_mode(mode: str) -> None:
    """Ensure callers explicitly run model.py in the agreed final mode."""
    if mode != "final":
        raise ValueError(f"model.py requires mode='final', got {mode!r}")


def _clean_sku_ids(values: pd.Series | np.ndarray | list[str]) -> np.ndarray:
    """Return stripped non-empty string SKU IDs as a 1D numpy array."""
    cleaned = np.asarray([str(x).strip() for x in values], dtype=str)
    if cleaned.size == 0:
        raise ValueError("SKU ID collection must not be empty")
    if np.any((cleaned == "") | (cleaned == "nan") | (cleaned == "None")):
        raise ValueError("SKU ID collection contains empty or missing values")
    return cleaned


def feature_names(encoder: dict, mode: str = MODE) -> list[str]:
    """Return ordered similarity feature names matching similarity.features()."""
    _validate_final_mode(mode)
    names: list[str] = []
    for col in ("category", "sub_category", "price_band", "brand_tier", "colour", "material"):
        for item in encoder[col]:
            names.append(f"{col}_{item}")
    names.extend([
        "price_inr_scaled",
        "launch_month_sin",
        "launch_month_cos",
        "marketing_spend_flag",
    ])
    return names


def model_feature_columns(encoder: dict, mode: str = MODE) -> list[str]:
    """Return full ordered GBDT predictor column names."""
    return [*feature_names(encoder, mode=mode), *MODEL_EXTRA_COLS]


def split_long_training_frame(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a long SKU-week training DataFrame (e.g. train_clean.csv) into (attrs_df, curves_df)."""
    if long_df.empty:
        raise ValueError("long_df must not be empty")
    work = long_df.copy()
    work["sku_id"] = _clean_sku_ids(work["sku_id"])
    unit_col = "national_units" if "national_units" in work.columns else "units_sold"
    curves_df = work[["sku_id", "week_number", unit_col]].rename(
        columns={unit_col: "national_units"}
    )
    attr_cols = [
        col for col in (
            "sku_id",
            "category",
            "sub_category",
            "colour",
            "material",
            "price_inr",
            "price_band",
            "brand_tier",
            "launch_month",
            "marketing_spend_flag",
        )
        if col in work.columns
    ]
    attrs_df = work.drop_duplicates(subset=["sku_id"], keep="first")[attr_cols].reset_index(drop=True)
    return attrs_df, curves_df


def fit_history_encoder(history_attrs_df: pd.DataFrame) -> dict:
    """Fit final-mode similarity encoder on a validated SKU attribute history table."""
    if history_attrs_df.empty:
        raise ValueError("history_attrs_df must not be empty")
    attrs = history_attrs_df.copy()
    sku_ids = _clean_sku_ids(attrs["sku_id"])
    if len(set(sku_ids)) != len(sku_ids):
        raise ValueError("history_attrs_df must contain unique sku_id values")
    attrs["sku_id"] = sku_ids
    return similarity.fit_encoder(attrs)


def build_sku_features(
    attrs_df: pd.DataFrame,
    encoder: dict | None = None,
    mode: str = MODE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Encode SKU attribute rows into finite final-mode feature vectors preserving row order."""
    _validate_final_mode(mode)
    if attrs_df.empty:
        raise ValueError("attrs_df must not be empty")
    if encoder is None:
        raise ValueError(
            "encoder is required; fit an encoder on full historical attributes via "
            "fit_history_encoder() / similarity.fit_encoder() and pass it explicitly "
            "(never fit an encoder implicitly on new SKUs or a subset)"
        )

    attrs = attrs_df.copy()
    sku_ids = _clean_sku_ids(attrs["sku_id"])
    assert len(set(sku_ids)) == len(sku_ids), "attrs_df must contain unique sku_id values"
    attrs["sku_id"] = sku_ids

    rows = [
        similarity.features(row, encoder=encoder, mode=mode)
        for _, row in attrs.iterrows()
    ]
    matrix = np.asarray(rows, dtype=float)
    assert matrix.ndim == 2, f"Expected 2D feature matrix, got shape {matrix.shape}"
    assert len(matrix) == len(sku_ids), "Feature matrix row count must match sku_ids"
    assert np.isfinite(matrix).all(), "Feature matrix contains missing or infinite values"
    return matrix, sku_ids, encoder


def extract_eligible_curves(curves_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot weekly national sales for SKUs with complete weeks 1..HORIZON only."""
    if curves_df.empty:
        raise ValueError("curves_df must not be empty")

    work = curves_df.copy()
    work["sku_id"] = _clean_sku_ids(work["sku_id"])
    unit_col = "national_units" if "national_units" in work.columns else "units_sold"
    if unit_col not in work.columns:
        raise ValueError("curves_df must contain 'national_units' or 'units_sold'")

    wk = pd.to_numeric(work["week_number"], errors="raise")
    assert np.isfinite(wk).all(), "week_number contains non-finite values"
    assert (wk == np.round(wk)).all(), "week_number must contain whole numbers"
    work["week_number"] = wk.astype(int)
    work[unit_col] = pd.to_numeric(work[unit_col], errors="raise").astype(float)

    work = work[work["week_number"].between(1, HORIZON)].copy()
    if work.empty:
        raise ValueError(f"No rows with week_number in 1..{HORIZON}")

    assert not work.duplicated(["sku_id", "week_number"]).any(), (
        "curves_df contains duplicate (sku_id, week_number) pairs"
    )

    wk_counts = work.groupby("sku_id")["week_number"].nunique()
    eligible_ids = wk_counts[wk_counts == HORIZON].index
    if len(eligible_ids) == 0:
        raise ValueError(f"No eligible SKUs with all {HORIZON} launch weeks present")

    eligible_rows = work[work["sku_id"].isin(eligible_ids)]
    sales_pivot = eligible_rows.pivot(index="sku_id", columns="week_number", values=unit_col)
    expected_weeks = list(range(1, HORIZON + 1))
    assert set(sales_pivot.columns) == set(expected_weeks), (
        f"Eligible sales must cover weeks 1..{HORIZON}"
    )
    sales_pivot = sales_pivot[expected_weeks]
    assert not sales_pivot.isna().any().any(), "Eligible sales curves contain missing week values"
    assert np.isfinite(sales_pivot.to_numpy(dtype=float)).all(), (
        "Eligible sales curves contain non-finite values"
    )
    return sales_pivot


def _align_eligible_skus(
    attrs_df: pd.DataFrame,
    curves_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Validate attrs_df and align eligible 8-week SKUs in attrs_df row order."""
    if attrs_df.empty:
        raise ValueError("attrs_df must not be empty")

    attrs = attrs_df.copy().reset_index(drop=True)
    attr_sku_ids = _clean_sku_ids(attrs["sku_id"])
    assert len(set(attr_sku_ids)) == len(attr_sku_ids), "attrs_df must contain unique sku_id values"
    attrs["sku_id"] = attr_sku_ids

    sales_pivot = extract_eligible_curves(curves_df)
    keep_mask = attrs["sku_id"].isin(set(sales_pivot.index)).to_numpy()
    assert keep_mask.any(), "No eligible historical SKUs overlap between attrs_df and curves_df"

    eligible_attrs = attrs.loc[keep_mask].reset_index(drop=True)
    eligible_sku_ids = eligible_attrs["sku_id"].to_numpy(dtype=str)
    aligned_sales_df = sales_pivot.reindex(eligible_sku_ids)

    assert np.array_equal(eligible_sku_ids, aligned_sales_df.index.to_numpy(dtype=str)), (
        "Eligible SKU IDs must match sales matrix order"
    )
    return attrs, eligible_attrs, eligible_sku_ids, aligned_sales_df, keep_mask


def _resolve_pool_encoder(
    attrs: pd.DataFrame,
    eligible_sku_ids: np.ndarray,
    encoder: dict | None,
    full_history_attrs: pd.DataFrame | None,
) -> dict:
    """Resolve production encoder without silently fitting on an eligible-only subset."""
    if encoder is not None:
        return encoder

    attr_ids_set = set(attrs["sku_id"].tolist())
    eligible_set = set(eligible_sku_ids.tolist())

    if full_history_attrs is not None:
        full_ids = _clean_sku_ids(full_history_attrs["sku_id"])
        if not attr_ids_set.issubset(set(full_ids.tolist())):
            raise ValueError("full_history_attrs must contain all SKUs present in attrs_df")
        return fit_history_encoder(full_history_attrs)

    if attr_ids_set.issubset(eligible_set):
        raise ValueError(
            "Cannot fit production encoder from eligible-curve SKUs alone (e.g. 1,050 SKUs "
            "from data.build_training_table()). Provide an explicit `encoder` fitted on all "
            "historical SKUs, pass `full_history_attrs` (all 1,200 rows from "
            "sku_attributes_history.csv), or pass the full historical attributes table in "
            "`attrs_df` including historical SKUs without complete 8-week curves."
        )

    return fit_history_encoder(attrs)


def build_analogue_pool(
    attrs_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    encoder: dict | None = None,
    sku_features: np.ndarray | None = None,
    sku_ids: np.ndarray | None = None,
    full_history_attrs: pd.DataFrame | None = None,
    mode: str = MODE,
) -> dict:
    """Build the aligned historical analogue pool for eligible 8-week SKUs only."""
    _validate_final_mode(mode)
    attrs, pool_attrs, pool_sku_ids, aligned_sales_df, keep_mask = _align_eligible_skus(
        attrs_df, curves_df
    )
    attr_sku_ids = attrs["sku_id"].to_numpy(dtype=str)

    if sku_features is not None:
        all_features = np.asarray(sku_features, dtype=float)
        assert all_features.ndim == 2, "sku_features must be 2D"
        assert len(all_features) == len(attr_sku_ids), (
            "sku_features length must match attrs_df"
        )
        if sku_ids is not None:
            passed_ids = _clean_sku_ids(sku_ids)
            assert np.array_equal(passed_ids, attr_sku_ids), (
                "sku_ids order must match attrs_df order"
            )
        if encoder is None:
            raise ValueError("encoder is required when sku_features is precomputed")
        assert np.isfinite(all_features).all(), "sku_features contains missing or infinite values"
        fitted_encoder = encoder
    else:
        fitted_encoder = _resolve_pool_encoder(
            attrs, pool_sku_ids, encoder=encoder, full_history_attrs=full_history_attrs
        )
        all_features, _, _ = build_sku_features(attrs, encoder=fitted_encoder, mode=mode)

    pool_features = all_features[keep_mask]
    pool_sales = aligned_sales_df.to_numpy(dtype=float)

    # Explicit pool invariants
    assert len(set(pool_sku_ids)) == len(pool_sku_ids), "Pool SKU IDs must be unique"
    assert np.array_equal(pool_sku_ids, pool_attrs["sku_id"].to_numpy(dtype=str)), (
        "Pool SKU IDs must match pool attributes order"
    )
    assert np.array_equal(pool_sku_ids, aligned_sales_df.index.to_numpy(dtype=str)), (
        "Pool SKU IDs must match sales matrix order"
    )
    assert len(pool_features) == len(pool_sku_ids) == len(pool_sales), (
        "Pool features, SKU IDs, and sales lengths must match"
    )
    assert pool_sales.shape == (len(pool_sku_ids), HORIZON), (
        f"Expected ({len(pool_sku_ids)}, {HORIZON}) sales matrix, got {pool_sales.shape}"
    )
    assert np.isfinite(pool_features).all(), "Pool feature matrix contains non-finite values"
    assert np.isfinite(pool_sales).all(), "Pool sales matrix contains non-finite values"

    return {
        "sku_ids": pool_sku_ids,
        "features": pool_features,
        "sales": pool_sales,
        "attrs": pool_attrs,
        "encoder": fitted_encoder,
        "feature_names": feature_names(fitted_encoder, mode=mode),
    }


def compute_category_averages(attrs_df: pd.DataFrame, sales: np.ndarray) -> dict[str, np.ndarray]:
    """Compute mean HORIZON-week sales curve per category plus an overall fallback."""
    sales_arr = np.asarray(sales, dtype=float)
    assert len(attrs_df) == len(sales_arr), "attrs_df length must match sales length"
    assert sales_arr.shape[1] == HORIZON, f"sales must have {HORIZON} weekly columns"

    cats = attrs_df["category"].astype(str).str.strip().to_numpy()
    averages = {
        cat: sales_arr[cats == cat].mean(axis=0)
        for cat in np.unique(cats)
    }
    averages["__overall__"] = sales_arr.mean(axis=0)
    return averages


def group_mean_curves(
    attrs_df: pd.DataFrame,
    sales: np.ndarray,
    season_bucket_fn=similarity.season_bucket,
) -> dict[tuple[str, str] | str, tuple[np.ndarray, int]]:
    """Compute mean HORIZON-week sales curve and SKU count per (season, sub_category) plus '__overall__'."""
    sales_arr = np.asarray(sales, dtype=float)
    assert len(attrs_df) == len(sales_arr), "attrs_df length must match sales length"
    assert sales_arr.shape[1] == HORIZON, f"sales must have {HORIZON} weekly columns"
    assert len(sales_arr) >= 1, "Need at least one SKU to build group_mean_curves"

    keys = [
        (
            season_bucket_fn(float(month)),
            str(sub_cat).strip(),
        )
        for month, sub_cat in zip(attrs_df["launch_month"], attrs_df["sub_category"])
    ]
    groups: dict[tuple[str, str] | str, tuple[np.ndarray, int]] = {}
    for cell_key in sorted(set(keys)):
        mask = np.array([k == cell_key for k in keys], dtype=bool)
        groups[cell_key] = (sales_arr[mask].mean(axis=0), int(mask.sum()))
    groups["__overall__"] = (sales_arr.mean(axis=0), int(len(sales_arr)))
    return groups


def compute_query_blends(
    target_attrs: pd.DataFrame,
    target_features: np.ndarray,
    pool_features: np.ndarray,
    pool_sales: np.ndarray,
    pool_sku_ids: np.ndarray,
    encoder: dict,
    conf_threshold: float,
    cat_avg: dict[str, np.ndarray],
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute analogue blends and independent confidence diagnostics for query SKUs."""
    _validate_final_mode(mode)
    t_features = np.asarray(target_features, dtype=float)
    p_features = np.asarray(pool_features, dtype=float)
    p_sales = np.asarray(pool_sales, dtype=float)
    p_ids = _clean_sku_ids(pool_sku_ids)

    assert len(target_attrs) == len(t_features), "target_attrs and target_features length mismatch"
    assert len(p_features) == len(p_sales) == len(p_ids), "pool arrays length mismatch"
    assert len(p_features) >= 1, "pool must contain at least one SKU"

    k_eff = min(k, len(p_features))
    blends = np.zeros((len(t_features), p_sales.shape[1]), dtype=float)
    low_conf_flags = np.zeros(len(t_features), dtype=bool)
    mean_dists = np.zeros(len(t_features), dtype=float)
    unseen_flags = np.zeros(len(t_features), dtype=bool)

    for i, (_, row) in enumerate(target_attrs.iterrows()):
        near_idx, dists = similarity.find_neighbours(
            t_features[i],
            p_features,
            k=k_eff,
            mode=mode,
            pool_sku_ids=p_ids,
        )
        has_unseen = bool(similarity.has_unseen_attributes(row, encoder))
        is_low_conf, mean_dist, _, _ = similarity.confidence(
            dists,
            conf_threshold,
            mode=mode,
            has_unseen=has_unseen,
        )
        unseen_flags[i] = has_unseen
        low_conf_flags[i] = bool(is_low_conf)
        mean_dists[i] = float(mean_dist)

        if use_confidence_fallback and is_low_conf:
            cat = str(row["category"]).strip()
            fallback = cat_avg.get(cat, cat_avg["__overall__"])
            blends[i] = similarity.blend(
                p_sales[near_idx],
                dists,
                cat_avg=fallback,
                is_low_conf=True,
                mode=mode,
            )
        else:
            blends[i] = similarity.blend(
                p_sales[near_idx],
                dists,
                is_low_conf=False,
                mode=mode,
            )

    assert np.isfinite(blends).all(), "Query blends contain non-finite values"
    return blends, low_conf_flags, mean_dists, unseen_flags


def _validate_target_transform(transform: str | None) -> str:
    resolved = str(config_mod.TARGET_TRANSFORM if transform is None else transform).strip()
    if resolved not in ("raw", "log1p"):
        raise ValueError(f"target_transform must be 'raw' or 'log1p', got {transform!r}")
    return resolved


def holiday_feature_columns() -> list[str]:
    """Ordered names of the holiday flag and one-hot imd_season feature columns."""
    return [
        *config_mod.HOLIDAY_COLS,
        *[f"imd_season_{season_name}" for season_name in config_mod.IMD_SEASONS],
    ]


def _append_holiday_features(
    X: pd.DataFrame,
    keys: pd.DataFrame,
    calendar: pd.DataFrame | None,
) -> pd.DataFrame:
    """Left-join holiday flags + one-hot imd_season onto X using (sku_id, week_number)."""
    if calendar is None:
        raise ValueError("calendar DataFrame is required when use_holidays=True")

    req_cols = ["sku_id", "week_number", *config_mod.HOLIDAY_COLS, "imd_season"]
    missing_cols = [c for c in req_cols if c not in calendar.columns]
    if missing_cols:
        raise ValueError(f"calendar is missing required column(s): {missing_cols}")

    cal_work = calendar[req_cols].copy()
    cal_work["sku_id"] = cal_work["sku_id"].astype(str).str.strip()
    cal_work["week_number"] = pd.to_numeric(cal_work["week_number"], errors="raise").astype(int)

    key_work = keys[["sku_id", "week_number"]].copy()
    key_work["sku_id"] = key_work["sku_id"].astype(str).str.strip()
    key_work["week_number"] = key_work["week_number"].astype(int)

    merged = key_work.merge(
        cal_work,
        on=["sku_id", "week_number"],
        how="left",
        validate="one_to_one",
    )
    missing_mask = merged[[*config_mod.HOLIDAY_COLS, "imd_season"]].isna().any(axis=1)
    if missing_mask.any():
        bad = merged.loc[missing_mask, ["sku_id", "week_number"]].head(5).to_dict(orient="records")
        raise ValueError(
            f"calendar is missing {int(missing_mask.sum())} requested (sku_id, week_number) row(s); "
            f"first missing: {bad}"
        )

    extra = pd.DataFrame(index=X.index)
    for col in config_mod.HOLIDAY_COLS:
        vals = pd.to_numeric(merged[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"calendar column {col!r} contains non-finite values")
        extra[col] = vals
    seasons = merged["imd_season"].astype(str).str.strip().to_numpy()
    for season_name in config_mod.IMD_SEASONS:
        extra[f"imd_season_{season_name}"] = (seasons == season_name).astype(float)

    return pd.concat([X, extra], axis=1)


def build_training_table(
    sku_ids: np.ndarray,
    sku_features: np.ndarray,
    blends: np.ndarray,
    sales: np.ndarray | None = None,
    sim_feature_names: list[str] | None = None,
    volume_weighted: bool | None = None,
    calendar: pd.DataFrame | None = None,
    use_holidays: bool | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, pd.DataFrame]:
    """Expand per-SKU features and blends into one numeric row per (sku_id, week_number)."""
    ids = _clean_sku_ids(sku_ids)
    feats = np.asarray(sku_features, dtype=float)
    blend_arr = np.asarray(blends, dtype=float)

    assert len(set(ids)) == len(ids), "sku_ids must be unique"
    assert feats.ndim == 2 and len(feats) == len(ids), "sku_features shape mismatch"
    assert blend_arr.shape == (len(ids), HORIZON), (
        f"blends must have shape ({len(ids)}, {HORIZON}), got {blend_arr.shape}"
    )
    assert np.isfinite(feats).all(), "sku_features contains non-finite values"
    assert np.isfinite(blend_arr).all(), "blends contains non-finite values"

    if sim_feature_names is None:
        sim_cols = [f"f_{j}" for j in range(feats.shape[1])]
    else:
        assert len(sim_feature_names) == feats.shape[1], (
            f"sim_feature_names length ({len(sim_feature_names)}) must match features ({feats.shape[1]})"
        )
        sim_cols = list(sim_feature_names)

    n_skus = len(ids)
    repeated_feats = np.repeat(feats, HORIZON, axis=0)
    week_col = np.tile(np.arange(1, HORIZON + 1, dtype=float), n_skus)
    blend_col = blend_arr.reshape(-1)
    X_arr = np.column_stack([repeated_feats, week_col, blend_col])
    X = pd.DataFrame(X_arr, columns=[*sim_cols, *MODEL_EXTRA_COLS], dtype=float)

    keys = pd.DataFrame({
        "sku_id": np.repeat(ids, HORIZON),
        "week_number": np.tile(np.arange(1, HORIZON + 1, dtype=int), n_skus),
    })

    use_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    if use_hol:
        X = _append_holiday_features(X, keys, calendar)

    if sales is None:
        return X, None, keys

    sales_arr = np.asarray(sales, dtype=float)
    assert sales_arr.shape == (n_skus, HORIZON), (
        f"sales must have shape ({n_skus}, {HORIZON}), got {sales_arr.shape}"
    )
    assert np.isfinite(sales_arr).all(), "sales contains non-finite values"
    y = pd.Series(sales_arr.reshape(-1), name="national_units", dtype=float)
    vw = bool(config_mod.VOLUME_WEIGHTED) if volume_weighted is None else bool(volume_weighted)
    if vw:
        sku_totals = sales_arr.sum(axis=1)
        if np.any(sku_totals <= 0.0):
            sku_totals = np.maximum(sku_totals, 1e-6)
        raw_weights = np.repeat(sku_totals, HORIZON).astype(float)
        scaled_weights = raw_weights / float(raw_weights.mean())
        keys["sample_weight"] = scaled_weights
    return X, y, keys


def fit_quantile_models(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    sample_weight: pd.Series | np.ndarray | None = None,
    target_transform: str | None = None,
    max_depth: int | None = None,
    n_estimators: int | None = None,
) -> dict[float | str, object]:
    """Fit the three quantile GBDT regressors (P10, P50, P90) using config.GBDT_PARAMS."""
    y_arr = np.asarray(y, dtype=float)
    assert len(X) == len(y_arr), "X and y lengths must match"
    assert np.isfinite(X.to_numpy(dtype=float)).all(), "X contains non-finite values"
    assert np.isfinite(y_arr).all(), "y contains non-finite values"

    transform = _validate_target_transform(target_transform)
    weight_arr: np.ndarray | None = None
    if sample_weight is not None:
        weight_arr = np.asarray(sample_weight, dtype=float)
        assert weight_arr.shape == (len(X),), "sample_weight length must match X length"
        assert np.isfinite(weight_arr).all() and (weight_arr > 0.0).all(), (
            "sample_weight must be finite and strictly positive"
        )

    y_fit = np.log1p(np.clip(y_arr, 0.0, None)) if transform == "log1p" else y_arr
    params = dict(GBDT_PARAMS)
    if max_depth is not None:
        params["max_depth"] = int(max_depth)
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    models: dict[float | str, object] = {}
    for alpha in QUANTILES:
        reg = GradientBoostingRegressor(loss="quantile", alpha=alpha, **params)
        if weight_arr is None:
            reg.fit(X, y_fit)
        else:
            reg.fit(X, y_fit, sample_weight=weight_arr)
        models[alpha] = reg

    if transform == "log1p":
        pred_train = np.asarray(models[0.5].predict(X), dtype=float)
        resid = y_fit - pred_train
        raw_smearing = float(np.mean(np.exp(np.clip(resid, -20.0, 20.0))))
        smearing = max(1.0, raw_smearing)
        models["transform"] = "log1p"
        models["smearing"] = smearing
    return models


def _resolve_row_group_stats(
    X: pd.DataFrame,
    group_curves: dict,
    query_attrs: pd.DataFrame,
    row_sku_ids: pd.Series | np.ndarray | None = None,
    season_bucket_fn=similarity.season_bucket,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-row (group_mean_week, n_skus) aligned with X rows and week_number."""
    if "__overall__" not in group_curves:
        raise ValueError("group_curves must contain an '__overall__' entry")
    if "week_number" not in X.columns:
        raise ValueError("X must contain 'week_number' to align weekly group means")

    overall_curve, overall_n = group_curves["__overall__"]
    overall_curve = np.asarray(overall_curve, dtype=float)

    sku_meta: dict[str, tuple[str, str]] = {}
    for _, row in query_attrs.iterrows():
        sku_key = str(row["sku_id"]).strip()
        sku_meta[sku_key] = (
            season_bucket_fn(float(row["launch_month"])),
            str(row["sub_category"]).strip(),
        )

    if row_sku_ids is None:
        if len(X) != len(query_attrs) * HORIZON:
            raise ValueError(
                "row_sku_ids is required when len(X) != len(query_attrs) * HORIZON"
            )
        sku_seq = np.repeat(_clean_sku_ids(query_attrs["sku_id"]), HORIZON)
    else:
        sku_seq = _clean_sku_ids(row_sku_ids)
        if len(sku_seq) != len(X):
            raise ValueError("row_sku_ids length must match X length")

    weeks = X["week_number"].to_numpy(dtype=int)
    group_means = np.empty(len(X), dtype=float)
    cell_counts = np.empty(len(X), dtype=float)
    for i, (sku_id, week_num) in enumerate(zip(sku_seq, weeks)):
        if week_num < 1 or week_num > HORIZON:
            raise ValueError(f"week_number must be in 1..{HORIZON}, got {week_num}")
        cell_key = sku_meta.get(str(sku_id))
        if cell_key is not None and cell_key in group_curves:
            curve, n_cell = group_curves[cell_key]
        else:
            curve, n_cell = overall_curve, overall_n
        group_means[i] = float(np.asarray(curve, dtype=float)[week_num - 1])
        cell_counts[i] = float(n_cell)

    return group_means, cell_counts


def predict_quantile_bands(
    models: dict[float, GradientBoostingRegressor],
    X: pd.DataFrame,
    analogue_blend: np.ndarray | pd.Series,
    group_curves: dict | None = None,
    query_attrs: pd.DataFrame | None = None,
    row_sku_ids: pd.Series | np.ndarray | None = None,
    pool_k: float = POOL_K,
) -> pd.DataFrame:
    """Predict P10/P50/P90, preserving exact models[0.5] identity and non-negative ordered bands."""
    blend_arr = np.asarray(analogue_blend, dtype=float)
    assert len(X) == len(blend_arr), "X and analogue_blend lengths must match"
    assert np.isfinite(blend_arr).all(), "analogue_blend contains non-finite values"
    blend_arr = np.clip(blend_arr, 0.0, None)

    q_lo_alpha, q_mid_alpha, q_hi_alpha = QUANTILES
    raw_q10 = np.asarray(models[q_lo_alpha].predict(X), dtype=float)
    raw_q50 = np.asarray(models[q_mid_alpha].predict(X), dtype=float)
    raw_q90 = np.asarray(models[q_hi_alpha].predict(X), dtype=float)
    assert (
        np.isfinite(raw_q10).all()
        and np.isfinite(raw_q50).all()
        and np.isfinite(raw_q90).all()
    ), "Model produced non-finite predictions"

    transform = str(models.get("transform", "raw"))
    if transform == "log1p":
        smearing = float(models.get("smearing", 1.0))
        if not np.isfinite(smearing) or smearing < 1.0:
            raise ValueError(f"log1p smearing factor must be finite and >= 1.0, got {smearing!r}")
        raw_q10 = np.clip(np.expm1(np.clip(raw_q10, -20.0, 20.0)), 0.0, None) * smearing
        raw_q50 = np.clip(np.expm1(np.clip(raw_q50, -20.0, 20.0)), 0.0, None) * smearing
        raw_q90 = np.clip(np.expm1(np.clip(raw_q90, -20.0, 20.0)), 0.0, None) * smearing
    elif transform != "raw":
        raise ValueError(f"Unsupported model transform: {transform!r}")

    # Displayed P50 always uses the genuine median model output, never a sorted replacement.
    p50 = np.clip(0.5 * blend_arr + 0.5 * raw_q50, 0.0, None)

    # Derive non-negative interval spreads from the clipped envelope without moving P50.
    q10_clip = np.clip(raw_q10, 0.0, None)
    q50_clip = np.clip(raw_q50, 0.0, None)
    q90_clip = np.clip(raw_q90, 0.0, None)
    q_low = np.minimum(np.minimum(q10_clip, q50_clip), q90_clip)
    q_high = np.maximum(np.maximum(q10_clip, q50_clip), q90_clip)

    use_ratio = q50_clip >= 1.0
    safe_q50 = np.where(use_ratio, q50_clip, 1.0)

    low_ratio = p50 * (q_low / safe_q50)
    high_ratio = p50 * (q_high / safe_q50)
    low_diff = p50 - (q50_clip - q_low)
    high_diff = p50 + (q_high - q50_clip)

    p10 = np.where(use_ratio, low_ratio, low_diff)
    p90 = np.where(use_ratio, high_ratio, high_diff)

    p10 = np.clip(p10, 0.0, None)
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)

    if group_curves is not None:
        if query_attrs is None:
            raise ValueError("query_attrs is required when group_curves is provided")
        group_means, cell_counts = _resolve_row_group_stats(
            X,
            group_curves,
            query_attrs,
            row_sku_ids=row_sku_ids,
        )
        k_val = float(pool_k)
        if k_val < 0.0 or not np.isfinite(k_val):
            raise ValueError(f"pool_k must be finite and non-negative, got {pool_k!r}")
        denom = cell_counts + k_val
        w = np.where(denom > 0.0, cell_counts / denom, 1.0)
        p50 = np.clip(w * p50 + (1.0 - w) * group_means, 0.0, None)
        p10 = np.clip(w * p10 + (1.0 - w) * group_means, 0.0, None)
        p90 = np.clip(w * p90 + (1.0 - w) * group_means, 0.0, None)
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)

    assert np.isfinite(p10).all() and np.isfinite(p50).all() and np.isfinite(p90).all()
    assert (p10 >= 0.0).all() and (p10 <= p50).all() and (p50 <= p90).all()

    return pd.DataFrame(
        {
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "raw_p10": raw_q10,
            "raw_p50": raw_q50,
            "raw_p90": raw_q90,
        },
        index=X.index,
    )


def fit_full_model(
    attrs_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    encoder: dict | None = None,
    full_history_attrs: pd.DataFrame | None = None,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    mode: str = MODE,
    target_transform: str | None = None,
    volume_weighted: bool | None = None,
    use_holidays: bool | None = None,
    max_depth: int | None = None,
    n_estimators: int | None = None,
) -> dict:
    """Fit full-history analogue pool, confidence threshold, category averages, and GBDT quantiles."""
    _validate_final_mode(mode)
    pool = build_analogue_pool(
        attrs_df,
        curves_df,
        encoder=encoder,
        full_history_attrs=full_history_attrs,
        mode=mode,
    )
    n_pool = len(pool["sku_ids"])
    assert n_pool >= 2, "Need at least 2 eligible SKUs to fit LOO analogue blends"
    k_loo = min(k, n_pool - 1)

    loo_blends = similarity.analogue_blends(
        pool["features"],
        pool["sales"],
        k=k_loo,
        mode=mode,
        pool_sku_ids=pool["sku_ids"],
    )
    conf_thresh = similarity.confidence_threshold(
        pool["features"],
        k=k_loo,
        percentile=percentile,
        mode=mode,
        pool_sku_ids=pool["sku_ids"],
    )
    cat_avg = compute_category_averages(pool["attrs"], pool["sales"])
    grp_curves = group_mean_curves(pool["attrs"], pool["sales"])

    use_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    X_train, y_train, keys_train = build_training_table(
        pool["sku_ids"],
        pool["features"],
        loo_blends,
        sales=pool["sales"],
        sim_feature_names=pool["feature_names"],
        volume_weighted=volume_weighted,
        calendar=curves_df if use_hol else None,
        use_holidays=use_hol,
    )
    sample_weight = keys_train["sample_weight"] if "sample_weight" in keys_train.columns else None
    models = fit_quantile_models(
        X_train,
        y_train,
        sample_weight=sample_weight,
        target_transform=target_transform,
        max_depth=max_depth,
        n_estimators=n_estimators,
    )
    return {
        "models": models,
        "pool": pool,
        "encoder": pool["encoder"],
        "conf_threshold": conf_thresh,
        "cat_avg": cat_avg,
        "group_curves": grp_curves,
        "feature_columns": list(X_train.columns),
        "use_holidays": use_hol,
    }


def prepare_fold_datasets(
    tr_attrs: pd.DataFrame,
    tr_sales: np.ndarray,
    val_attrs: pd.DataFrame,
    val_sales: np.ndarray,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    volume_weighted: bool | None = None,
    calendar: pd.DataFrame | None = None,
    use_holidays: bool | None = None,
) -> dict:
    """Build leak-free training and validation fold tables using training-fold data only."""
    _validate_final_mode(mode)
    tr_sku_ids = _clean_sku_ids(tr_attrs["sku_id"])
    val_sku_ids = _clean_sku_ids(val_attrs["sku_id"])
    assert set(tr_sku_ids).isdisjoint(set(val_sku_ids)), (
        "Training and validation SKU IDs must be disjoint"
    )
    assert len(tr_sku_ids) >= 2, "Training fold needs at least 2 SKUs for LOO"

    # Fit encoder strictly on training-fold SKUs to avoid attribute/price-stat leakage.
    fold_encoder = fit_history_encoder(tr_attrs)
    tr_features, tr_ids_chk, _ = build_sku_features(tr_attrs, encoder=fold_encoder, mode=mode)
    assert np.array_equal(tr_ids_chk, tr_sku_ids)
    val_features, val_ids_chk, _ = build_sku_features(val_attrs, encoder=fold_encoder, mode=mode)
    assert np.array_equal(val_ids_chk, val_sku_ids)

    k_loo = min(k, len(tr_sku_ids) - 1)
    tr_blends = similarity.analogue_blends(
        tr_features,
        tr_sales,
        k=k_loo,
        mode=mode,
        pool_sku_ids=tr_sku_ids,
    )
    fold_thresh = similarity.confidence_threshold(
        tr_features,
        k=k_loo,
        percentile=percentile,
        mode=mode,
        pool_sku_ids=tr_sku_ids,
    )
    fold_cat_avg = compute_category_averages(tr_attrs, tr_sales)
    fold_group_curves = group_mean_curves(tr_attrs, tr_sales)

    val_blends, val_low_conf, val_mean_dist, val_has_unseen = compute_query_blends(
        val_attrs,
        val_features,
        tr_features,
        tr_sales,
        tr_sku_ids,
        fold_encoder,
        fold_thresh,
        fold_cat_avg,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
    )

    fold_sim_names = feature_names(fold_encoder, mode=mode)
    use_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    X_tr, y_tr, keys_tr = build_training_table(
        tr_sku_ids,
        tr_features,
        tr_blends,
        sales=tr_sales,
        sim_feature_names=fold_sim_names,
        volume_weighted=volume_weighted,
        calendar=calendar if use_hol else None,
        use_holidays=use_hol,
    )
    X_val, y_val, keys_val = build_training_table(
        val_sku_ids,
        val_features,
        val_blends,
        sales=val_sales,
        sim_feature_names=fold_sim_names,
        volume_weighted=False,
        calendar=calendar if use_hol else None,
        use_holidays=use_hol,
    )
    return {
        "encoder": fold_encoder,
        "conf_threshold": fold_thresh,
        "cat_avg": fold_cat_avg,
        "group_curves": fold_group_curves,
        "val_attrs": val_attrs,
        "tr_blends": tr_blends,
        "val_blends": val_blends,
        "val_low_conf": val_low_conf,
        "val_has_unseen": val_has_unseen,
        "val_mean_dist": val_mean_dist,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "keys_tr": keys_tr,
        "X_val": X_val,
        "y_val": y_val,
        "keys_val": keys_val,
    }


def oof_predictions(
    attrs_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    n_splits: int = CV_FOLDS,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    pool_k: float = POOL_K,
    use_pooling: bool = USE_PARTIAL_POOLING,
    target_transform: str | None = None,
    volume_weighted: bool | None = None,
    cv_strategy: str | None = None,
    n_clusters: int | None = None,
    use_holidays: bool | None = None,
    max_depth: int | None = None,
    n_estimators: int | None = None,
) -> pd.DataFrame:
    """Generate leak-free SKU-grouped or cluster-grouped OOF quantile predictions."""
    _validate_final_mode(mode)
    strategy = str(config_mod.CV_STRATEGY if cv_strategy is None else cv_strategy).strip()
    if strategy not in ("sku", "cluster"):
        raise ValueError(f"cv_strategy must be 'sku' or 'cluster', got {strategy!r}")

    _, eligible_attrs, eligible_sku_ids, aligned_sales_df, _ = _align_eligible_skus(
        attrs_df, curves_df
    )
    eligible_sales = aligned_sales_df.to_numpy(dtype=float)

    n_skus = len(eligible_sku_ids)
    sku_indices = np.arange(n_skus)

    if strategy == "cluster":
        clusters_k = int(n_splits if n_clusters is None else n_clusters)
        cluster_series = data_mod.cluster_assignments(eligible_attrs, n_clusters=clusters_k)
        cluster_groups = np.array(
            [int(cluster_series[str(sid).strip()]) for sid in eligible_sku_ids], dtype=int
        )
        unique_clusters = np.unique(cluster_groups)
        if len(unique_clusters) < 2:
            raise ValueError(
                "Cluster CV requires at least 2 clusters; single-cluster input cannot form folds."
            )
        effective_splits = min(int(n_splits), len(unique_clusters))
        gkf = GroupKFold(n_splits=effective_splits)
        split_groups = cluster_groups
    else:
        assert n_skus >= n_splits, (
            f"Need at least {n_splits} eligible SKUs for {n_splits}-fold GroupKFold, got {n_skus}"
        )
        gkf = GroupKFold(n_splits=n_splits)
        split_groups = eligible_sku_ids

    fold_frames: list[pd.DataFrame] = []

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(sku_indices, groups=split_groups)):
        if strategy == "cluster":
            assert set(split_groups[tr_idx]).isdisjoint(set(split_groups[val_idx])), (
                "Cluster straddles fold boundary"
            )
        tr_attrs = eligible_attrs.iloc[tr_idx].reset_index(drop=True)
        val_attrs = eligible_attrs.iloc[val_idx].reset_index(drop=True)
        tr_sales = eligible_sales[tr_idx]
        val_sales = eligible_sales[val_idx]

        use_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
        fold_data = prepare_fold_datasets(
            tr_attrs,
            tr_sales,
            val_attrs,
            val_sales,
            k=k,
            percentile=percentile,
            mode=mode,
            use_confidence_fallback=use_confidence_fallback,
            volume_weighted=volume_weighted,
            calendar=curves_df if use_hol else None,
            use_holidays=use_hol,
        )
        keys_tr = fold_data["keys_tr"]
        fold_weights = keys_tr["sample_weight"] if "sample_weight" in keys_tr.columns else None
        fold_models = fit_quantile_models(
            fold_data["X_tr"],
            fold_data["y_tr"],
            sample_weight=fold_weights,
            target_transform=target_transform,
            max_depth=max_depth,
            n_estimators=n_estimators,
        )
        keys_val = fold_data["keys_val"]
        preds_val = predict_quantile_bands(
            fold_models,
            fold_data["X_val"],
            fold_data["X_val"]["analogue_blend"],
            group_curves=fold_data["group_curves"] if use_pooling else None,
            query_attrs=fold_data["val_attrs"],
            row_sku_ids=keys_val["sku_id"],
            pool_k=pool_k,
        )

        fold_df = pd.DataFrame({
            "sku_id": keys_val["sku_id"].to_numpy(),
            "week_number": keys_val["week_number"].to_numpy(dtype=int),
            "actual_units": fold_data["y_val"].to_numpy(dtype=float),
            "p10": preds_val["p10"].to_numpy(dtype=float),
            "p50": preds_val["p50"].to_numpy(dtype=float),
            "p90": preds_val["p90"].to_numpy(dtype=float),
            "fold": np.full(len(keys_val), fold, dtype=int),
            "analogue_blend": fold_data["X_val"]["analogue_blend"].to_numpy(dtype=float),
            "is_low_conf": np.repeat(fold_data["val_low_conf"], HORIZON),
            "has_unseen": np.repeat(fold_data["val_has_unseen"], HORIZON),
            "mean_dist": np.repeat(fold_data["val_mean_dist"], HORIZON),
            "conf_threshold": np.full(len(keys_val), float(fold_data["conf_threshold"]), dtype=float),
            "raw_p10": preds_val["raw_p10"].to_numpy(dtype=float),
            "raw_p50": preds_val["raw_p50"].to_numpy(dtype=float),
            "raw_p90": preds_val["raw_p90"].to_numpy(dtype=float),
        })
        fold_frames.append(fold_df)

    oof_df = pd.concat(fold_frames, ignore_index=True)
    oof_df = oof_df.sort_values(["sku_id", "week_number"]).reset_index(drop=True)

    assert len(oof_df) == n_skus * HORIZON, "OOF row count must equal eligible_skus * HORIZON"
    assert not oof_df.duplicated(["sku_id", "week_number"]).any(), (
        "OOF predictions contain duplicate (sku_id, week_number) rows"
    )
    assert (oof_df["p10"] >= 0.0).all()
    assert (oof_df["p10"] <= oof_df["p50"]).all()
    assert (oof_df["p50"] <= oof_df["p90"]).all()
    return oof_df[OOF_COLUMNS]
