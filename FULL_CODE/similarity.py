"""Analogue similarity search, curve blending, and confidence scoring."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from config import (
    BASELINE_BRAND_WEIGHT,
    BASELINE_CATEGORY_WEIGHT,
    BASELINE_EPS,
    BASELINE_MARKETING_WEIGHT,
    BASELINE_PRICE_WEIGHT,
    BASELINE_SEASON_WEIGHT,
    BRAND_NUM,
    CONF_PERCENTILE,
    FINAL_EPS,
    FINAL_WEIGHTS,
    HORIZON,
    K_NEIGHBOURS,
    LOW_CONF_BLEND_WEIGHT,
    MONTHS_PER_YEAR,
    PRICE_NUM,
    SEASON_AMP,
    SEASON_PEAK_MONTH,
)

VALID_MODES = ("baseline", "final")

# Single colour canonicalisation map in the repo (CONTRACTS.md section 3)
COLOUR_MAP = {
    "black": "Black",
    "white": "White",
    "navy blue": "Navy Blue",
    "navy": "Navy Blue",
    "off white": "Off White",
    "off-white": "Off White",
    "multi-colour": "Multicolour",
    "multi": "Multicolour",
    "light blue wash": "Light Wash Blue",
    "baby pink": "Pastel Pink",
    "charcoal": "Charcoal Grey",
    "mustard": "Mustard Yellow",
    "gray": "Grey",
}


def _check_mode(mode: str) -> None:
    """Validate similarity mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")


def _get_field(sku, name: str):
    """Read an attribute from a Series, mapping, or namedtuple row."""
    if isinstance(sku, (Mapping, pd.Series)):
        return sku[name]
    return getattr(sku, name)


def normalise_colour(raw) -> str:
    """Trim and lower-case a raw colour, apply COLOUR_MAP, else title-case."""
    if raw is None or pd.isna(raw):
        return "Unknown"
    key = str(raw).strip().lower()
    if not key:
        return "Unknown"
    return COLOUR_MAP.get(key, key.title())


def _clean_material(raw) -> str:
    """Trim material string and map blanks/NaN to 'unknown'."""
    if raw is None or pd.isna(raw):
        return "unknown"
    cleaned = str(raw).strip()
    return cleaned if cleaned else "unknown"


def _one_hot(value: str, vocab: list[str], weight: float) -> list[float]:
    """Return weighted one-hot list; all zeros if value is unseen."""
    return [weight if item == value else 0.0 for item in vocab]


def fit_encoder(history_df: pd.DataFrame) -> dict:
    """Fit category vocabularies and per-sub_category price scaling from history only."""
    categories = sorted(history_df["category"].astype(str).str.strip().unique())
    sub_categories = sorted(history_df["sub_category"].astype(str).str.strip().unique())
    price_bands = sorted(history_df["price_band"].astype(str).str.strip().unique())
    brand_tiers = sorted(history_df["brand_tier"].astype(str).str.strip().unique())
    colours = sorted({normalise_colour(c) for c in history_df["colour"]})
    materials = sorted({_clean_material(m) for m in history_df["material"]} | {"unknown"})

    prices = pd.to_numeric(history_df["price_inr"]).astype(float)
    price_stats: dict[str, dict[str, float]] = {}
    sub_series = history_df["sub_category"].astype(str).str.strip()
    for sub_cat, grp in prices.groupby(sub_series):
        m = float(grp.mean())
        s = float(grp.std(ddof=0))
        use_std = 1.0 if (len(grp) < 2 or s == 0.0) else s
        price_stats[sub_cat] = {"mean": m, "std": use_std}

    return {
        "category": categories,
        "sub_category": sub_categories,
        "price_band": price_bands,
        "brand_tier": brand_tiers,
        "colour": colours,
        "material": materials,
        "price_stats": price_stats,
    }


def has_unseen_attributes(sku, encoder: dict) -> bool:
    """Return True if SKU colour or material is absent from fitted encoder lists."""
    colour = normalise_colour(_get_field(sku, "colour"))
    material = _clean_material(_get_field(sku, "material"))
    return (colour not in encoder["colour"]) or (material not in encoder["material"])


def season(month: int | float) -> float:
    """Return baseline cosine seasonality peaking in October and lowest in April."""
    return 1.0 + SEASON_AMP * np.cos(2.0 * np.pi * (month - SEASON_PEAK_MONTH) / MONTHS_PER_YEAR)


def season_bucket(month: int | float) -> str:
    """Return launch quarter 'Q1'..'Q4' from launch_month (1..12)."""
    try:
        m_val = float(month)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid launch_month: {month!r}") from exc
    if not np.isfinite(m_val):
        raise ValueError(f"Non-finite launch_month: {month!r}")
    m_int = int(m_val)
    if m_int < 1 or m_int > 12:
        raise ValueError(f"launch_month must be in 1..12, got {month!r}")
    return f"Q{(m_int - 1) // 3 + 1}"


def features(sku, encoder=None, mode: str = "baseline") -> np.ndarray:
    """Encode a SKU row/dict into a 1D feature vector for neighbour search."""
    _check_mode(mode)
    if mode == "baseline":
        del encoder  # unused in baseline mode
        category = _get_field(sku, "category")
        price_band = _get_field(sku, "price_band")
        brand_tier = _get_field(sku, "brand_tier")
        launch_month = _get_field(sku, "launch_month")
        marketing = _get_field(sku, "marketing")
        return np.array([
            BASELINE_CATEGORY_WEIGHT * (category == "top"),
            BASELINE_CATEGORY_WEIGHT * (category == "dress"),
            BASELINE_CATEGORY_WEIGHT * (category == "jeans"),
            BASELINE_PRICE_WEIGHT * PRICE_NUM[price_band],
            BASELINE_BRAND_WEIGHT * BRAND_NUM[brand_tier],
            BASELINE_SEASON_WEIGHT * season(launch_month),
            BASELINE_MARKETING_WEIGHT * marketing,
        ])

    if encoder is None:
        raise ValueError("encoder is required in final mode")

    category = str(_get_field(sku, "category")).strip()
    sub_category = str(_get_field(sku, "sub_category")).strip()
    price_band = str(_get_field(sku, "price_band")).strip()
    brand_tier = str(_get_field(sku, "brand_tier")).strip()
    colour = normalise_colour(_get_field(sku, "colour"))
    material = _clean_material(_get_field(sku, "material"))
    price_inr = float(_get_field(sku, "price_inr"))
    launch_month = float(_get_field(sku, "launch_month"))
    marketing = float(_get_field(sku, "marketing_spend_flag"))

    if sub_category in encoder["price_stats"]:
        stats = encoder["price_stats"][sub_category]
        scaled_price = (price_inr - stats["mean"]) / stats["std"]
    else:
        scaled_price = 0.0
    angle = 2.0 * np.pi * launch_month / MONTHS_PER_YEAR

    vec = [
        *_one_hot(category, encoder["category"], FINAL_WEIGHTS["category"]),
        *_one_hot(sub_category, encoder["sub_category"], FINAL_WEIGHTS["sub_category"]),
        *_one_hot(price_band, encoder["price_band"], FINAL_WEIGHTS["price_band"]),
        *_one_hot(brand_tier, encoder["brand_tier"], FINAL_WEIGHTS["brand_tier"]),
        *_one_hot(colour, encoder["colour"], FINAL_WEIGHTS["colour"]),
        *_one_hot(material, encoder["material"], FINAL_WEIGHTS["material"]),
        FINAL_WEIGHTS["price_inr"] * scaled_price,
        FINAL_WEIGHTS["launch_month"] * float(np.sin(angle)),
        FINAL_WEIGHTS["launch_month"] * float(np.cos(angle)),
        FINAL_WEIGHTS["marketing_spend_flag"] * marketing,
    ]
    return np.array(vec, dtype=float)


def find_neighbours(
    target_features: np.ndarray,
    pool_features: np.ndarray,
    k: int = K_NEIGHBOURS,
    exclude_index: int | None = None,
    mode: str = "baseline",
    pool_sku_ids=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, distances) of the k nearest neighbours in pool_features."""
    _check_mode(mode)
    pool = np.asarray(pool_features, dtype=float)
    target = np.asarray(target_features, dtype=float)

    if mode == "baseline":
        if exclude_index is not None:
            rest_f = np.delete(pool, exclude_index, axis=0)
            rest_idx = np.delete(np.arange(len(pool)), exclude_index)
            d = np.linalg.norm(rest_f - target, axis=1)
            near = np.argsort(d)[:k]
            return rest_idx[near], d[near]
        distances = np.linalg.norm(pool - target, axis=1)
        idx = np.argsort(distances)[:k]
        return idx, distances[idx]

    if pool_sku_ids is None:
        raise ValueError("pool_sku_ids is required in final mode")

    sku_ids = np.asarray([str(x).strip() for x in pool_sku_ids], dtype=str)
    if len(sku_ids) != len(pool):
        raise ValueError(
            f"pool_sku_ids length ({len(sku_ids)}) must match pool_features ({len(pool)})"
        )

    pool_idx = np.arange(len(pool))
    if exclude_index is not None:
        pool = np.delete(pool, exclude_index, axis=0)
        pool_idx = np.delete(pool_idx, exclude_index)
        sku_ids = np.delete(sku_ids, exclude_index)

    # Round before sorting so distances that differ only by floating-point noise tie exactly
    # and the sku_id tie-break decides, giving the same neighbours on every machine.
    distances = np.round(np.linalg.norm(pool - target, axis=1), 9)
    order = np.lexsort((sku_ids, distances))[:k]
    return pool_idx[order], distances[order]


def neighbour_weights(
    distances: np.ndarray,
    eps: float | None = None,
    mode: str = "baseline",
) -> np.ndarray:
    """Compute normalised inverse-distance weights for neighbour curves."""
    _check_mode(mode)
    if mode == "final":
        eff_eps = FINAL_EPS
    else:
        eff_eps = BASELINE_EPS if eps is None else eps
    d = np.asarray(distances, dtype=float)
    w = 1.0 / (d + eff_eps)
    return w / w.sum()


def blend(
    neighbour_sales: np.ndarray,
    distances: np.ndarray,
    eps: float | None = None,
    cat_avg: np.ndarray | None = None,
    is_low_conf: bool = False,
    mode: str = "baseline",
    return_weights: bool = False,
):
    """Weighted average of neighbour curves with optional low-confidence fallback."""
    _check_mode(mode)
    w = neighbour_weights(distances, eps=eps, mode=mode)
    sales = np.asarray(neighbour_sales, dtype=float)
    curve = (sales * w[:, None]).sum(axis=0)
    if is_low_conf:
        if cat_avg is None:
            raise ValueError("cat_avg is required when is_low_conf is True")
        curve = LOW_CONF_BLEND_WEIGHT * curve + (1.0 - LOW_CONF_BLEND_WEIGHT) * np.asarray(cat_avg, dtype=float)
    if return_weights:
        return curve, w
    return curve


def confidence_threshold(
    pool_features: np.ndarray,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    mode: str = "baseline",
    pool_sku_ids=None,
) -> float:
    """Compute the LOO mean k-NN distance percentile threshold."""
    _check_mode(mode)
    pool = np.asarray(pool_features, dtype=float)
    loo_mean_dists = np.array([
        find_neighbours(
            pool[i], pool, k=k, exclude_index=i, mode=mode, pool_sku_ids=pool_sku_ids
        )[1].mean()
        for i in range(len(pool))
    ])
    return float(np.percentile(loo_mean_dists, percentile))


def confidence(
    distances: np.ndarray,
    threshold: float,
    mode: str = "baseline",
    has_unseen: bool = False,
) -> tuple[bool, float, str, str]:
    """Evaluate confidence from neighbour distances against threshold."""
    _check_mode(mode)
    mean_dist = float(np.mean(distances))
    if mode == "final" and has_unseen:
        is_low_conf = True
        reason = "closest analogue is far" if mean_dist > threshold else "unseen colour or material"
        return is_low_conf, mean_dist, "low confidence", reason
    is_low_conf = mean_dist > threshold
    label = "low confidence" if is_low_conf else "high confidence"
    reason = "closest analogue is far" if is_low_conf else "close analogues found"
    return is_low_conf, mean_dist, label, reason


def analogue_blends(
    pool_features: np.ndarray,
    pool_sales: np.ndarray,
    target_features: np.ndarray | None = None,
    k: int = K_NEIGHBOURS,
    eps: float = FINAL_EPS,
    mode: str = "baseline",
    pool_sku_ids=None,
) -> np.ndarray:
    """Compute LOO blends when target_features is None, else target-vs-pool blends."""
    _check_mode(mode)
    pool_f = np.asarray(pool_features, dtype=float)
    pool_s = np.asarray(pool_sales, dtype=float)
    if target_features is None:
        blends = np.zeros_like(pool_s)
        for i in range(len(pool_f)):
            near, d = find_neighbours(
                pool_f[i],
                pool_f,
                k=k,
                exclude_index=i,
                mode=mode,
                pool_sku_ids=pool_sku_ids,
            )
            blends[i] = blend(pool_s[near], d, eps=eps, mode=mode)
        return blends
    targets = np.asarray(target_features, dtype=float)
    blends = np.zeros((len(targets), pool_s.shape[1]))
    for i in range(len(targets)):
        near, d = find_neighbours(
            targets[i], pool_f, k=k, mode=mode, pool_sku_ids=pool_sku_ids
        )
        blends[i] = blend(pool_s[near], d, eps=eps, mode=mode)
    return blends


def query_neighbours(
    product_row,
    encoder: dict,
    pool_features: np.ndarray,
    pool_sku_ids,
    k: int = K_NEIGHBOURS,
    mode: str = "final",
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one product row and return (pool_indices, distances) using find_neighbours."""
    _check_mode(mode)
    row = dict(product_row) if isinstance(product_row, Mapping) else product_row
    if isinstance(row, dict) and (row.get("launch_month") is None or pd.isna(row.get("launch_month"))):
        if row.get("launch_date"):
            row["launch_month"] = int(pd.Timestamp(row["launch_date"]).month)
    target = features(row, encoder=encoder, mode=mode)
    k_eff = min(int(k), len(pool_features))
    return find_neighbours(
        target,
        pool_features,
        k=k_eff,
        mode=mode,
        pool_sku_ids=pool_sku_ids,
    )


_SKU_NAMES_CACHE: dict[str, dict[str, str]] = {}
_HISTORY_POOL_CACHE: dict[str, tuple[dict, np.ndarray, np.ndarray, np.ndarray]] = {}


def _load_sku_names_map(attrs_df: pd.DataFrame | None = None) -> dict[str, str]:
    """Return {sku_id: sku_name} from sku_attributes_history.csv (or pool attrs fallback)."""
    names: dict[str, str] = {}
    if isinstance(attrs_df, pd.DataFrame) and {"sku_id", "sku_name"}.issubset(attrs_df.columns):
        for sid, sname in zip(attrs_df["sku_id"], attrs_df["sku_name"]):
            sid_s = str(sid).strip()
            sname_s = str(sname).strip() if pd.notna(sname) else sid_s
            names[sid_s] = sname_s or sid_s
        if names:
            return names

    try:
        import data as data_mod

        data_dir = data_mod.resolve_data_dir()
    except (FileNotFoundError, ImportError, OSError):
        return names

    cache_key = str(data_dir)
    if cache_key not in _SKU_NAMES_CACHE:
        hist_path = data_dir / "sku_attributes_history.csv"
        try:
            raw = pd.read_csv(hist_path, usecols=["sku_id", "sku_name"], dtype={"sku_id": str})
        except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError, OSError):
            # history missing, unreadable or without sku_id/sku_name: callers show SKU IDs as names
            return names
        _SKU_NAMES_CACHE[cache_key] = {
            str(sid).strip(): (str(sname).strip() if pd.notna(sname) and str(sname).strip() else str(sid).strip())
            for sid, sname in zip(raw["sku_id"], raw["sku_name"])
        }
    return _SKU_NAMES_CACHE[cache_key]


def _resolve_pool_from_bundle_or_data(bundle: dict | None) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Extract (encoder, pool_sku_ids, pool_features, pool_sales, sku_names) from bundle or disk."""
    if isinstance(bundle, Mapping) and "pool" in bundle and "encoder" in bundle:
        pool = bundle["pool"]
        encoder = bundle["encoder"]
        pool_sku_ids = np.asarray([str(x).strip() for x in pool["sku_ids"]], dtype=str)
        pool_features = np.asarray(pool["features"], dtype=float)
        pool_sales = np.asarray(pool["sales"], dtype=float)
        sku_names = _load_sku_names_map(pool.get("attrs"))
        return encoder, pool_sku_ids, pool_features, pool_sales, sku_names

    import data as data_mod

    data_dir = data_mod.resolve_data_dir()
    cache_key = str(data_dir)
    if cache_key not in _HISTORY_POOL_CACHE:
        raw_hist = pd.read_csv(data_dir / "sku_attributes_history.csv", dtype={"sku_id": str})
        raw_hist["sku_id"] = raw_hist["sku_id"].astype(str).str.strip()
        encoder = fit_encoder(raw_hist)
        curves_df, elig_attrs = data_mod.build_training_table(
            attrs_path=data_dir / "sku_attributes_history.csv",
            sales_path=data_dir / "weekly_sales_history.csv",
            calendar_path=data_dir / "holiday_calendar.csv",
            verbose=False,
        )
        elig_attrs = elig_attrs.copy()
        elig_attrs["sku_id"] = elig_attrs["sku_id"].astype(str).str.strip()
        sales_pivot = (
            curves_df[curves_df["week_number"].between(1, HORIZON)]
            .pivot(index="sku_id", columns="week_number", values="national_units")[list(range(1, HORIZON + 1))]
        )
        elig_attrs = elig_attrs[elig_attrs["sku_id"].isin(sales_pivot.index)].reset_index(drop=True)
        p_ids = elig_attrs["sku_id"].to_numpy(dtype=str)
        p_sales = sales_pivot.reindex(p_ids).to_numpy(dtype=float)
        p_feats = np.asarray([features(row, encoder=encoder, mode="final") for _, row in elig_attrs.iterrows()], dtype=float)
        _HISTORY_POOL_CACHE[cache_key] = (encoder, p_ids, p_feats, p_sales)

    encoder, p_ids, p_feats, p_sales = _HISTORY_POOL_CACHE[cache_key]
    sku_names = _load_sku_names_map()
    return encoder, p_ids, p_feats, p_sales, sku_names


def neighbours_for(product_row, bundle=None) -> list[dict]:
    """Return the K nearest historical analogues sorted by distance ascending for one product."""
    encoder, pool_sku_ids, pool_features, pool_sales, sku_names = _resolve_pool_from_bundle_or_data(bundle)
    k = int(bundle.get("settings", {}).get("k", K_NEIGHBOURS)) if isinstance(bundle, Mapping) else K_NEIGHBOURS
    near_idx, dists = query_neighbours(
        product_row,
        encoder=encoder,
        pool_features=pool_features,
        pool_sku_ids=pool_sku_ids,
        k=k,
        mode="final",
    )
    results: list[dict] = []
    for idx, dist in zip(near_idx, dists):
        sid = str(pool_sku_ids[int(idx)])
        results.append(
            {
                "sku_id": sid,
                "sku_name": str(sku_names.get(sid, sid)),
                "distance": float(dist),
                "units_8wk": float(np.sum(pool_sales[int(idx)])),
            }
        )
    return results
