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


def neighbours_for(product_row, bundle) -> list[dict]:
    """Return five fixture analogue rows (sku_id, sku_name, distance, eight_week_units) for one product."""
    _ = (product_row, bundle)
    return [
        {
            "sku_id": "HIST-0001",
            "sku_name": "Kavyora Cotton Kurta - Navy Blue",
            "distance": 0.42,
            "eight_week_units": 1480.0,
        },
        {
            "sku_id": "HIST-0002",
            "sku_name": "Maison Varenya Straight Kurta - Black",
            "distance": 0.68,
            "eight_week_units": 1320.0,
        },
        {
            "sku_id": "HIST-0003",
            "sku_name": "Saffron Essentials Cotton Blend Kurta - Wine",
            "distance": 0.85,
            "eight_week_units": 1610.0,
        },
        {
            "sku_id": "HIST-0004",
            "sku_name": "Rangvali Embroidered Kurta - Mustard Yellow",
            "distance": 1.04,
            "eight_week_units": 1190.0,
        },
        {
            "sku_id": "HIST-0005",
            "sku_name": "Trailvik Casual Kurta - Off White",
            "distance": 1.19,
            "eight_week_units": 1410.0,
        },
    ]
