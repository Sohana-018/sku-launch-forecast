"""Analogue similarity search, curve blending, and confidence scoring."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

PRICE_NUM = {"low": 0, "mid": 1, "high": 2}
BRAND_NUM = {"value": 0, "mid": 1, "premium": 2}
VALID_MODES = ("baseline", "final")


def _check_mode(mode: str) -> None:
    """Validate similarity mode and guard unimplemented final mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
    if mode == "final":
        raise NotImplementedError("final mode is not implemented yet")


def _get_field(sku, name: str):
    """Read an attribute from a Series, mapping, or namedtuple row."""
    if isinstance(sku, (Mapping, pd.Series)):
        return sku[name]
    return getattr(sku, name)


def season(month: int | float) -> float:
    """Return baseline cosine seasonality peaking in October and lowest in April."""
    return 1 + 0.25 * np.cos(2 * np.pi * (month - 10) / 12)


def features(sku, encoder=None, mode: str = "baseline") -> np.ndarray:
    """Encode a SKU row/dict into a 1D feature vector for neighbour search."""
    _check_mode(mode)
    del encoder  # unused in baseline mode
    category = _get_field(sku, "category")
    price_band = _get_field(sku, "price_band")
    brand_tier = _get_field(sku, "brand_tier")
    launch_month = _get_field(sku, "launch_month")
    marketing = _get_field(sku, "marketing")
    return np.array([
        2.0 * (category == "top"),
        2.0 * (category == "dress"),
        2.0 * (category == "jeans"),
        1.5 * PRICE_NUM[price_band],
        1.0 * BRAND_NUM[brand_tier],
        1.0 * season(launch_month),
        1.0 * marketing,
    ])


def find_neighbours(
    target_features: np.ndarray,
    pool_features: np.ndarray,
    k: int = 5,
    exclude_index: int | None = None,
    mode: str = "baseline",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, distances) of the k nearest neighbours in pool_features."""
    _check_mode(mode)
    pool = np.asarray(pool_features, dtype=float)
    target = np.asarray(target_features, dtype=float)
    if exclude_index is not None:
        rest_f = np.delete(pool, exclude_index, axis=0)
        rest_idx = np.delete(np.arange(len(pool)), exclude_index)
        d = np.linalg.norm(rest_f - target, axis=1)
        near = np.argsort(d)[:k]
        return rest_idx[near], d[near]
    distances = np.linalg.norm(pool - target, axis=1)
    idx = np.argsort(distances)[:k]
    return idx, distances[idx]


def neighbour_weights(
    distances: np.ndarray,
    eps: float = 1e-9,
    mode: str = "baseline",
) -> np.ndarray:
    """Compute normalised inverse-distance weights for neighbour curves."""
    _check_mode(mode)
    d = np.asarray(distances, dtype=float)
    w = 1.0 / (d + eps)
    return w / w.sum()


def blend(
    neighbour_sales: np.ndarray,
    distances: np.ndarray,
    eps: float = 1e-9,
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
        curve = 0.5 * curve + 0.5 * np.asarray(cat_avg, dtype=float)
    if return_weights:
        return curve, w
    return curve


def confidence_threshold(
    pool_features: np.ndarray,
    k: int = 5,
    percentile: float = 75,
    mode: str = "baseline",
) -> float:
    """Compute the LOO mean k-NN distance percentile threshold."""
    _check_mode(mode)
    pool = np.asarray(pool_features, dtype=float)
    loo_mean_dists = np.array([
        find_neighbours(pool[i], pool, k=k, exclude_index=i, mode=mode)[1].mean()
        for i in range(len(pool))
    ])
    return float(np.percentile(loo_mean_dists, percentile))


def confidence(
    distances: np.ndarray,
    threshold: float,
    mode: str = "baseline",
) -> tuple[bool, float, str, str]:
    """Evaluate confidence from neighbour distances against threshold."""
    _check_mode(mode)
    mean_dist = float(np.mean(distances))
    is_low_conf = mean_dist > threshold
    label = "low confidence" if is_low_conf else "high confidence"
    reason = "closest analogue is far" if is_low_conf else "close analogues found"
    return is_low_conf, mean_dist, label, reason


def analogue_blends(
    pool_features: np.ndarray,
    pool_sales: np.ndarray,
    target_features: np.ndarray | None = None,
    k: int = 5,
    eps: float = 0.25,
    mode: str = "baseline",
) -> np.ndarray:
    """Compute LOO blends when target_features is None, else target-vs-pool blends."""
    _check_mode(mode)
    pool_f = np.asarray(pool_features, dtype=float)
    pool_s = np.asarray(pool_sales, dtype=float)
    if target_features is None:
        blends = np.zeros_like(pool_s)
        for i in range(len(pool_f)):
            near, d = find_neighbours(pool_f[i], pool_f, k=k, exclude_index=i, mode=mode)
            blends[i] = blend(pool_s[near], d, eps=eps, mode=mode)
        return blends
    targets = np.asarray(target_features, dtype=float)
    blends = np.zeros((len(targets), pool_s.shape[1]))
    for i in range(len(targets)):
        near, d = find_neighbours(targets[i], pool_f, k=k, mode=mode)
        blends[i] = blend(pool_s[near], d, eps=eps, mode=mode)
    return blends
