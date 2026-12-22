"""Newsvendor buy-quantity decision rule built on P10-P90 demand bands."""

from __future__ import annotations

import numpy as np

from config import CO, CU

CRITICAL_RATIO = CU / (CU + CO)


def buy_from_band(low, high, ratio: float = CRITICAL_RATIO) -> np.ndarray:
    """Convert low and high demand arrays into rounded integer weekly buy quantities."""
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    return np.round(lo + ratio * (hi - lo)).astype(int)


def total_buy(low, high, ratio: float = CRITICAL_RATIO) -> int:
    """Sum weekly buy_from_band quantities for one SKU into a scalar integer total."""
    return int(np.sum(buy_from_band(low, high, ratio=ratio)))


def _sanitized_band(p10_total: float, p50_total: float, p90_total: float) -> tuple[float, float, float]:
    """Clamp quantile totals to >= 0 and enforce non-decreasing order."""
    p10 = max(0.0, float(p10_total))
    p50 = max(p10, float(p50_total))
    p90 = max(p50, float(p90_total))
    return p10, p50, p90


def demand_cdf(x: float, p10_total: float, p50_total: float, p90_total: float) -> float:
    """Evaluate the piecewise-linear CDF through (p10, 0.1), (p50, 0.5), (p90, 0.9), flat outside [p10, p90]."""
    p10, p50, p90 = _sanitized_band(p10_total, p50_total, p90_total)
    val = float(x)
    if val < p10:
        return 0.0
    if val >= p90:
        return 1.0
    if val < p50:
        # p50 > p10 is guaranteed because p10 <= val < p50
        return float(min(1.0, max(0.0, 0.1 + 0.4 * (val - p10) / (p50 - p10))))
    # p90 > p50 is guaranteed because p50 <= val < p90
    return float(min(1.0, max(0.0, 0.5 + 0.4 * (val - p50) / (p90 - p50))))


def cost_at_quantity(
    qty: float,
    p10_total: float,
    p50_total: float,
    p90_total: float,
    cu: float = CU,
    co: float = CO,
) -> dict[str, float]:
    """Integrate expected stockout and leftover cost exactly on the piecewise-linear demand CDF."""
    q = max(0.0, float(qty))
    cu_f = max(0.0, float(cu))
    co_f = max(0.0, float(co))
    p10, p50, p90 = _sanitized_band(p10_total, p50_total, p90_total)

    expected_leftover = 0.0
    if p50 > p10 and q > p10:
        b1 = min(q, p50)
        fb1 = 0.1 + 0.4 * (b1 - p10) / (p50 - p10)
        expected_leftover += 0.5 * (0.1 + fb1) * (b1 - p10)
    if p90 > p50 and q > p50:
        b2 = min(q, p90)
        fb2 = 0.5 + 0.4 * (b2 - p50) / (p90 - p50)
        expected_leftover += 0.5 * (0.5 + fb2) * (b2 - p50)
    if q > p90:
        expected_leftover += q - p90

    expected_shortfall = 0.0
    if q < p10:
        expected_shortfall += p10 - q
    if p50 > p10 and q < p50:
        a1 = max(q, p10)
        fa1 = 0.1 + 0.4 * (a1 - p10) / (p50 - p10)
        expected_shortfall += 0.5 * ((1.0 - fa1) + 0.5) * (p50 - a1)
    if p90 > p50 and q < p90:
        a2 = max(q, p50)
        fa2 = 0.5 + 0.4 * (a2 - p50) / (p90 - p50)
        expected_shortfall += 0.5 * ((1.0 - fa2) + 0.1) * (p90 - a2)

    stockout_cost = cu_f * expected_shortfall
    leftover_cost = co_f * expected_leftover
    return {
        "expected_cost": float(stockout_cost + leftover_cost),
        "stockout_cost": float(stockout_cost),
        "leftover_cost": float(leftover_cost),
        "expected_shortfall": float(expected_shortfall),
        "expected_leftover": float(expected_leftover),
    }
