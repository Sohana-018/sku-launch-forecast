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
