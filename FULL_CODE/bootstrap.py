"""Paired SKU-level bootstrap comparisons across evaluation origins."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_bootstrap_skus(
    per_sku_a: pd.Series,
    per_sku_b: pd.Series,
    n_boot: int = 2000,
    seed: int = 0,
    higher_is_better: bool = True,
) -> dict[str, float | int | bool]:
    """Resample paired per-SKU metrics and return mean difference, 95% CI, and win share."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    a = pd.Series(per_sku_a).dropna()
    b = pd.Series(per_sku_b).dropna()
    if a.empty or set(a.index) != set(b.index):
        raise ValueError("per_sku_a and per_sku_b must share a non-empty sku_id index")

    sku_ids = pd.Index(sorted(a.index))
    a_vals = a.loc[sku_ids].to_numpy(dtype=float)
    b_vals = b.loc[sku_ids].to_numpy(dtype=float)
    diffs = a_vals - b_vals
    n = len(diffs)

    rng = np.random.default_rng(int(seed))
    boot_indices = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[boot_indices].mean(axis=1)

    if higher_is_better:
        win_share = float(np.mean(boot_means > 0.0))
    else:
        win_share = float(np.mean(boot_means < 0.0))

    return {
        "point_diff": float(np.mean(diffs)),
        "mean_diff": float(np.mean(boot_means)),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "share_a_beats_b": win_share,
        "higher_is_better": bool(higher_is_better),
        "n_skus": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
