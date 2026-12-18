"""Check 5 nearest neighbours in final mode for the first 3 new SKUs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import K_NEIGHBOURS, PREVIEW_NEW_SKUS
from similarity import features, find_neighbours, fit_encoder

ROOT = Path(__file__).resolve().parents[1]


def _resolve_data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/ and pack/data/."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [ROOT / "data", ROOT / "pack" / "data"]
    for candidate in candidates:
        if (candidate / "sku_attributes_history.csv").exists() and (candidate / "new_skus.csv").exists():
            return candidate
    return ROOT / "data"


DATA_DIR = _resolve_data_dir()


def main() -> None:
    history = pd.read_csv(DATA_DIR / "sku_attributes_history.csv")
    new_skus = pd.read_csv(DATA_DIR / "new_skus.csv")

    encoder = fit_encoder(history)
    pool_features = np.array(
        [features(row, encoder, "final") for _, row in history.iterrows()],
        dtype=float,
    )

    for _, sku in new_skus.head(PREVIEW_NEW_SKUS).iterrows():
        target_features = features(sku, encoder, "final")
        idx, dists = find_neighbours(
            target_features,
            pool_features,
            k=K_NEIGHBOURS,
            mode="final",
            pool_sku_ids=history["sku_id"],
        )
        table = history.iloc[idx][["sub_category", "colour", "price_band"]].copy()
        table["distance"] = [f"{d:.3f}" for d in dists]
        print(f"{sku['sku_id']} | {sku['sku_name']} | {sku['sub_category']} | {sku['colour']}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
