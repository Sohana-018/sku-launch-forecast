"""Audit final-mode 5-NN similarity across all 150 new SKUs."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from similarity import (  # noqa: E402
    features,
    find_neighbours,
    fit_encoder,
    has_unseen_attributes,
    normalise_colour,
)


def _resolve_data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/ and pack/data/."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [ROOT / "data", ROOT / "pack" / "data"]
    for candidate in candidates:
        if (candidate / "sku_attributes_history.csv").exists() and (candidate / "new_skus.csv").exists():
            return candidate
    return ROOT / "data"


def main() -> None:
    data_dir = _resolve_data_dir()
    history_df = pd.read_csv(data_dir / "sku_attributes_history.csv")
    new_df = pd.read_csv(data_dir / "new_skus.csv")

    encoder = fit_encoder(history_df)
    pool_features = np.array(
        [features(row, encoder, "final") for _, row in history_df.iterrows()],
        dtype=float,
    )
    pool_colours = history_df["colour"].map(normalise_colour).to_numpy()
    pool_subcats = history_df["sub_category"].astype(str).str.strip().to_numpy()
    pool_bands = history_df["price_band"].astype(str).str.strip().to_numpy()
    pool_prices = pd.to_numeric(history_df["price_inr"]).to_numpy(dtype=float)

    summary_rows = []
    unseen_rows = []
    price_outlier_rows = []

    for _, sku in new_df.iterrows():
        q_vec = features(sku, encoder, "final")
        idx, dists = find_neighbours(
            q_vec,
            pool_features,
            k=5,
            mode="final",
            pool_sku_ids=history_df["sku_id"],
        )

        sku_sub = str(sku["sub_category"]).strip()
        sku_band = str(sku["price_band"]).strip()
        sku_col = normalise_colour(sku["colour"])
        sku_mat = "unknown" if pd.isna(sku["material"]) or not str(sku["material"]).strip() else str(sku["material"]).strip()
        sku_price = float(sku["price_inr"])

        same_sub = int((pool_subcats[idx] == sku_sub).sum())
        same_band = int((pool_bands[idx] == sku_band).sum())
        same_col = int((pool_colours[idx] == sku_col).sum())
        nearest_dist = float(dists[0])

        summary_rows.append({
            "sku_id": sku["sku_id"],
            "sub_category": sku_sub,
            "price_band": sku_band,
            "colour": sku["colour"],
            "nearest_dist": round(nearest_dist, 4),
            "same_sub_category": same_sub,
            "same_price_band": same_band,
            "same_colour": same_col,
            "material": sku_mat,
        })

        if has_unseen_attributes(sku, encoder):
            unseen_colour = sku_col not in encoder["colour"]
            unseen_material = sku_mat not in encoder["material"]
            unseen_rows.append({
                "sku_id": sku["sku_id"],
                "sub_category": sku_sub,
                "price_band": sku_band,
                "colour": sku["colour"],
                "material": sku_mat,
                "unseen_colour": unseen_colour,
                "unseen_material": unseen_material,
                "nearest_dist": round(nearest_dist, 4),
            })

        nbr_prices = pool_prices[idx]
        bad_mask = (nbr_prices > 2.0 * sku_price) | (nbr_prices < 0.5 * sku_price)
        if bad_mask.any():
            bad_details = []
            for j, d in zip(idx[bad_mask], dists[bad_mask]):
                nbr = history_df.iloc[j]
                ratio = float(nbr["price_inr"]) / sku_price
                bad_details.append(
                    f"{nbr['sku_id']} (Rs.{int(nbr['price_inr'])}, {ratio:.2f}x, {nbr['price_band']}, d={d:.3f})"
                )
            price_outlier_rows.append({
                "sku_id": sku["sku_id"],
                "sub_category": sku_sub,
                "price_band": sku_band,
                "price_inr": int(sku_price),
                "bad_neighbours": "; ".join(bad_details),
            })

    summary_df = pd.DataFrame(summary_rows)
    table_cols = [
        "sku_id",
        "sub_category",
        "price_band",
        "colour",
        "nearest_dist",
        "same_sub_category",
        "same_price_band",
        "same_colour",
    ]
    print("=== PER-SKU NEIGHBOUR SUMMARY (150 NEW SKUS) ===")
    print(summary_df[table_cols].to_string(index=False))

    n_lt5_sub = int((summary_df["same_sub_category"] < 5).sum())
    print(f"\n1. New SKUs with < 5/5 neighbours in same sub_category: {n_lt5_sub}")
    if n_lt5_sub > 0:
        print(summary_df.loc[summary_df["same_sub_category"] < 5, table_cols].to_string(index=False))

    print("\n2. Top 10 new SKUs with largest nearest distance:")
    top10 = summary_df.sort_values(["nearest_dist", "sku_id"], ascending=[False, True]).head(10)
    print(
        top10[["sku_id", "sub_category", "price_band", "nearest_dist", "colour", "material"]].to_string(index=False)
    )

    print(f"\n3. New SKUs with unseen colour or material ({len(unseen_rows)}):")
    if unseen_rows:
        print(pd.DataFrame(unseen_rows).to_string(index=False))
    else:
        print("None")

    print(f"\n4. New SKUs with a neighbour price > 2x or < 0.5x ({len(price_outlier_rows)}):")
    if price_outlier_rows:
        print(pd.DataFrame(price_outlier_rows).to_string(index=False))
    else:
        print("None")


if __name__ == "__main__":
    main()
