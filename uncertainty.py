"""Compute cold-start uncertainty scores (0-100) for new SKUs."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from similarity import (  # noqa: E402
    _clean_material,
    features,
    find_neighbours,
    fit_encoder,
    has_unseen_attributes,
    normalise_colour,
)

WEIGHTS = {
    "distance": 0.25,
    "disagreement": 0.25,
    "range_width": 0.30,
    "unseen": 0.20,
}

DEFAULT_PREDICTIONS_PATH = ROOT / "submission" / "R4_predictions.csv"


def _resolve_data_dir() -> Path:
    for candidate in (ROOT / "data", ROOT / "pack" / "data"):
        required = ("sku_attributes_history.csv", "weekly_sales_history.csv", "new_skus.csv")
        if all((candidate / name).exists() for name in required):
            return candidate
    return ROOT / "data"


def _compute_eight_week_totals(
    history_df: pd.DataFrame,
    weekly_sales_df: pd.DataFrame,
) -> pd.Series:
    """Return 8-week national unit totals indexed by sku_id for full-launch SKUs."""
    sales = weekly_sales_df.copy()
    if "week_number" not in sales.columns:
        merged = sales.merge(history_df[["sku_id", "launch_date"]], on="sku_id", how="inner")
        merged["week_number"] = (
            pd.to_datetime(merged["week_start"]) - pd.to_datetime(merged["launch_date"])
        ).dt.days // 7 + 1
    else:
        merged = sales.copy()

    merged = merged[merged["week_number"].between(1, 8)]
    unit_col = "units_sold" if "units_sold" in merged.columns else "national_units"
    nat = merged.groupby(["sku_id", "week_number"], as_index=False)[unit_col].sum()
    wk_counts = nat.groupby("sku_id")["week_number"].nunique()
    valid_ids = wk_counts[wk_counts == 8].index
    nat_full = nat[nat["sku_id"].isin(valid_ids)]
    return nat_full.groupby("sku_id")[unit_col].sum().astype(float)


def _raw_disagreement(totals: np.ndarray) -> float:
    """Return std / mean for neighbour 8-week totals, or 0.0 when mean < 1 unit."""
    arr = np.asarray(totals, dtype=float)
    if len(arr) == 0:
        return 0.0
    mean = float(np.mean(arr))
    if not np.isfinite(mean) or mean < 1.0:
        return 0.0
    val = float(np.std(arr) / mean)
    return val if np.isfinite(val) else 0.0


def _percentile_scale(value: float, reference: np.ndarray) -> float:
    """Scale value to [0, 1] via empirical percentile in reference (0 -> 0.0)."""
    if not np.isfinite(value) or value <= 0.0 or len(reference) == 0:
        return 0.0
    return float(np.clip(np.mean(reference <= value), 0.0, 1.0))


def _unseen_component(sku: pd.Series, encoder: dict) -> tuple[float, bool, bool]:
    """Return (unseen_score, unseen_colour, unseen_material)."""
    if not has_unseen_attributes(sku, encoder):
        return 0.0, False, False
    unseen_col = normalise_colour(sku["colour"]) not in encoder["colour"]
    unseen_mat = _clean_material(sku["material"]) not in encoder["material"]
    score = 0.5 * float(unseen_col) + 0.5 * float(unseen_mat)
    return score, unseen_col, unseen_mat


def _active_weights(include_range_width: bool) -> dict[str, float]:
    """Return weights summing to 1.0, re-weighting proportionally if range_width is omitted."""
    if include_range_width:
        return dict(WEIGHTS)
    subset = {k: v for k, v in WEIGHTS.items() if k != "range_width"}
    total = sum(subset.values())
    return {k: v / total for k, v in subset.items()}


def unsure_score(
    new_skus_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    weekly_sales_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    predictions_path: str | Path | None = None,
    k: int = 5,
) -> pd.DataFrame:
    """Score cold-start uncertainty (0 to 100) for each SKU in new_skus_df."""
    if history_df is None or weekly_sales_df is None or new_skus_df is None:
        data_dir = _resolve_data_dir()
        if history_df is None:
            history_df = pd.read_csv(data_dir / "sku_attributes_history.csv")
        if weekly_sales_df is None:
            weekly_sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv")
        if new_skus_df is None:
            new_skus_df = pd.read_csv(data_dir / "new_skus.csv")

    encoder = fit_encoder(history_df)

    totals_by_sku = _compute_eight_week_totals(history_df, weekly_sales_df)
    pool_df = (
        history_df[history_df["sku_id"].isin(totals_by_sku.index)]
        .reset_index(drop=True)
    )
    pool_ids = pool_df["sku_id"]
    pool_totals = totals_by_sku.loc[pool_ids].to_numpy(dtype=float)
    pool_features = np.array(
        [features(row, encoder, "final") for _, row in pool_df.iterrows()],
        dtype=float,
    )

    n_pool = len(pool_df)
    k_loo = min(k, max(n_pool - 1, 1))
    k_new = min(k, n_pool)

    # Leave-one-out history distributions for scaling distance and disagreement (no leakage)
    loo_dists = np.zeros(n_pool, dtype=float)
    loo_disagree = np.zeros(n_pool, dtype=float)
    if n_pool > 1:
        for i in range(n_pool):
            near_idx, near_d = find_neighbours(
                pool_features[i],
                pool_features,
                k=k_loo,
                exclude_index=i,
                mode="final",
                pool_sku_ids=pool_ids,
            )
            loo_dists[i] = float(near_d[0])
            loo_disagree[i] = _raw_disagreement(pool_totals[near_idx])

    # Range width from predictions if available
    include_range_width = False
    if predictions_df is None:
        pred_file = Path(predictions_path) if predictions_path is not None else DEFAULT_PREDICTIONS_PATH
        if pred_file.exists():
            predictions_df = pd.read_csv(pred_file)
            include_range_width = True
        else:
            print("range width not included")
    else:
        include_range_width = True

    active_w = _active_weights(include_range_width)

    if include_range_width:
        pred_tot = (
            predictions_df.groupby("sku_id", as_index=True)[["p10", "p50", "p90"]]
            .sum()
            .reindex(new_skus_df["sku_id"])
            .fillna(0.0)
        )
        spread = (pred_tot["p90"] - pred_tot["p10"]).to_numpy(dtype=float)
        p50_tot = pred_tot["p50"].to_numpy(dtype=float)
        denom = np.maximum(p50_tot, 1.0)
        raw_widths = np.where(p50_tot < 1.0, spread, spread / denom)
        raw_widths = np.nan_to_num(raw_widths, nan=0.0, posinf=0.0, neginf=0.0)
        w_min = float(np.min(raw_widths)) if len(raw_widths) else 0.0
        w_max = float(np.max(raw_widths)) if len(raw_widths) else 0.0
        if w_max > w_min:
            width_scaled = (raw_widths - w_min) / (w_max - w_min)
        else:
            width_scaled = np.zeros_like(raw_widths)
    else:
        width_scaled = np.zeros(len(new_skus_df), dtype=float)

    rows = []
    for pos, (_, sku) in enumerate(new_skus_df.iterrows()):
        q_vec = features(sku, encoder, "final")
        idx, dists = find_neighbours(
            q_vec,
            pool_features,
            k=k_new,
            mode="final",
            pool_sku_ids=pool_ids,
        )
        nearest_dist = float(dists[0])
        raw_dis = _raw_disagreement(pool_totals[idx])

        c_dist = _percentile_scale(nearest_dist, loo_dists)
        c_dis = _percentile_scale(raw_dis, loo_disagree)
        c_unseen, unseen_col, unseen_mat = _unseen_component(sku, encoder)
        c_width = float(width_scaled[pos])

        combined = (
            active_w["distance"] * c_dist
            + active_w["disagreement"] * c_dis
            + active_w["unseen"] * c_unseen
            + active_w.get("range_width", 0.0) * c_width
        )
        score = float(np.clip(100.0 * combined, 0.0, 100.0))

        rows.append({
            "sku_id": sku["sku_id"],
            "sub_category": sku["sub_category"],
            "price_band": sku["price_band"],
            "colour": sku["colour"],
            "material": _clean_material(sku["material"]),
            "distance": c_dist,
            "disagreement": c_dis,
            "range_width": c_width,
            "unseen": c_unseen,
            "unsure_score": score,
            "unseen_colour": unseen_col,
            "unseen_material": unseen_mat,
            "nearest_dist": nearest_dist,
            "raw_disagreement": raw_dis,
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["unsure_score", "sku_id"], ascending=[False, True]).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def main() -> None:
    scores = unsure_score()
    s = scores["unsure_score"]
    print(f"\nScore distribution (150 SKUs): min={s.min():.2f}, median={s.median():.2f}, max={s.max():.2f}")

    unseen = scores[scores["unseen"] > 0][
        ["rank", "sku_id", "sub_category", "colour", "material", "unseen", "unsure_score"]
    ]
    print(f"\nUnseen colour/material SKUs ({len(unseen)}):")
    print(unseen.to_string(index=False))
    in_top20 = int((unseen["rank"] <= 20).sum())
    print(f"Unseen SKUs in top 20: {in_top20}/{len(unseen)}")

    print("\nTop 10 highest-uncertainty SKUs:")
    top10 = scores.head(10)[
        ["rank", "sku_id", "sub_category", "colour", "material", "distance", "disagreement", "range_width", "unseen", "unsure_score"]
    ]
    print(top10.to_string(index=False))


if __name__ == "__main__":
    main()
