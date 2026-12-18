"""Compute cold-start uncertainty scores (0-100), naive baseline orders, and explanations."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import (  # noqa: E402
    DAYS_PER_WEEK,
    HORIZON,
    K_NEIGHBOURS,
    MIN_LAUNCH_DATE,
    UNCERTAINTY_WEIGHTS,
)
from similarity import (  # noqa: E402
    _clean_material,
    features,
    find_neighbours,
    fit_encoder,
    has_unseen_attributes,
    normalise_colour,
)

MIN_NAIVE_GROUP = 3
DEFAULT_LEAST_CONFIDENT_N = 10


def _resolve_data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/, pack/data/ and FULL_CODE/data/."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [ROOT / "data", ROOT / "pack" / "data", CODE_ROOT / "data"]
    for candidate in candidates:
        required = ("sku_attributes_history.csv", "weekly_sales_history.csv", "new_skus.csv")
        if all((candidate / name).exists() for name in required):
            return candidate
    return ROOT / "data"


def _compute_eight_week_totals(
    history_df: pd.DataFrame,
    weekly_sales_df: pd.DataFrame,
) -> pd.Series:
    """Return 8-week national unit totals indexed by sku_id for full-launch SKUs."""
    eligible_hist = history_df
    if "launch_date" in history_df.columns:
        launch_dt = pd.to_datetime(history_df["launch_date"])
        eligible_hist = history_df[launch_dt >= pd.Timestamp(MIN_LAUNCH_DATE)]

    sales = weekly_sales_df.copy()
    if "week_number" not in sales.columns:
        merged = sales.merge(eligible_hist[["sku_id", "launch_date"]], on="sku_id", how="inner")
        merged["week_number"] = (
            pd.to_datetime(merged["week_start"]) - pd.to_datetime(merged["launch_date"])
        ).dt.days // DAYS_PER_WEEK + 1
    else:
        merged = sales[sales["sku_id"].isin(set(eligible_hist["sku_id"]))].copy()

    merged = merged[merged["week_number"].between(1, HORIZON)]
    unit_col = "units_sold" if "units_sold" in merged.columns else "national_units"
    nat = merged.groupby(["sku_id", "week_number"], as_index=False)[unit_col].sum()
    wk_counts = nat.groupby("sku_id")["week_number"].nunique()
    valid_ids = wk_counts[wk_counts == HORIZON].index
    nat_full = nat[nat["sku_id"].isin(valid_ids)]
    return nat_full.groupby("sku_id")[unit_col].sum().astype(float)


def naive_order(
    category: str,
    price_band: str,
    history_df: pd.DataFrame | None = None,
    weekly_sales_df: pd.DataFrame | None = None,
) -> float:
    """Return average 8-week national total units for (category, price_band) from eligible history."""
    if history_df is None or weekly_sales_df is None:
        data_dir = _resolve_data_dir()
        if history_df is None:
            history_df = pd.read_csv(data_dir / "sku_attributes_history.csv")
        if weekly_sales_df is None:
            weekly_sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv")

    totals_by_sku = _compute_eight_week_totals(history_df, weekly_sales_df)
    eligible = history_df[history_df["sku_id"].isin(totals_by_sku.index)].copy()
    if eligible.empty:
        return 0.0
    eligible["total_units"] = eligible["sku_id"].map(totals_by_sku).astype(float)

    cat_mask = eligible["category"].astype(str).str.strip() == str(category).strip()
    band_mask = eligible["price_band"].astype(str).str.strip() == str(price_band).strip()
    group = eligible.loc[cat_mask & band_mask, "total_units"]

    if len(group) >= MIN_NAIVE_GROUP:
        val = float(group.mean())
    else:
        cat_group = eligible.loc[cat_mask, "total_units"]
        if len(cat_group) > 0:
            val = float(cat_group.mean())
        else:
            val = float(eligible["total_units"].mean())

    return val if np.isfinite(val) else 0.0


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


def unsure_score(
    new_skus_df: pd.DataFrame,
    history_df: pd.DataFrame,
    weekly_sales_df: pd.DataFrame,
    predictions_df: pd.DataFrame | None = None,
    k: int = K_NEIGHBOURS,
) -> tuple[pd.DataFrame, bool]:
    """Score cold-start uncertainty (0 to 100) and return (scores_df, is_partial)."""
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

    is_partial = predictions_df is None
    if not is_partial:
        pred_tot = (
            predictions_df.groupby("sku_id", as_index=True)[["p10", "p50", "p90"]]
            .sum()
            .reindex(new_skus_df["sku_id"])
            .fillna(0.0)
        )
        p10_tot = pred_tot["p10"].to_numpy(dtype=float)
        p50_tot = pred_tot["p50"].to_numpy(dtype=float)
        p90_tot = pred_tot["p90"].to_numpy(dtype=float)
        spread = p90_tot - p10_tot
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
        p10_tot = np.zeros(len(new_skus_df), dtype=float)
        p50_tot = np.zeros(len(new_skus_df), dtype=float)
        p90_tot = np.zeros(len(new_skus_df), dtype=float)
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
        nbr_totals = pool_totals[idx]
        raw_dis = _raw_disagreement(nbr_totals)

        c_dist = _percentile_scale(nearest_dist, loo_dists)
        c_dis = _percentile_scale(raw_dis, loo_disagree)
        c_unseen, unseen_col, unseen_mat = _unseen_component(sku, encoder)
        c_width = float(width_scaled[pos])

        combined = (
            UNCERTAINTY_WEIGHTS["distance"] * c_dist
            + UNCERTAINTY_WEIGHTS["disagreement"] * c_dis
            + UNCERTAINTY_WEIGHTS["unseen"] * c_unseen
            + UNCERTAINTY_WEIGHTS["range_width"] * c_width
        )
        score = float(np.clip(100.0 * combined, 0.0, 100.0))

        rows.append({
            "sku_id": sku["sku_id"],
            "sku_name": sku.get("sku_name", ""),
            "category": sku["category"],
            "sub_category": sku["sub_category"],
            "price_band": sku["price_band"],
            "colour": sku["colour"],
            "material": _clean_material(sku["material"]),
            "distance": c_dist,
            "disagreement": c_dis,
            "range_width": c_width,
            "unseen": c_unseen,
            "unsure_score": score,
            "is_partial": is_partial,
            "unseen_colour": unseen_col,
            "unseen_material": unseen_mat,
            "nearest_dist": nearest_dist,
            "raw_disagreement": raw_dis,
            "n_neighbours_used": int(len(nbr_totals)),
            "nbr_min_units": float(np.min(nbr_totals)) if len(nbr_totals) else 0.0,
            "nbr_max_units": float(np.max(nbr_totals)) if len(nbr_totals) else 0.0,
            "pred_p10_total": float(p10_tot[pos]),
            "pred_p50_total": float(p50_tot[pos]),
            "pred_p90_total": float(p90_tot[pos]),
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["unsure_score", "sku_id"], ascending=[False, True]).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out, is_partial


def _format_reason(component: str, row: pd.Series) -> str:
    """Format one plain-English reason with real numbers for a scored SKU row."""
    if component == "distance":
        pct = int(round(100.0 * float(row["distance"])))
        if pct > 0:
            return f"Its closest past product is further away than {pct}% of past launches"
        return f"Its closest past product is at distance {float(row['nearest_dist']):.2f} among past launches"

    if component == "disagreement":
        k_used = int(row["n_neighbours_used"])
        lo = int(round(float(row["nbr_min_units"])))
        hi = int(round(float(row["nbr_max_units"])))
        return f"The {k_used} similar products sold between {lo:,} and {hi:,} units in 8 weeks"

    if component == "range_width":
        lo = int(round(float(row["pred_p10_total"])))
        hi = int(round(float(row["pred_p90_total"])))
        return f"The forecast range is wide: {lo:,} to {hi:,} units"

    col = str(row["colour"]) if pd.notna(row["colour"]) else "unknown"
    mat = str(row["material"]) if pd.notna(row["material"]) else "unknown"
    unseen_col = bool(row["unseen_colour"])
    unseen_mat = bool(row["unseen_material"])
    if unseen_col and unseen_mat:
        return f"The colour {col} and material {mat} have never been sold before"
    if unseen_col:
        return f"The colour {col} has never been sold before"
    if unseen_mat:
        return f"The material {mat} has never been sold before"
    return f"Both colour {col} and material {mat} matched 0 unseen attributes"


def _two_reasons(row: pd.Series, is_partial: bool) -> tuple[str, str]:
    """Select two distinct plain-English reasons; always include unseen when unseen > 0."""
    others = ["distance", "disagreement"]
    if not is_partial:
        others.append("range_width")
    others_ranked = sorted(
        others,
        key=lambda comp: float(UNCERTAINTY_WEIGHTS[comp]) * float(row[comp]),
        reverse=True,
    )

    if float(row["unseen"]) > 0.0:
        best_other = others_ranked[0]
        unseen_w = float(UNCERTAINTY_WEIGHTS["unseen"]) * float(row["unseen"])
        other_w = float(UNCERTAINTY_WEIGHTS[best_other]) * float(row[best_other])
        pair = ("unseen", best_other) if unseen_w >= other_w else (best_other, "unseen")
        return _format_reason(pair[0], row), _format_reason(pair[1], row)

    candidates = [*others, "unseen"]
    ranked = sorted(
        candidates,
        key=lambda comp: float(UNCERTAINTY_WEIGHTS[comp]) * float(row[comp]),
        reverse=True,
    )
    return _format_reason(ranked[0], row), _format_reason(ranked[1], row)


def least_confident(
    n: int = DEFAULT_LEAST_CONFIDENT_N,
    new_skus_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    weekly_sales_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    predictions_path: str | Path | None = None,
    k: int = K_NEIGHBOURS,
    return_all: bool = False,
):
    """Return the n new SKUs with highest uncertainty score and two plain-English reasons each."""
    if history_df is None or weekly_sales_df is None or new_skus_df is None:
        data_dir = _resolve_data_dir()
        if history_df is None:
            history_df = pd.read_csv(data_dir / "sku_attributes_history.csv")
        if weekly_sales_df is None:
            weekly_sales_df = pd.read_csv(data_dir / "weekly_sales_history.csv")
        if new_skus_df is None:
            new_skus_df = pd.read_csv(data_dir / "new_skus.csv")

    if predictions_df is None:
        pred_file = Path(predictions_path) if predictions_path is not None else ROOT / "submission" / "R4_predictions.csv"
        if pred_file.exists():
            predictions_df = pd.read_csv(pred_file)
            print("range width included")
        else:
            print("range width not included")
    else:
        print("range width included")

    all_scores, is_partial = unsure_score(
        new_skus_df=new_skus_df,
        history_df=history_df,
        weekly_sales_df=weekly_sales_df,
        predictions_df=predictions_df,
        k=k,
    )

    reasons = [_two_reasons(row, is_partial) for _, row in all_scores.iterrows()]
    all_scores["reason_1"] = [r[0] for r in reasons]
    all_scores["reason_2"] = [r[1] for r in reasons]

    top_n = all_scores.head(n).copy().reset_index(drop=True)
    if return_all:
        return top_n, all_scores, is_partial
    return top_n


def write_least_confident_outputs(
    top_n: pd.DataFrame,
    all_scores: pd.DataFrame,
    is_partial: bool,
    output_dir: str | Path = CODE_ROOT / "outputs",
) -> tuple[Path, Path]:
    """Write outputs/uncertainty_detail.csv and outputs/uncertainty_detail.md."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "uncertainty_detail.csv"
    md_path = out_dir / "uncertainty_detail.md"

    csv_cols = [
        "rank",
        "sku_id",
        "sku_name",
        "category",
        "sub_category",
        "price_band",
        "colour",
        "material",
        "unsure_score",
        "distance",
        "disagreement",
        "range_width",
        "unseen",
        "reason_1",
        "reason_2",
        "is_partial",
    ]
    top_n[csv_cols].to_csv(csv_path, index=False)

    status_line = "range width not included" if is_partial else "range width included"
    lines = [
        status_line,
        "",
        f"# Least-Confident New SKUs (Top {len(top_n)})",
        "",
        "| Rank | SKU ID | Sub-Category | Price Band | Colour | Material | Score | Reason 1 | Reason 2 |",
        "|---:|---|---|---|---|---|---:|---|---|",
    ]
    for _, r in top_n.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {r['sku_id']} | {r['sub_category']} | {r['price_band']} | "
            f"{r['colour']} | {r['material']} | {r['unsure_score']:.2f} | {r['reason_1']} | {r['reason_2']} |"
        )

    unseen_rows = all_scores[all_scores["unseen"] > 0]
    lines.extend([
        "",
        "## Never-seen colour or material",
        "",
        "These products look closer to past ones than they really are, so they are flagged separately.",
        "",
        "| Rank | SKU ID | Sub-Category | Colour | Material | Score |",
        "|---:|---|---|---|---|---:|",
    ])
    for _, r in unseen_rows.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {r['sku_id']} | {r['sub_category']} | "
            f"{r['colour']} | {r['material']} | {r['unsure_score']:.2f} |"
        )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def score_one(product_row, prediction=None, bundle=None) -> dict:
    """Return a fixture uncertainty summary (score 0-100, level, 2 reasons, rank out of 150)."""
    _ = (product_row, prediction, bundle)
    return {
        "score": 34.9,
        "level": "Medium",
        "reasons": [
            "Its closest past product is further away than 45% of past launches",
            "The 5 similar products sold within a moderate 8-week range",
        ],
        "rank": 75,
    }


def main() -> None:
    top_n, all_scores, is_partial = least_confident(n=DEFAULT_LEAST_CONFIDENT_N, return_all=True)
    csv_path, md_path = write_least_confident_outputs(top_n, all_scores, is_partial)

    s = all_scores["unsure_score"]
    print(f"\nScore distribution ({len(all_scores)} SKUs, is_partial={is_partial}): "
          f"min={s.min():.2f}, median={s.median():.2f}, max={s.max():.2f}")
    print(f"Wrote {csv_path} and {md_path}")
    print(top_n[["rank", "sku_id", "sub_category", "unsure_score", "reason_1", "reason_2"]].to_string(index=False))


if __name__ == "__main__":
    main()
