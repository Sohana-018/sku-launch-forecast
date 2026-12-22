"""Validate uncertainty signals against realised error across the 4 rolling origins.

Mirrors run.run_rolling_origins() cohorts (O1=107 dev_truth SKUs; O2=97, O3=91, O4=43
subsequent launch cohorts), measures per-component Spearman rho and top-decile lift,
derives weights from clipped mean Spearman rho, compares composite before vs after
re-weighting, and writes FULL_CODE/artifacts/uncertainty_signal_ranking.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config  # noqa: E402
import data as data_mod  # noqa: E402
import run as run_mod  # noqa: E402
import uncertainty  # noqa: E402

SIGNAL_COLS = ("distance", "disagreement", "range_width", "unseen")
BASELINE_WEIGHTS: dict[str, float] = {
    "distance": 0.25,
    "disagreement": 0.25,
    "range_width": 0.30,
    "unseen": 0.20,
}
UNSEEN_WEIGHT_FLOOR = 0.10
DEFAULT_RANKING_JSON_PATH = CODE_ROOT / "artifacts" / "uncertainty_signal_ranking.json"


def _resolve_data_dir() -> Path:
    """R4_DATA first (as in run.py), then data/ and pack/data/."""
    candidates = [Path(os.environ["R4_DATA"])] if os.environ.get("R4_DATA") else []
    candidates += [ROOT / "data", ROOT / "pack" / "data"]
    for candidate in candidates:
        required = ("sku_attributes_history.csv", "weekly_sales_history.csv", "dev_truth.csv")
        if all((candidate / name).exists() for name in required):
            return candidate
    return ROOT / "data"


def _compute_weighted_composite(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = np.zeros(len(df), dtype=float)
    for col in SIGNAL_COLS:
        total += float(weights[col]) * df[col].to_numpy(dtype=float)
    return 100.0 * pd.Series(total, index=df.index, dtype=float)


def _spearman_or_zero(series: pd.Series, target: pd.Series) -> tuple[float, bool]:
    """Return (spearman_rho, is_constant) using pandas .corr(method='spearman')."""
    if series.nunique(dropna=True) <= 1 or target.nunique(dropna=True) <= 1:
        return 0.0, True
    rho = float(series.corr(target, method="spearman"))
    if not np.isfinite(rho):
        return 0.0, True
    return rho, False


def _top_decile_lift(df: pd.DataFrame, col: str, error_col: str = "realised_error") -> float:
    n_skus = len(df)
    if n_skus == 0:
        return 0.0
    cohort_mean = float(df[error_col].mean())
    if not np.isfinite(cohort_mean) or cohort_mean <= 0.0:
        return 0.0
    decile_n = max(1, round(0.10 * n_skus))
    ordered = df.sort_values([col, "sku_id"], ascending=[False, True], kind="mergesort")
    top_mean = float(ordered.head(decile_n)[error_col].mean())
    return float(top_mean / cohort_mean)


def evaluate_signal_ranking(
    df: pd.DataFrame,
    weights: dict[str, float],
    error_col: str = "realised_error",
    composite_col: str = "composite",
) -> dict[str, dict[str, Any]]:
    """Compute Spearman rho and top-decile lift per component and for the weighted composite."""
    work = df.copy()
    work[composite_col] = _compute_weighted_composite(work, weights)
    n_skus = int(len(work))
    decile_n = max(1, round(0.10 * n_skus)) if n_skus > 0 else 0

    results: dict[str, dict[str, Any]] = {}
    for col in (*SIGNAL_COLS, composite_col):
        rho, is_const = _spearman_or_zero(work[col], work[error_col])
        lift = _top_decile_lift(work, col, error_col=error_col)
        results[col] = {
            "rho": round(float(rho), 6),
            "top_decile_lift": round(float(lift), 6),
            "n_skus": n_skus,
            "decile_n": decile_n,
            "constant_signal": bool(is_const),
        }
    return results


def derive_weights_from_mean_rho(
    mean_rho: dict[str, float],
    unseen_floor: float = 0.0,
) -> dict[str, float]:
    """Clip mean Spearman rho at 0, apply optional unseen floor, renormalise to 1.0 at 2 decimals."""
    floor = max(0.0, min(1.0, float(unseen_floor)))
    floor_cents = int(round(floor * 100.0))
    remaining_cents = 100 - floor_cents

    other_cols = [k for k in SIGNAL_COLS if not (floor_cents > 0 and k == "unseen")]
    clipped = {k: max(0.0, float(mean_rho.get(k, 0.0))) for k in other_cols}
    total = sum(clipped.values())
    if total <= 0.0:
        out = {k: 0.0 for k in SIGNAL_COLS}
        out[other_cols[0]] = round(remaining_cents / 100.0, 2)
        if floor_cents > 0:
            out["unseen"] = round(floor_cents / 100.0, 2)
        return out

    raw_cents = {k: (clipped[k] / total) * remaining_cents for k in other_cols}
    rounded_cents = {k: int(np.floor(raw_cents[k] + 1e-12)) for k in other_cols}
    rem = remaining_cents - sum(rounded_cents.values())
    if rem != 0:
        order = sorted(
            other_cols,
            key=lambda k: (raw_cents[k] - rounded_cents[k], raw_cents[k]),
            reverse=True,
        )
        step = 1 if rem > 0 else -1
        for k in order[: abs(rem)]:
            rounded_cents[k] += step

    weights = {k: round(rounded_cents[k] / 100.0, 2) for k in other_cols}
    if floor_cents > 0:
        weights["unseen"] = round(floor_cents / 100.0, 2)
    return {k: weights[k] for k in SIGNAL_COLS}


def collect_origin_frames(data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Run the 4 rolling origins mirroring run_rolling_origins() and score each cohort."""
    resolved = data_dir if data_dir is not None else _resolve_data_dir()
    paths = run_mod.resolve_data_paths(resolved)
    raw_history_attrs = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
    weekly_sales_df = pd.read_csv(paths["weekly_sales_history"], dtype={"sku_id": str})
    weekly_sales_df["sku_id"] = weekly_sales_df["sku_id"].astype(str).str.strip()

    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=False,
    )

    launch_dt = pd.to_datetime(raw_history_attrs["launch_date"])
    cutoffs = [str(c) for c in config.TRAIN_CUTOFFS]
    origins_data: list[dict[str, Any]] = []

    for idx, cutoff in enumerate(cutoffs):
        origin_label = f"O{idx + 1}"
        next_cutoff = cutoffs[idx + 1] if idx + 1 < len(cutoffs) else None
        capture: list[pd.DataFrame] = []
        if idx == 0:
            report = run_mod.run_dev_holdout(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                train_cutoff=cutoff,
                details_out=capture,
            )
        else:
            report = run_mod.run_dev_holdout(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                train_cutoff=cutoff,
                cohort_start=cutoff,
                cohort_end=next_cutoff,
                details_out=capture,
            )

        captured_weekly = capture[0].copy()
        captured_weekly["sku_id"] = captured_weekly["sku_id"].astype(str).str.strip()
        cohort_ids = set(captured_weekly["sku_id"].unique())

        cohort_attrs = raw_history_attrs[raw_history_attrs["sku_id"].isin(cohort_ids)].copy()
        train_history = raw_history_attrs[
            (launch_dt < pd.Timestamp(cutoff)) & (~raw_history_attrs["sku_id"].isin(cohort_ids))
        ].copy()
        train_ids = set(train_history["sku_id"])
        train_sales = weekly_sales_df[weekly_sales_df["sku_id"].isin(train_ids)].copy()

        scores_df, is_partial = uncertainty.unsure_score(
            cohort_attrs,
            train_history,
            train_sales,
            predictions_df=captured_weekly[["sku_id", "week_number", "p10", "p50", "p90"]],
        )
        if is_partial:
            raise RuntimeError(f"{origin_label}: unsure_score returned is_partial=True unexpectedly")

        totals = (
            captured_weekly.groupby("sku_id", as_index=False)
            .agg(pred_total=("p50", "sum"), actual_total=("actual_units", "sum"))
        )
        merged = scores_df.merge(totals, on="sku_id", how="inner")
        valid_mask = (
            np.isfinite(merged["actual_total"])
            & (merged["actual_total"] > 0.0)
            & np.isfinite(merged["pred_total"])
        )
        for col in SIGNAL_COLS:
            valid_mask = valid_mask & np.isfinite(merged[col])

        dropped = int(len(cohort_ids) - int(valid_mask.sum()))
        merged = merged.loc[valid_mask].copy()
        merged["realised_error"] = (
            (merged["pred_total"] - merged["actual_total"]).abs() / merged["actual_total"]
        )

        origins_data.append({
            "origin": origin_label,
            "cutoff": cutoff,
            "cohort_end": next_cutoff,
            "n_expected": int(report["n_dev_skus"]),
            "n_skus": int(len(merged)),
            "n_dropped": dropped,
            "frame": merged,
        })

    return origins_data


def _print_origin_table(origin_info: dict[str, Any], metrics: dict[str, dict[str, Any]]) -> None:
    o_label = origin_info["origin"]
    note = " (O4 is 43 SKUs)" if o_label == "O4" else ""
    print(
        f"\n=== {o_label} (cutoff={origin_info['cutoff']}, n_skus={origin_info['n_skus']}"
        f"{note}, dropped={origin_info['n_dropped']}) ==="
    )
    print(f"{'signal':<14} {'spearman_rho':>13} {'top_decile_lift':>16} {'n_skus':>7} {'constant':>10}")
    print("-" * 64)
    for row_key in (*SIGNAL_COLS, "composite"):
        row = metrics[row_key]
        const_flag = "yes" if row["constant_signal"] else "no"
        print(
            f"{row_key:<14} {row['rho']:>13.4f} {row['top_decile_lift']:>16.4f} "
            f"{row['n_skus']:>7} {const_flag:>10}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure uncertainty signals across 4 rolling origins.")
    ap.add_argument("--data-dir", default=None, help="Optional pack data directory.")
    ap.add_argument(
        "--json-out",
        default=str(DEFAULT_RANKING_JSON_PATH),
        help=f"Output artifact JSON path (default: {DEFAULT_RANKING_JSON_PATH}).",
    )
    args = ap.parse_args(argv)

    origins_data = collect_origin_frames(Path(args.data_dir) if args.data_dir else None)

    before_weights = dict(BASELINE_WEIGHTS)
    before_by_origin: dict[str, dict[str, dict[str, Any]]] = {}
    for info in origins_data:
        metrics = evaluate_signal_ranking(info["frame"], before_weights)
        before_by_origin[info["origin"]] = metrics
        _print_origin_table(info, metrics)

    mean_rho_by_signal = {
        sig: float(np.mean([before_by_origin[info["origin"]][sig]["rho"] for info in origins_data]))
        for sig in SIGNAL_COLS
    }
    unseen_all_constant = all(before_by_origin[info["origin"]]["unseen"]["constant_signal"] for info in origins_data)
    floor = UNSEEN_WEIGHT_FLOOR if (unseen_all_constant or mean_rho_by_signal["unseen"] <= 0.0) else 0.0
    derived_weights = derive_weights_from_mean_rho(mean_rho_by_signal, unseen_floor=floor)

    print("\n=== Mean Spearman rho across 4 origins & derived weights ===")
    for sig in SIGNAL_COLS:
        note = " (constant across cohorts; 0.10 floor kept)" if sig == "unseen" and floor > 0 else ""
        print(f"  {sig:<14} mean_rho={mean_rho_by_signal[sig]:+.4f} -> weight={derived_weights[sig]:.2f}{note}")
    print(f"  weight sum = {sum(derived_weights.values()):.2f}")

    after_by_origin: dict[str, dict[str, dict[str, Any]]] = {}
    print("\n=== Composite before vs after re-weighting (per origin) ===")
    print(f"{'origin':<8} {'n_skus':>6} {'rho_before':>11} {'rho_after':>11} {'lift_before':>12} {'lift_after':>12}")
    print("-" * 64)
    for info in origins_data:
        o_label = info["origin"]
        after_metrics = evaluate_signal_ranking(info["frame"], derived_weights)
        after_by_origin[o_label] = after_metrics
        b_comp = before_by_origin[o_label]["composite"]
        a_comp = after_metrics["composite"]
        print(
            f"{o_label:<8} {info['n_skus']:>6} {b_comp['rho']:>11.4f} {a_comp['rho']:>11.4f} "
            f"{b_comp['top_decile_lift']:>12.4f} {a_comp['top_decile_lift']:>12.4f}"
        )

    mean_rho_before = float(np.mean([before_by_origin[o["origin"]]["composite"]["rho"] for o in origins_data]))
    mean_rho_after = float(np.mean([after_by_origin[o["origin"]]["composite"]["rho"] for o in origins_data]))
    mean_lift_before = float(np.mean([before_by_origin[o["origin"]]["composite"]["top_decile_lift"] for o in origins_data]))
    mean_lift_after = float(np.mean([after_by_origin[o["origin"]]["composite"]["top_decile_lift"] for o in origins_data]))
    print(
        f"{'Mean':<8} {'':>6} {mean_rho_before:>11.4f} {mean_rho_after:>11.4f} "
        f"{mean_lift_before:>12.4f} {mean_lift_after:>12.4f}"
    )

    payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": "Measured on 4 disjoint rolling origins (O1=107, O2=97, O3=91, O4=43 SKUs). O4 has 43 SKUs.",
        "before_weights": before_weights,
        "chosen_weights": derived_weights,
        "mean_rho_by_signal": {k: round(v, 6) for k, v in mean_rho_by_signal.items()},
        "origins": {
            info["origin"]: {
                "cutoff": info["cutoff"],
                "cohort_end": info["cohort_end"],
                "n_skus": info["n_skus"],
                "n_dropped": info["n_dropped"],
                "signals": {
                    sig: {
                        "rho": after_by_origin[info["origin"]][sig]["rho"],
                        "top_decile_lift": after_by_origin[info["origin"]][sig]["top_decile_lift"],
                        "n_skus": after_by_origin[info["origin"]][sig]["n_skus"],
                        "constant_signal": after_by_origin[info["origin"]][sig]["constant_signal"],
                    }
                    for sig in SIGNAL_COLS
                },
                "composite": {
                    "rho": after_by_origin[info["origin"]]["composite"]["rho"],
                    "top_decile_lift": after_by_origin[info["origin"]]["composite"]["top_decile_lift"],
                    "n_skus": after_by_origin[info["origin"]]["composite"]["n_skus"],
                    "constant_signal": after_by_origin[info["origin"]]["composite"]["constant_signal"],
                },
                "composite_before": {
                    "rho": before_by_origin[info["origin"]]["composite"]["rho"],
                    "top_decile_lift": before_by_origin[info["origin"]]["composite"]["top_decile_lift"],
                    "n_skus": before_by_origin[info["origin"]]["composite"]["n_skus"],
                    "constant_signal": before_by_origin[info["origin"]]["composite"]["constant_signal"],
                },
            }
            for info in origins_data
        },
        "mean_composite": {
            "before": {"rho": round(mean_rho_before, 6), "top_decile_lift": round(mean_lift_before, 6)},
            "after": {"rho": round(mean_rho_after, 6), "top_decile_lift": round(mean_lift_after, 6)},
        },
    }

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
