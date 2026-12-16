"""Conformalized Quantile Regression (CQR) interval calibration and metrics."""

from __future__ import annotations

from decimal import Decimal
import math

import numpy as np
import pandas as pd

from config import (
    ALPHA,
    HORIZON,
    K_INTERVAL,
    TARGET_COVERAGE,
    TOL,
    W_COVERAGE,
    W_INTERVAL,
    W_WAPE,
)


def _extract_finite_column(df: pd.DataFrame, col: str) -> np.ndarray:
    """Extract a numeric column as a finite float64 1D array or raise ValueError."""
    if col not in df.columns:
        raise ValueError(f"Missing required column {col!r}")
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if np.isnan(values).any() or not np.isfinite(values).all():
        raise ValueError(f"Column {col!r} contains missing, non-numeric, or non-finite values")
    return values


def _validate_scalar_offset(offset: float) -> float:
    """Validate and convert scalar CQR offset to finite float."""
    if isinstance(offset, bool) or not isinstance(offset, (int, float, np.number)):
        raise ValueError(f"offset must be a finite scalar number, got {offset!r}")
    val = float(offset)
    if not np.isfinite(val):
        raise ValueError(f"offset must be finite, got {offset!r}")
    return val


def _validate_prediction_frame(df: pd.DataFrame, require_actuals: bool) -> dict[str, np.ndarray]:
    """Validate prediction frame structure, finiteness, non-negativity, and quantile ordering."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input predictions DataFrame must be non-empty")

    if "sku_id" in df.columns and "week_number" in df.columns:
        if df.duplicated(["sku_id", "week_number"]).any():
            raise ValueError("Duplicate (sku_id, week_number) rows found")

    p10 = _extract_finite_column(df, "p10")
    p50 = _extract_finite_column(df, "p50")
    p90 = _extract_finite_column(df, "p90")

    if (p10 < 0.0).any() or (p50 < 0.0).any() or (p90 < 0.0).any():
        raise ValueError("Prediction quantiles p10, p50, p90 must be non-negative")
    if (p10 > p50 + TOL).any() or (p50 > p90 + TOL).any() or (p10 > p90 + TOL).any():
        raise ValueError("Every row must satisfy p10 <= p50 <= p90")

    extracted = {"p10": p10, "p50": p50, "p90": p90}
    if require_actuals:
        actual = _extract_finite_column(df, "actual_units")
        if (actual < 0.0).any():
            raise ValueError("actual_units must be non-negative")
        extracted["actual_units"] = actual

    return extracted


def _conformal_rank(n: int, target_coverage: float) -> int:
    """Compute finite-sample conformal rank k = ceil((n + 1) * target_coverage)."""
    if n <= 0:
        raise ValueError("Sample size n must be positive")
    if not np.isfinite(target_coverage) or not (0.0 < target_coverage < 1.0):
        raise ValueError(f"target_coverage must be in (0, 1), got {target_coverage!r}")

    k = int(math.ceil(Decimal(n + 1) * Decimal(str(target_coverage))))
    if k > n:
        raise ValueError(
            f"Conformal rank k={k} exceeds sample size n={n} for "
            f"target_coverage={target_coverage}; require a larger sample so "
            f"ceil((n + 1) * target_coverage) <= n."
        )
    return k


def _interval_score_array(
    lo: np.ndarray,
    hi: np.ndarray,
    y: np.ndarray,
    alpha: float = ALPHA,
) -> np.ndarray:
    """Compute per-row Winkler interval score matching pack/evaluate.py."""
    return (
        (hi - lo)
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )


def interval_metrics(
    df: pd.DataFrame,
    target_coverage: float = TARGET_COVERAGE,
    alpha: float = ALPHA,
) -> dict[str, float]:
    """Compute coverage, WAPE, interval score, and primary score on predictions."""
    if not np.isfinite(target_coverage) or not (0.0 < target_coverage < 1.0):
        raise ValueError(f"target_coverage must be in (0, 1), got {target_coverage!r}")
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    cols = _validate_prediction_frame(df, require_actuals=True)
    p10, p50, p90, y = cols["p10"], cols["p50"], cols["p90"], cols["actual_units"]

    tot = float(y.sum())
    ybar = float(y.mean())
    coverage = float(np.mean((y >= p10) & (y <= p90)))
    mean_width = float(np.mean(p90 - p10))
    mean_is = float(_interval_score_array(p10, p90, y, alpha=alpha).mean())

    wape = float(np.abs(y - p50).sum() / tot) if tot > 0.0 else float("nan")
    sis = float(mean_is / ybar) if ybar > 0.0 else float("nan")

    c_wape = float(1.0 - min(wape, 1.0)) if np.isfinite(wape) else float("nan")
    c_cov = float(max(0.0, 1.0 - abs(coverage - target_coverage) / target_coverage))
    c_int = float(1.0 - min(sis / K_INTERVAL, 1.0)) if np.isfinite(sis) else float("nan")
    primary = (
        float(W_WAPE * c_wape + W_COVERAGE * c_cov + W_INTERVAL * c_int)
        if np.isfinite(c_wape) and np.isfinite(c_int)
        else float("nan")
    )

    return {
        "n_rows": int(len(y)),
        "horizon": int(HORIZON),
        "coverage": coverage,
        "target_coverage": float(target_coverage),
        "coverage_error": float(coverage - target_coverage),
        "wape": wape,
        "mean_width": mean_width,
        "interval_score": mean_is,
        "scaled_interval_score": sis,
        "c_wape": c_wape,
        "c_cov": c_cov,
        "c_int": c_int,
        "primary_score": primary,
    }


def conformity_scores(oof_df: pd.DataFrame) -> np.ndarray:
    """Compute CQR conformity scores max(p10 - actual_units, actual_units - p90)."""
    cols = _validate_prediction_frame(oof_df, require_actuals=True)
    p10, p90, y = cols["p10"], cols["p90"], cols["actual_units"]
    return np.maximum(p10 - y, y - p90).astype(float)


def fit_offset(
    oof_df: pd.DataFrame,
    target_coverage: float = TARGET_COVERAGE,
) -> float:
    """Fit global additive CQR offset as the k = ceil((n + 1) * target_coverage) order statistic."""
    scores = conformity_scores(oof_df)
    k = _conformal_rank(len(scores), target_coverage)
    sorted_scores = np.sort(scores)
    return float(sorted_scores[k - 1])


def _calibrate_arrays(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Apply scalar CQR offset to arrays and count bound-clipping adjustments."""
    p50_out = p50.copy()
    raw_p10_cal = p10 - offset
    raw_p90_cal = p90 + offset

    # Clipping p10 at 0.0 is valid for nonnegative sales targets (actual_units >= 0):
    # truncating negative lower bounds preserves coverage while keeping intervals valid.
    lower_clipped_zero = raw_p10_cal < 0.0
    p10_nonneg = np.maximum(raw_p10_cal, 0.0)
    lower_clamped_p50 = p10_nonneg > p50_out
    p10_out = np.minimum(p10_nonneg, p50_out)

    upper_raised_p50 = raw_p90_cal < p50_out
    p90_out = np.maximum(raw_p90_cal, p50_out)

    diagnostics = {
        "n_lower_clipped_zero": int(np.sum(lower_clipped_zero)),
        "n_lower_clamped_to_p50": int(np.sum(lower_clamped_p50)),
        "n_upper_raised_to_p50": int(np.sum(upper_raised_p50)),
    }
    return p10_out, p50_out, p90_out, diagnostics


def apply_calibration(df: pd.DataFrame, offset: float) -> pd.DataFrame:
    """Apply additive CQR offset symmetrically to P10/P90 while keeping P50 exact.

    Clipping the calibrated lower bound at zero is appropriate for nonnegative sales
    targets (actual_units >= 0), preserving coverage on valid demand realizations.
    """
    eff_offset = _validate_scalar_offset(offset)

    cols = _validate_prediction_frame(df, require_actuals=False)
    p10_out, p50_out, p90_out, _ = _calibrate_arrays(
        cols["p10"], cols["p50"], cols["p90"], eff_offset
    )

    assert np.isfinite(p10_out).all() and np.isfinite(p50_out).all() and np.isfinite(p90_out).all()
    assert (p10_out >= 0.0).all() and (p10_out <= p50_out).all() and (p50_out <= p90_out).all()

    out = df.copy()
    out["p10"] = p10_out
    out["p50"] = p50_out
    out["p90"] = p90_out
    return out


def _json_safe_metrics(metrics: dict[str, float]) -> dict[str, float | int | None]:
    """Convert non-finite metric values (e.g. NaN when total actuals == 0) to None for JSON."""
    cleaned: dict[str, float | int | None] = {}
    for key, val in metrics.items():
        if isinstance(val, (float, np.floating)) and not np.isfinite(float(val)):
            cleaned[key] = None
        elif isinstance(val, (int, np.integer)):
            cleaned[key] = int(val)
        else:
            cleaned[key] = float(val)
    return cleaned


def calibration_report(
    oof_df: pd.DataFrame,
    offset: float | None = None,
    target_coverage: float = TARGET_COVERAGE,
    alpha: float = ALPHA,
) -> dict:
    """Evaluate CQR calibration metrics on oof_df and report explicit fit provenance."""
    cols = _validate_prediction_frame(oof_df, require_actuals=True)
    eval_n = int(len(cols["p50"]))

    if offset is None:
        fit_k = _conformal_rank(eval_n, target_coverage)
        fitted_offset = fit_offset(oof_df, target_coverage=target_coverage)
        offset_source = "fitted_on_input"
        evaluation_scope = "in_sample_on_fitted_oof"
        after_label = "in_sample_calibrated_oof"
        fit_provenance = {
            "source": offset_source,
            "n_samples": eval_n,
            "k": int(fit_k),
            "target_coverage": float(target_coverage),
        }
        fit_n_samples: int | None = eval_n
        fit_rank_k: int | None = int(fit_k)
    else:
        fitted_offset = _validate_scalar_offset(offset)
        offset_source = "supplied_external"
        evaluation_scope = "evaluated_with_supplied_offset"
        after_label = "calibrated_with_supplied_offset"
        fit_provenance = {
            "source": offset_source,
            "n_samples": None,
            "k": None,
            "target_coverage": None,
        }
        fit_n_samples = None
        fit_rank_k = None

    before = _json_safe_metrics(
        interval_metrics(oof_df, target_coverage=target_coverage, alpha=alpha)
    )
    _, _, _, diagnostics = _calibrate_arrays(
        cols["p10"], cols["p50"], cols["p90"], fitted_offset
    )
    calibrated_df = apply_calibration(oof_df, fitted_offset)
    after = _json_safe_metrics(
        interval_metrics(calibrated_df, target_coverage=target_coverage, alpha=alpha)
    )

    report: dict = {
        "method": "cqr_global_additive",
        "offset": fitted_offset,
        "offset_source": offset_source,
        "evaluation_scope": evaluation_scope,
        "before_label": "uncalibrated_oof",
        "after_label": after_label,
        "target_coverage": float(target_coverage),
        "eval_n_samples": eval_n,
        "n_samples": fit_n_samples,
        "k": fit_rank_k,
        "fit_provenance": fit_provenance,
        "diagnostics": diagnostics,
        "before": before,
        "after": after,
    }

    if offset is None and "fold" in oof_df.columns and oof_df["fold"].nunique() >= 2:
        fold_values = sorted(oof_df["fold"].unique())
        min_train_n = min(int((oof_df["fold"] != fv).sum()) for fv in fold_values)
        min_req_k = int(math.ceil(Decimal(min_train_n + 1) * Decimal(str(target_coverage))))
        if min_req_k <= min_train_n:
            cross_frames: list[pd.DataFrame] = []
            fold_offsets: dict[str, float] = {}
            for fold_val in fold_values:
                fold_id = int(fold_val)
                train_part = oof_df[oof_df["fold"] != fold_val]
                val_part = oof_df[oof_df["fold"] == fold_val]
                fold_off = fit_offset(train_part, target_coverage=target_coverage)
                fold_offsets[str(fold_id)] = fold_off
                cross_frames.append(apply_calibration(val_part, fold_off))
            cross_df = pd.concat(cross_frames, ignore_index=True)
            report["fold_offsets"] = fold_offsets
            report["cross_fitted_scope"] = "cross_fitted_oof_diagnostic_not_independent_holdout"
            report["cross_fitted_oof_after"] = _json_safe_metrics(
                interval_metrics(cross_df, target_coverage=target_coverage, alpha=alpha)
            )

    return report
