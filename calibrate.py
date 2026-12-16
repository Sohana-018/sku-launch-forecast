"""Normalized Conformalized Quantile Regression (CQR) calibration and metrics."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math

import numpy as np
import pandas as pd

from config import (
    ALPHA,
    CO,
    CU,
    HORIZON,
    K_INTERVAL,
    TARGET_COVERAGE,
    TOL,
    W_COVERAGE,
    W_INTERVAL,
    W_WAPE,
)

BUY_RATIO_COLUMNS = [
    "sku_id",
    "fold",
    "actual_total",
    "predicted_total",
    "ratio",
    "is_low_conf",
    "has_unseen",
]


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
    """Compute normalized CQR scores max(p10 - actual_units, actual_units - p90) / max(p50, 1)."""
    cols = _validate_prediction_frame(oof_df, require_actuals=True)
    p10, p50, p90, y = cols["p10"], cols["p50"], cols["p90"], cols["actual_units"]
    scale = np.maximum(p50, 1.0)
    return (np.maximum(p10 - y, y - p90) / scale).astype(float)


def fit_offset(
    oof_df: pd.DataFrame,
    target_coverage: float = TARGET_COVERAGE,
) -> float:
    """Fit global normalized CQR quantile q as the k = ceil((n + 1) * target_coverage) score."""
    scores = conformity_scores(oof_df)
    k = _conformal_rank(len(scores), target_coverage)
    sorted_scores = np.sort(scores)
    return float(sorted_scores[k - 1])


def _calibrate_arrays(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Apply median-scaled CQR correction with Playbook 2.5 zero guard when p50 < 1."""
    p50_out = p50.copy()
    use_median_scale = p50_out >= 1.0
    delta = q * p50_out

    raw_p10_cal = np.where(use_median_scale, p10 - delta, p50_out - (p50_out - p10))
    raw_p90_cal = np.where(use_median_scale, p90 + delta, p50_out + (p90 - p50_out))

    # Clipping p10 at 0.0 is valid for nonnegative sales targets (actual_units >= 0):
    # truncating negative lower bounds preserves coverage while keeping intervals valid.
    lower_clipped_zero = raw_p10_cal < 0.0
    p10_nonneg = np.maximum(raw_p10_cal, 0.0)
    lower_clamped_p50 = p10_nonneg > p50_out
    p10_out = np.minimum(p10_nonneg, p50_out)

    upper_raised_p50 = raw_p90_cal < p50_out
    p90_out = np.maximum(raw_p90_cal, p50_out)

    diagnostics = {
        "n_zero_guarded": int(np.sum(~use_median_scale)),
        "n_lower_clipped_zero": int(np.sum(lower_clipped_zero)),
        "n_lower_clamped_to_p50": int(np.sum(lower_clamped_p50)),
        "n_upper_raised_to_p50": int(np.sum(upper_raised_p50)),
    }
    return p10_out, p50_out, p90_out, diagnostics


def apply_calibration(df: pd.DataFrame, offset: float) -> pd.DataFrame:
    """Apply normalized CQR quantile q via median scaling (or difference when p50 < 1).

    Keeps P50 unchanged and enforces 0 <= p10 <= p50 <= p90. Clipping the calibrated
    lower bound at zero is appropriate for nonnegative sales targets (actual_units >= 0).
    """
    q = _validate_scalar_offset(offset)

    cols = _validate_prediction_frame(df, require_actuals=False)
    p10_out, p50_out, p90_out, _ = _calibrate_arrays(
        cols["p10"], cols["p50"], cols["p90"], q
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
    holdout_df: pd.DataFrame | None = None,
) -> dict:
    """Evaluate normalized CQR metrics keeping in-sample OOF, cross-fitted, and holdout separate."""
    cols = _validate_prediction_frame(oof_df, require_actuals=True)
    eval_n = int(len(cols["p50"]))

    if offset is None:
        fit_k = _conformal_rank(eval_n, target_coverage)
        fitted_q = fit_offset(oof_df, target_coverage=target_coverage)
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
        fitted_q = _validate_scalar_offset(offset)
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
        cols["p10"], cols["p50"], cols["p90"], fitted_q
    )
    calibrated_df = apply_calibration(oof_df, fitted_q)
    after = _json_safe_metrics(
        interval_metrics(calibrated_df, target_coverage=target_coverage, alpha=alpha)
    )

    report: dict = {
        "method": "cqr_normalized_median",
        "offset": fitted_q,
        "q": fitted_q,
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
                fold_q = fit_offset(train_part, target_coverage=target_coverage)
                fold_offsets[str(fold_id)] = fold_q
                cross_frames.append(apply_calibration(val_part, fold_q))
            cross_df = pd.concat(cross_frames, ignore_index=True)
            report["fold_offsets"] = fold_offsets
            report["cross_fitted_scope"] = "cross_fitted_oof_diagnostic_not_independent_holdout"
            report["cross_fitted_oof_after"] = _json_safe_metrics(
                interval_metrics(cross_df, target_coverage=target_coverage, alpha=alpha)
            )

    if holdout_df is not None:
        _validate_prediction_frame(holdout_df, require_actuals=True)
        if "sku_id" in oof_df.columns and "sku_id" in holdout_df.columns:
            oof_skus = {str(x).strip() for x in oof_df["sku_id"]}
            holdout_skus = {str(x).strip() for x in holdout_df["sku_id"]}
            if not oof_skus.isdisjoint(holdout_skus):
                raise ValueError("holdout_df sku_id values overlap with calibration oof_df")
        holdout_calibrated = apply_calibration(holdout_df, fitted_q)
        report["holdout_scope"] = "independent_holdout_evaluation"
        report["holdout_before"] = _json_safe_metrics(
            interval_metrics(holdout_df, target_coverage=target_coverage, alpha=alpha)
        )
        report["holdout_after"] = _json_safe_metrics(
            interval_metrics(holdout_calibrated, target_coverage=target_coverage, alpha=alpha)
        )

    return report


def _to_positive_cost_fraction(value: object, name: str) -> Fraction:
    """Convert a positive finite cost value into an exact Fraction without float rounding noise."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, (int, np.integer)):
        frac = Fraction(int(value))
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name} must be finite, got {value!r}")
        frac = Fraction(value)
    elif isinstance(value, (float, np.floating)):
        num = float(value)
        if not np.isfinite(num):
            raise ValueError(f"{name} must be finite, got {value!r}")
        frac = Fraction(str(num))
    else:
        raise ValueError(f"{name} must be a positive finite numeric value, got {value!r}")

    if frac <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return frac


def critical_level(cu: int | float | Fraction | Decimal = CU, co: int | float | Fraction | Decimal = CO) -> Fraction:
    """Return the exact rational newsvendor critical ratio Fraction(cu, cu + co)."""
    cu_frac = _to_positive_cost_fraction(cu, "cu")
    co_frac = _to_positive_cost_fraction(co, "co")
    if cu_frac.denominator == 1 and co_frac.denominator == 1:
        return Fraction(cu_frac.numerator, cu_frac.numerator + co_frac.numerator)
    return cu_frac / (cu_frac + co_frac)


def ratio_rank(n: int, level: Fraction) -> int:
    """Compute exact 1-based integer rank ceil(n * level) using Fraction integer arithmetic."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"Sample size n must be an integer >= 1, got {n!r}")
    n_int = int(n)
    if n_int < 1:
        raise ValueError(f"Sample size n must be >= 1, got {n_int}")
    if not isinstance(level, Fraction):
        raise ValueError(f"level must be an exact Fraction in (0, 1), got {level!r}")
    if not (0 < level < 1):
        raise ValueError(f"level must lie strictly in (0, 1), got {level!r}")

    p = level.numerator
    q = level.denominator
    return (n_int * p + q - 1) // q


def _validate_ratio_array(ratios) -> np.ndarray:
    """Validate 1D finite non-negative ratio collection and return float64 array."""
    if ratios is None or isinstance(ratios, (str, bytes, dict)):
        raise ValueError("ratios must be a 1D collection of finite non-negative numbers")

    if isinstance(ratios, pd.Series):
        if pd.api.types.is_bool_dtype(ratios):
            raise ValueError("ratios cannot contain boolean values")
        raw_seq = ratios.tolist()
    elif isinstance(ratios, np.ndarray):
        if ratios.ndim != 1:
            raise ValueError(f"ratios must be 1-dimensional, got {ratios.ndim}D array")
        if np.issubdtype(ratios.dtype, np.bool_):
            raise ValueError("ratios cannot contain boolean values")
        raw_seq = ratios.tolist()
    else:
        try:
            raw_seq = list(ratios)
        except TypeError as exc:
            raise ValueError(f"ratios must be a 1D iterable collection: {exc}") from exc

    if len(raw_seq) == 0:
        raise ValueError("ratios must not be empty")

    cleaned: list[float] = []
    for item in raw_seq:
        if isinstance(item, (bool, np.bool_)) or isinstance(item, (list, tuple, dict, str, bytes, np.ndarray)):
            raise ValueError(f"ratios must contain finite scalar numbers, got {item!r}")
        try:
            val = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ratios must contain numeric values, got {item!r}") from exc
        if not np.isfinite(val):
            raise ValueError(f"ratios contains non-finite value {item!r}")
        if val < 0.0:
            raise ValueError(f"ratios must be non-negative, got {val!r}")
        cleaned.append(val)

    return np.asarray(cleaned, dtype=float)


def buy_ratio_quantile(
    ratios,
    cu: int | float | Fraction | Decimal = CU,
    co: int | float | Fraction | Decimal = CO,
) -> float:
    """Return exact 1-based critical_level order statistic sorted_ratios[k - 1]."""
    level = critical_level(cu=cu, co=co)
    arr = _validate_ratio_array(ratios)
    k = ratio_rank(len(arr), level)
    sorted_ratios = np.sort(arr)
    return float(sorted_ratios[k - 1])


def _contains_bool(series: pd.Series) -> bool:
    """Return True when series has boolean dtype or holds Python/NumPy bool values."""
    return bool(
        pd.api.types.is_bool_dtype(series)
        or series.map(lambda x: isinstance(x, (bool, np.bool_))).any()
    )


def _extract_sku_bool_flag(series: pd.Series, col: str, sku_id: str) -> bool:
    """Extract and verify consistent boolean SKU flag across an 8-week block."""
    if series.isna().any():
        raise ValueError(f"Column {col!r} contains missing values for sku_id {sku_id!r}")
    vals: list[bool] = []
    for raw in series:
        if not isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"Column {col!r} must contain boolean values, got {raw!r}")
        vals.append(bool(raw))
    if len(set(vals)) != 1:
        raise ValueError(f"Column {col!r} must be constant across all weeks for sku_id {sku_id!r}")
    return vals[0]


def buy_ratio_table(
    oof_df: pd.DataFrame,
    forecast_col: str = "p50",
    min_denominator: float = 1.0,
) -> pd.DataFrame:
    """Aggregate 8-week OOF actuals/forecasts into one buy ratio per SKU (Playbook section 2.5).

    ratio = actual_total / max(predicted_total, min_denominator). Every SKU is kept: the
    Playbook zero guard uses at least 1 as the denominator instead of dropping SKUs.
    Records how many SKUs needed the denominator guard in ``attrs['aggregation']`` while
    preserving the 7-column ``pd.DataFrame`` return contract.
    """
    if not isinstance(oof_df, pd.DataFrame) or oof_df.empty:
        raise ValueError("oof_df must be a non-empty DataFrame")
    if not isinstance(forecast_col, str) or not forecast_col.strip():
        raise ValueError(f"forecast_col must be a non-empty column name, got {forecast_col!r}")

    min_denom = _validate_scalar_offset(min_denominator)
    if min_denom <= 0.0:
        raise ValueError(f"min_denominator must be positive, got {min_denominator!r}")

    required_cols = [
        "sku_id",
        "week_number",
        "actual_units",
        forecast_col,
        "fold",
        "is_low_conf",
        "has_unseen",
    ]
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    work = oof_df.copy()

    sku_series = work["sku_id"].astype(str).str.strip()
    if work["sku_id"].isna().any() or sku_series.isin(["", "nan", "None"]).any():
        raise ValueError("Column 'sku_id' contains empty or missing values")
    work["sku_id"] = sku_series

    if _contains_bool(work["week_number"]):
        raise ValueError("Column 'week_number' must contain integer week numbers 1..8, not booleans")
    wk_vals = _extract_finite_column(work, "week_number")
    if not np.all(wk_vals == np.round(wk_vals)):
        raise ValueError("Column 'week_number' must contain integer week numbers 1..8")
    work["week_number"] = wk_vals.astype(int)
    if not work["week_number"].between(1, HORIZON).all():
        raise ValueError(f"Column 'week_number' must lie between 1 and {HORIZON}")

    if work.duplicated(["sku_id", "week_number"]).any():
        raise ValueError("Duplicate (sku_id, week_number) rows found")

    if _contains_bool(work["actual_units"]):
        raise ValueError("Column 'actual_units' must contain numeric demand values, not booleans")
    if _contains_bool(work[forecast_col]):
        raise ValueError(f"Column {forecast_col!r} must contain numeric forecast values, not booleans")
    actual_vals = _extract_finite_column(work, "actual_units")
    pred_vals = _extract_finite_column(work, forecast_col)
    if (actual_vals < 0.0).any():
        raise ValueError("actual_units must be non-negative")
    if (pred_vals < 0.0).any():
        raise ValueError(f"{forecast_col!r} must be non-negative")
    work["actual_units"] = actual_vals
    work[forecast_col] = pred_vals

    if _contains_bool(work["fold"]):
        raise ValueError("Column 'fold' must contain finite integer fold identifiers, not booleans")
    fold_vals = _extract_finite_column(work, "fold")
    if not np.all(fold_vals == np.round(fold_vals)):
        raise ValueError("Column 'fold' must contain finite integer fold identifiers")
    work["fold"] = fold_vals.astype(int)

    expected_weeks = set(range(1, HORIZON + 1))
    rows: list[dict] = []
    guarded_sku_ids: list[str] = []

    for sku_id, grp in work.groupby("sku_id", sort=False):
        weeks = grp["week_number"].tolist()
        if len(weeks) != HORIZON or set(weeks) != expected_weeks:
            raise ValueError(
                f"SKU {sku_id!r} must have all {HORIZON} weeks 1..{HORIZON}, found {sorted(weeks)}"
            )
        if grp["fold"].nunique() != 1:
            raise ValueError(f"SKU {sku_id!r} spans multiple folds; SKUs must stay grouped")

        fold_id = int(grp["fold"].iloc[0])
        is_low_conf = _extract_sku_bool_flag(grp["is_low_conf"], "is_low_conf", sku_id)
        has_unseen = _extract_sku_bool_flag(grp["has_unseen"], "has_unseen", sku_id)

        actual_total = float(grp["actual_units"].sum())
        predicted_total = float(grp[forecast_col].sum())
        if not (math.isfinite(actual_total) and math.isfinite(predicted_total)):
            raise ValueError(
                f"Aggregated totals must be finite for sku_id {sku_id!r}, "
                f"got actual_total={actual_total!r}, predicted_total={predicted_total!r}"
            )

        if predicted_total < min_denom:
            guarded_sku_ids.append(sku_id)

        ratio = float(actual_total / max(predicted_total, min_denom))
        if not math.isfinite(ratio):
            raise ValueError(
                f"Calculated buy ratio must be finite for sku_id {sku_id!r}, got ratio={ratio!r}"
            )
        rows.append({
            "sku_id": sku_id,
            "fold": fold_id,
            "actual_total": actual_total,
            "predicted_total": predicted_total,
            "ratio": ratio,
            "is_low_conf": is_low_conf,
            "has_unseen": has_unseen,
        })

    out = pd.DataFrame(rows, columns=BUY_RATIO_COLUMNS)
    out["fold"] = out["fold"].astype(int)
    out["actual_total"] = out["actual_total"].astype(float)
    out["predicted_total"] = out["predicted_total"].astype(float)
    out["ratio"] = out["ratio"].astype(float)
    out["is_low_conf"] = out["is_low_conf"].astype(bool)
    out["has_unseen"] = out["has_unseen"].astype(bool)

    out.attrs["aggregation"] = {
        "n_skus": int(len(out)),
        "n_denominator_guarded": int(len(guarded_sku_ids)),
        "guarded_sku_ids": guarded_sku_ids,
        "forecast_col": forecast_col,
        "min_denominator": float(min_denom),
    }
    return out


def buy_ratio_report(
    oof_df: pd.DataFrame,
    forecast_col: str = "p50",
    min_denominator: float = 1.0,
    cu: int | float | Fraction | Decimal = CU,
    co: int | float | Fraction | Decimal = CO,
) -> dict:
    """Summarize buy_ratio_table() over every SKU and its global critical-ratio quantile."""
    level = critical_level(cu=cu, co=co)
    table = buy_ratio_table(
        oof_df,
        forecast_col=forecast_col,
        min_denominator=min_denominator,
    )
    agg = dict(table.attrs["aggregation"])

    n_skus = agg["n_skus"]
    ratios_arr = table["ratio"].to_numpy(dtype=float)
    rank_k = ratio_rank(n_skus, level)
    quantile_val = buy_ratio_quantile(ratios_arr, cu=cu, co=co)
    ratio_summary = {
        "min": float(np.min(ratios_arr)),
        "median": float(np.median(ratios_arr)),
        "mean": float(np.mean(ratios_arr)),
        "max": float(np.max(ratios_arr)),
    }

    return {
        "forecast_col": agg["forecast_col"],
        "min_denominator": agg["min_denominator"],
        "cu": float(cu),
        "co": float(co),
        "critical_level": str(level),
        "critical_level_float": float(level),
        "n_skus": n_skus,
        "n_denominator_guarded": agg["n_denominator_guarded"],
        "guarded_sku_ids": agg["guarded_sku_ids"],
        "rank_k": rank_k,
        "buy_ratio_quantile": quantile_val,
        "ratio_summary": ratio_summary,
    }
