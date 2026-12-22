"""Final-mode batch prediction pipeline for new launch SKUs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

import calibrate
import config as config_mod
from config import (
    CONF_PERCENTILE,
    CV_STRATEGY,
    HORIZON,
    K_NEIGHBOURS,
    MODE,
    POOL_K,
    QUANTILES,
    TARGET_COVERAGE,
    USE_PARTIAL_POOLING,
)
import data as data_mod
import model as model_mod

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT.parent
DEFAULT_ARTIFACTS_DIR = CODE_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "model_bundle.joblib"
DEFAULT_CALIBRATION_PATH = DEFAULT_ARTIFACTS_DIR / "calibration.json"
DEFAULT_BUY_RATIOS_PATH = DEFAULT_ARTIFACTS_DIR / "buy_ratios.joblib"
DEFAULT_SUBMISSION_PATH = ROOT / "submission" / "R4_predictions.csv"

BUY_RATIO_ARTIFACT_TYPE = "buy_ratios"
BUY_RATIO_SCHEMA_VERSION = 1
BUY_RATIO_METHOD = "oof_8week_total_ratio"
BUY_RATIO_QUANTILE_RULE = "order_statistic_ceil_n_tau_exact"
BUY_RATIO_ARRAY_KEYS = (
    "sku_ids",
    "fold",
    "actual_total",
    "predicted_total",
    "ratio",
    "is_low_conf",
    "has_unseen",
)

EXPECTED_EVAL_SKUS = 150
EXPECTED_CALIBRATION_METHOD = "cqr_normalized_median"
REQUIRED_ARTIFACT_SETTINGS_KEYS = (
    "mode",
    "k",
    "percentile",
    "use_confidence_fallback",
    "target_coverage",
)
SUBMISSION_COLUMNS = ["sku_id", "week_number", "p10", "p50", "p90"]
REQUIRED_NEW_SKU_ATTRS = [
    "sku_id",
    "category",
    "sub_category",
    "colour",
    "material",
    "price_inr",
    "price_band",
    "brand_tier",
    "launch_month",
    "marketing_spend_flag",
]
REQUIRED_NUMERIC_ATTRS = ("price_inr", "launch_month", "marketing_spend_flag")
REQUIRED_CATEGORICAL_ATTRS = ("category", "sub_category", "price_band", "brand_tier")
ENCODER_VOCAB_KEYS = (
    "category",
    "sub_category",
    "price_band",
    "brand_tier",
    "colour",
    "material",
)


def _validate_final_mode(mode: str) -> None:
    """Enforce final mode and disallow silent fallback to baseline mode."""
    if mode != "final":
        raise ValueError(
            f"predict.py requires mode='final', got {mode!r}; baseline predictions cannot be substituted."
        )


def resolve_new_skus_path(new_skus_path: str | Path | None = None) -> Path:
    """Locate new_skus.csv or raise a clear FileNotFoundError."""
    if new_skus_path is not None:
        p = Path(new_skus_path)
        if not p.exists():
            raise FileNotFoundError(f"Required evaluation input file not found: {p}")
        return p

    candidates: list[Path] = []
    env_dir = os.environ.get("R4_DATA")
    if env_dir:
        candidates.append(Path(env_dir) / "new_skus.csv")
    candidates.extend([
        ROOT / "data" / "new_skus.csv",
        ROOT / "pack" / "data" / "new_skus.csv",
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Missing required new_skus.csv input file. Searched: {searched}"
    )


def _is_numeric_literal(text: str) -> bool:
    """Return True if a trimmed string parses as a number (including nan/inf)."""
    try:
        float(text)
        return True
    except ValueError:
        return False


def _validate_colour_column(series: pd.Series, source: str) -> None:
    """Reject missing, empty, boolean, or numeric colour entries."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        raise ValueError(
            f"{source} column 'colour' must contain string colour names, got dtype {series.dtype}."
        )
    for raw in series:
        if pd.isna(raw) or isinstance(raw, (bool, int, float, np.number, np.bool_)):
            raise ValueError(
                f"{source} column 'colour' contains missing or non-string values."
            )
        text = str(raw).strip()
        if not text or text.lower() in {"nan", "none", "null"} or _is_numeric_literal(text):
            raise ValueError(
                f"{source} column 'colour' contains invalid colour value {raw!r}."
            )


def load_new_skus_table(new_skus_path: str | Path | None = None) -> pd.DataFrame:
    """Load, validate, and clean new_skus.csv using data.load_new_skus()."""
    resolved = resolve_new_skus_path(new_skus_path)
    if not resolved.is_file():
        raise ValueError(f"New SKUs input path is not a file: {resolved}")

    try:
        raw_df = pd.read_csv(resolved)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError,
    ) as exc:
        raise ValueError(f"Malformed new SKUs CSV at {resolved}: {exc}") from exc

    if raw_df.empty:
        raise ValueError(f"New SKUs CSV at {resolved} contains no data rows.")

    required_cols = list(getattr(data_mod, "ATTR_COLS", REQUIRED_NEW_SKU_ATTRS))
    missing_cols = [col for col in required_cols if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"New SKUs CSV at {resolved} is missing required column(s): {missing_cols}"
        )

    _validate_colour_column(raw_df["colour"], f"New SKUs CSV at {resolved}")

    try:
        cleaned = data_mod.load_new_skus(resolved)
    except (
        KeyError,
        AttributeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
    ) as exc:
        raise ValueError(f"Failed to load new SKUs CSV at {resolved}: {exc}") from exc

    return validate_new_skus_df(cleaned, expected_skus=None)


def _validate_run_id(run_id: object, source: str) -> str:
    """Validate that artifact provenance run_id is a non-empty string."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{source} must contain a non-empty string 'run_id'.")
    return run_id.strip()


def validate_artifact_settings(
    settings: object,
    source: str = "artifact",
    expected_cv_strategy: str | None = None,
) -> dict:
    """Validate required model/calibration provenance settings dictionary."""
    if not isinstance(settings, dict):
        raise ValueError(f"{source} 'settings' must be a dictionary.")

    missing = [k for k in REQUIRED_ARTIFACT_SETTINGS_KEYS if k not in settings]
    if missing:
        raise ValueError(f"{source} 'settings' is missing required key(s): {missing}")

    mode_val = settings["mode"]
    if not isinstance(mode_val, str):
        raise ValueError(f"{source} settings['mode'] must be a string, got {mode_val!r}")
    _validate_final_mode(mode_val)

    raw_k = settings["k"]
    if isinstance(raw_k, (bool, np.bool_)) or not isinstance(raw_k, (int, np.integer)) or int(raw_k) < 1:
        raise ValueError(f"{source} settings['k'] must be a positive integer, got {raw_k!r}")
    k_val = int(raw_k)

    pct_val = _validate_finite_scalar(settings["percentile"], f"{source} settings['percentile']")
    if not (0.0 <= pct_val <= 100.0):
        raise ValueError(
            f"{source} settings['percentile'] must be in [0, 100], got {pct_val!r}"
        )

    raw_fb = settings["use_confidence_fallback"]
    if not isinstance(raw_fb, (bool, np.bool_)):
        raise ValueError(
            f"{source} settings['use_confidence_fallback'] must be a boolean, got {raw_fb!r}"
        )
    fb_val = bool(raw_fb)

    cov_val = _validate_finite_scalar(
        settings["target_coverage"], f"{source} settings['target_coverage']"
    )
    if not (0.0 < cov_val < 1.0):
        raise ValueError(
            f"{source} settings['target_coverage'] must be in (0, 1), got {cov_val!r}"
        )

    cv_val = settings.get("cv_strategy", "sku")
    if not isinstance(cv_val, str) or cv_val not in ("sku", "cluster"):
        raise ValueError(
            f"{source} settings['cv_strategy'] must be 'sku' or 'cluster', got {cv_val!r}"
        )
    active_cv = str(config_mod.CV_STRATEGY if expected_cv_strategy is None else expected_cv_strategy)
    if cv_val != active_cv:
        raise ValueError(
            f"{source} settings['cv_strategy']={cv_val!r} does not match active run strategy {active_cv!r}."
        )

    raw_hol = settings.get("use_holidays", False)
    if not isinstance(raw_hol, (bool, np.bool_)):
        raise ValueError(
            f"{source} settings['use_holidays'] must be a boolean, got {raw_hol!r}"
        )
    hol_val = bool(raw_hol)

    return {
        "mode": mode_val,
        "k": k_val,
        "percentile": pct_val,
        "use_confidence_fallback": fb_val,
        "target_coverage": cov_val,
        "cv_strategy": cv_val,
        "use_holidays": hol_val,
    }


def build_artifact_settings(
    mode: str = MODE,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    use_confidence_fallback: bool = False,
    target_coverage: float = TARGET_COVERAGE,
    cv_strategy: str | None = None,
    use_holidays: bool | None = None,
) -> dict:
    """Build and validate canonical provenance settings stored across paired artifacts."""
    selected_cv = str(config_mod.CV_STRATEGY if cv_strategy is None else cv_strategy)
    selected_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    return validate_artifact_settings(
        {
            "mode": mode,
            "k": k,
            "percentile": percentile,
            "use_confidence_fallback": use_confidence_fallback,
            "target_coverage": target_coverage,
            "cv_strategy": selected_cv,
            "use_holidays": selected_hol,
        },
        source="pipeline configuration",
        expected_cv_strategy=selected_cv,
    )


def validate_artifact_metadata(
    artifact: dict,
    source: str = "artifact",
    expected_mode: str | None = None,
    expected_cv_strategy: str | None = None,
) -> tuple[str, dict]:
    """Validate artifact run_id and settings provenance fields."""
    if not isinstance(artifact, dict):
        raise ValueError(f"{source} must be a dictionary.")

    missing = [key for key in ("run_id", "settings") if key not in artifact]
    if missing:
        raise ValueError(
            f"{source} is missing required provenance metadata field(s): {missing}. "
            "Regenerate both artifacts via run.py."
        )

    run_id = _validate_run_id(artifact["run_id"], source)
    settings = validate_artifact_settings(
        artifact["settings"],
        source=source,
        expected_cv_strategy=expected_cv_strategy,
    )

    if expected_mode is not None and settings["mode"] != expected_mode:
        raise ValueError(
            f"{source} settings['mode']={settings['mode']!r} is incompatible with expected {expected_mode!r}."
        )

    if "target_coverage" in artifact and artifact["target_coverage"] is not None:
        top_cov = _validate_finite_scalar(artifact["target_coverage"], f"{source}['target_coverage']")
        if not np.isclose(top_cov, settings["target_coverage"], rtol=0.0, atol=1e-12):
            raise ValueError(
                f"{source} has conflicting top-level target_coverage ({top_cov}) and "
                f"settings['target_coverage'] ({settings['target_coverage']})."
            )

    return run_id, settings


def validate_artifact_pair(
    model_bundle: dict,
    calibration_artifact: dict,
    mode: str = MODE,
    k: int | None = None,
    use_confidence_fallback: bool | None = None,
    percentile: float | None = None,
    target_coverage: float | None = None,
) -> tuple[str, dict]:
    """Ensure model_bundle and calibration artifact share run_id, settings, and compatible inference config."""
    _validate_final_mode(mode)
    bundle_run_id, bundle_settings = validate_artifact_metadata(
        model_bundle, "model_bundle", expected_mode=mode
    )
    cal_run_id, cal_settings = validate_artifact_metadata(
        calibration_artifact, "calibration artifact", expected_mode=mode
    )

    if bundle_run_id != cal_run_id:
        raise ValueError(
            f"Artifact run_id mismatch: model_bundle has {bundle_run_id!r}, "
            f"calibration artifact has {cal_run_id!r}. Refusing to pair artifacts from different runs."
        )

    mismatches: list[str] = []
    for key in ("mode", "k", "use_confidence_fallback", "cv_strategy", "use_holidays"):
        if bundle_settings[key] != cal_settings[key]:
            mismatches.append(f"{key}: model_bundle={bundle_settings[key]!r} vs calibration={cal_settings[key]!r}")
    for key in ("percentile", "target_coverage"):
        if not np.isclose(bundle_settings[key], cal_settings[key], rtol=0.0, atol=1e-12):
            mismatches.append(f"{key}: model_bundle={bundle_settings[key]!r} vs calibration={cal_settings[key]!r}")
    if mismatches:
        raise ValueError(
            "Incompatible settings between model_bundle and calibration artifact: "
            + "; ".join(mismatches)
        )

    if k is not None and int(k) != bundle_settings["k"]:
        raise ValueError(
            f"Incompatible prediction setting 'k': artifacts were built with k={bundle_settings['k']}, "
            f"got k={k}."
        )
    if use_confidence_fallback is not None and bool(use_confidence_fallback) != bundle_settings["use_confidence_fallback"]:
        raise ValueError(
            "Incompatible prediction setting 'use_confidence_fallback': artifacts were calibrated with "
            f"{bundle_settings['use_confidence_fallback']!r}, got {bool(use_confidence_fallback)!r}."
        )
    if percentile is not None and not np.isclose(float(percentile), bundle_settings["percentile"], rtol=0.0, atol=1e-12):
        raise ValueError(
            f"Incompatible setting 'percentile': artifacts require {bundle_settings['percentile']}, got {percentile}."
        )
    if target_coverage is not None and not np.isclose(
        float(target_coverage), bundle_settings["target_coverage"], rtol=0.0, atol=1e-12
    ):
        raise ValueError(
            f"Incompatible setting 'target_coverage': artifacts require {bundle_settings['target_coverage']}, "
            f"got {target_coverage}."
        )

    return bundle_run_id, bundle_settings


def _buy_ratio_reference(ratio: np.ndarray, is_low_conf: np.ndarray) -> dict:
    """Recompute the critical-ratio reference quantiles (global and low-confidence subset)."""
    level = calibrate.critical_level()
    n = int(len(ratio))
    low = ratio[is_low_conf]
    n_low = int(len(low))
    return {
        "cu": float(calibrate.CU),
        "co": float(calibrate.CO),
        "tau_num": int(level.numerator),
        "tau_den": int(level.denominator),
        "k": int(calibrate.ratio_rank(n, level)),
        "global_quantile": float(calibrate.buy_ratio_quantile(ratio)),
        "n_low_conf": n_low,
        "low_conf_k": int(calibrate.ratio_rank(n_low, level)) if n_low > 0 else None,
        "low_conf_quantile": float(calibrate.buy_ratio_quantile(low)) if n_low > 0 else None,
    }


def build_buy_ratio_artifact(
    table: pd.DataFrame,
    run_id: str,
    settings: dict,
    n_splits: int,
) -> dict:
    """Build the buy_ratios.joblib payload from calibrate.buy_ratio_table() output.

    Stores every SKU's OOF 8-week actual/predicted totals and ratio (Playbook 2.5) plus the
    exact 5/7 order-statistic reference quantiles. It does not choose a buy rule: that stays
    with decision.py.
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("buy-ratio table must be a non-empty DataFrame")
    missing = [c for c in calibrate.BUY_RATIO_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"buy-ratio table is missing column(s): {missing}")
    agg = dict(table.attrs.get("aggregation", {}))

    ratio = table["ratio"].to_numpy(dtype=float).copy()
    is_low_conf = table["is_low_conf"].to_numpy(dtype=bool).copy()
    artifact = {
        "artifact_type": BUY_RATIO_ARTIFACT_TYPE,
        "schema_version": BUY_RATIO_SCHEMA_VERSION,
        "run_id": _validate_run_id(run_id, "buy-ratio artifact"),
        "settings": validate_artifact_settings(dict(settings), source="buy-ratio artifact"),
        "method": BUY_RATIO_METHOD,
        "forecast_column": str(agg.get("forecast_col", "p50")),
        "min_denominator": float(agg.get("min_denominator", 1.0)),
        "quantile_rule": BUY_RATIO_QUANTILE_RULE,
        "horizon": int(HORIZON),
        "n_splits": int(n_splits),
        "n_skus": int(len(table)),
        "n_denominator_guarded": int(agg.get("n_denominator_guarded", 0)),
        "sku_ids": np.asarray(table["sku_id"].astype(str).tolist(), dtype=object),
        "fold": table["fold"].to_numpy(dtype=np.int64).copy(),
        "actual_total": table["actual_total"].to_numpy(dtype=float).copy(),
        "predicted_total": table["predicted_total"].to_numpy(dtype=float).copy(),
        "ratio": ratio,
        "is_low_conf": is_low_conf,
        "has_unseen": table["has_unseen"].to_numpy(dtype=bool).copy(),
        "reference": _buy_ratio_reference(ratio, is_low_conf),
        # Team decision T1 (how low-confidence SKUs use the ratios) is not made here.
        "low_conf_rule": None,
    }
    validate_buy_ratio_artifact(
        artifact,
        source="buy-ratio artifact",
        expected_cv_strategy=artifact["settings"].get("cv_strategy"),
    )
    return artifact


def validate_buy_ratio_artifact(
    artifact: dict,
    source: str = "buy-ratio artifact",
    expected_mode: str | None = None,
    expected_cv_strategy: str | None = None,
) -> tuple[str, dict]:
    """Validate buy_ratios.joblib content, recomputing ratios and reference quantiles."""
    if not isinstance(artifact, dict):
        raise ValueError(f"{source} must be a dictionary.")
    if artifact.get("artifact_type") != BUY_RATIO_ARTIFACT_TYPE:
        raise ValueError(
            f"{source} has artifact_type {artifact.get('artifact_type')!r}; expected {BUY_RATIO_ARTIFACT_TYPE!r}."
        )
    if artifact.get("schema_version") != BUY_RATIO_SCHEMA_VERSION:
        raise ValueError(
            f"{source} has schema_version {artifact.get('schema_version')!r}; expected {BUY_RATIO_SCHEMA_VERSION}."
        )
    run_id, settings = validate_artifact_metadata(
        artifact,
        source,
        expected_mode=expected_mode,
        expected_cv_strategy=expected_cv_strategy,
    )

    if artifact.get("method") != BUY_RATIO_METHOD:
        raise ValueError(f"{source} has method {artifact.get('method')!r}; expected {BUY_RATIO_METHOD!r}.")
    if artifact.get("quantile_rule") != BUY_RATIO_QUANTILE_RULE:
        raise ValueError(f"{source} has unexpected quantile_rule {artifact.get('quantile_rule')!r}.")
    if artifact.get("forecast_column") != "p50":
        raise ValueError(f"{source} forecast_column must be 'p50', got {artifact.get('forecast_column')!r}.")
    if artifact.get("horizon") != HORIZON:
        raise ValueError(f"{source} horizon must be {HORIZON}, got {artifact.get('horizon')!r}.")
    min_denom = _validate_finite_scalar(artifact.get("min_denominator"), f"{source} min_denominator")
    if min_denom <= 0.0:
        raise ValueError(f"{source} min_denominator must be positive, got {min_denom!r}.")

    n_skus = artifact.get("n_skus")
    if isinstance(n_skus, (bool, np.bool_)) or not isinstance(n_skus, (int, np.integer)) or int(n_skus) < 1:
        raise ValueError(f"{source} n_skus must be a positive integer, got {n_skus!r}.")
    n_skus = int(n_skus)

    arrays: dict[str, np.ndarray] = {}
    for key in BUY_RATIO_ARRAY_KEYS:
        if key not in artifact:
            raise ValueError(f"{source} is missing array {key!r}.")
        arr = np.asarray(artifact[key])
        if arr.ndim != 1 or len(arr) != n_skus:
            raise ValueError(f"{source} array {key!r} must be 1-D with length n_skus={n_skus}.")
        arrays[key] = arr

    sku_ids = [str(s) for s in arrays["sku_ids"]]
    if any(not s.strip() for s in sku_ids):
        raise ValueError(f"{source} contains blank sku_ids.")
    if len(set(sku_ids)) != n_skus:
        raise ValueError(f"{source} contains duplicate sku_ids.")

    for key in ("is_low_conf", "has_unseen"):
        if arrays[key].dtype != bool:
            raise ValueError(f"{source} array {key!r} must be boolean.")
    if not np.issubdtype(arrays["fold"].dtype, np.integer) or (arrays["fold"] < 0).any():
        raise ValueError(f"{source} fold array must hold non-negative integers.")

    numeric: dict[str, np.ndarray] = {}
    for key in ("actual_total", "predicted_total", "ratio"):
        try:
            vals = arrays[key].astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source} array {key!r} must be numeric.") from exc
        if not np.isfinite(vals).all():
            raise ValueError(f"{source} array {key!r} contains non-finite values.")
        if (vals < 0.0).any():
            raise ValueError(f"{source} array {key!r} contains negative values.")
        numeric[key] = vals

    expected_ratio = numeric["actual_total"] / np.maximum(numeric["predicted_total"], min_denom)
    if not np.allclose(numeric["ratio"], expected_ratio, rtol=1e-12, atol=1e-12):
        raise ValueError(
            f"{source} ratio array does not equal actual_total / max(predicted_total, {min_denom})."
        )

    stored_ref = artifact.get("reference")
    if not isinstance(stored_ref, dict):
        raise ValueError(f"{source} is missing the 'reference' dictionary.")
    expected_ref = _buy_ratio_reference(numeric["ratio"], arrays["is_low_conf"])
    for key, expected in expected_ref.items():
        got = stored_ref.get(key)
        if expected is None or isinstance(expected, int):
            ok = got == expected
        else:
            ok = got is not None and np.isclose(float(got), expected, rtol=0.0, atol=1e-12)
        if not ok:
            raise ValueError(
                f"{source} reference[{key!r}]={got!r} does not match recomputed value {expected!r}."
            )

    return run_id, settings


def save_buy_ratios(artifact: dict, path: str | Path = DEFAULT_BUY_RATIOS_PATH) -> Path:
    """Validate and save the buy-ratio artifact with joblib."""
    validate_buy_ratio_artifact(artifact)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out)
    return out


def load_buy_ratios(
    path: str | Path = DEFAULT_BUY_RATIOS_PATH,
    mode: str = MODE,
    expected_cv_strategy: str | None = None,
) -> dict:
    """Load and validate buy_ratios.joblib written by run.py."""
    _validate_final_mode(mode)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Required buy-ratio artifact not found: {p}. Regenerate all artifacts via run.py."
        )
    artifact = joblib.load(p)
    validate_buy_ratio_artifact(
        artifact,
        source=f"buy-ratio artifact at {p}",
        expected_mode=mode,
        expected_cv_strategy=expected_cv_strategy,
    )
    return artifact


def validate_artifact_set(
    model_bundle: dict,
    calibration_artifact: dict,
    buy_ratio_artifact: dict,
    mode: str = MODE,
) -> tuple[str, dict]:
    """Ensure model bundle, calibration and buy ratios all come from the same run.py run."""
    run_id, settings = validate_artifact_pair(model_bundle, calibration_artifact, mode=mode)
    br_run_id, br_settings = validate_buy_ratio_artifact(
        buy_ratio_artifact, "buy-ratio artifact", expected_mode=mode
    )
    if br_run_id != run_id:
        raise ValueError(
            f"Artifact run_id mismatch: model_bundle/calibration have {run_id!r}, "
            f"buy-ratio artifact has {br_run_id!r}. Refusing to pair artifacts from different runs."
        )
    mismatches: list[str] = []
    for key in ("mode", "k", "use_confidence_fallback", "cv_strategy", "use_holidays"):
        if settings[key] != br_settings[key]:
            mismatches.append(f"{key}: model_bundle={settings[key]!r} vs buy_ratios={br_settings[key]!r}")
    for key in ("percentile", "target_coverage"):
        if not np.isclose(settings[key], br_settings[key], rtol=0.0, atol=1e-12):
            mismatches.append(f"{key}: model_bundle={settings[key]!r} vs buy_ratios={br_settings[key]!r}")
    if mismatches:
        raise ValueError(
            "Incompatible settings between model_bundle and buy-ratio artifact: " + "; ".join(mismatches)
        )
    return run_id, settings


def load_model_bundle(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    mode: str = MODE,
    require_metadata: bool = True,
    expected_cv_strategy: str | None = None,
) -> dict:
    """Load a fitted final-mode model bundle artifact produced by run.py / model.fit_full_model()."""
    _validate_final_mode(mode)
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required model artifact not found: {path}. "
            "Fit and save the final-mode bundle using model.fit_full_model() (e.g. via run.py) "
            "before invoking predict.py."
        )
    bundle = joblib.load(path)
    validate_model_bundle(
        bundle,
        mode=mode,
        require_metadata=require_metadata,
        expected_cv_strategy=expected_cv_strategy,
    )
    return bundle


def _extract_calibration_q(payload: dict, source: str) -> float:
    """Validate and extract normalized CQR scalar q from a calibration artifact payload."""
    method = payload.get("method")
    if method is None or (isinstance(method, str) and not method.strip()):
        raise ValueError(
            f"Calibration artifact at {source} is missing required 'method' field "
            f"(expected {EXPECTED_CALIBRATION_METHOD!r})."
        )
    if method != EXPECTED_CALIBRATION_METHOD:
        raise ValueError(
            f"Incompatible calibration method {method!r} in {source}; "
            f"expected {EXPECTED_CALIBRATION_METHOD!r}."
        )

    has_q = "q" in payload and payload["q"] is not None
    has_offset = "offset" in payload and payload["offset"] is not None
    if not has_q and not has_offset:
        raise ValueError(
            f"Calibration artifact at {source} must contain a numeric 'q' or 'offset' field."
        )

    if has_q and has_offset:
        q_val = _validate_calibration_value(payload["q"])
        off_val = _validate_calibration_value(payload["offset"])
        if not np.isclose(q_val, off_val, rtol=1e-12, atol=1e-12):
            raise ValueError(
                f"Calibration artifact at {source} has mismatched 'q' ({q_val}) and 'offset' ({off_val})."
            )
        return q_val

    raw_q = payload["q"] if has_q else payload["offset"]
    return _validate_calibration_value(raw_q)


def load_calibration_artifact(
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
    mode: str = MODE,
    require_metadata: bool = True,
    expected_cv_strategy: str | None = None,
) -> dict:
    """Load and validate full saved JSON calibration artifact including run_id and settings."""
    _validate_final_mode(mode)
    path = Path(calibration_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required calibration artifact not found: {path}. "
            "Fit and save calibration output via calibrate.fit_offset() / calibrate.calibration_report() "
            "before invoking predict.py."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Could not parse calibration JSON at {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Calibration artifact at {path} must be a JSON object with "
            f"method={EXPECTED_CALIBRATION_METHOD!r}, got {type(payload).__name__}."
        )

    _extract_calibration_q(payload, str(path))
    if require_metadata or "run_id" in payload or "settings" in payload:
        validate_artifact_metadata(
            payload,
            f"Calibration artifact at {path}",
            expected_mode=mode,
            expected_cv_strategy=expected_cv_strategy,
        )

    return payload


def load_calibration_offset(
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
    mode: str = MODE,
    require_metadata: bool = True,
) -> float:
    """Load fitted normalized CQR quantile q from a saved JSON calibration artifact."""
    path = Path(calibration_path)
    payload = load_calibration_artifact(
        path, mode=mode, require_metadata=require_metadata
    )
    return _extract_calibration_q(payload, str(path))


def _validate_calibration_value(calibration_offset: float) -> float:
    """Validate that calibration quantile q is a finite non-boolean numeric scalar."""
    if isinstance(calibration_offset, bool) or not isinstance(
        calibration_offset, (int, float, np.number)
    ):
        raise ValueError(
            f"calibration_offset must be a finite scalar float, got {calibration_offset!r}"
        )
    val = float(calibration_offset)
    if not np.isfinite(val):
        raise ValueError(f"calibration_offset must be finite, got {calibration_offset!r}")
    return val


def _validate_finite_scalar(value: object, field_name: str) -> float:
    """Validate that value is a finite non-boolean numeric scalar and return float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{field_name} must be a finite scalar number, got {value!r}")
    num = float(value)
    if not np.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return num


def _validate_encoder(encoder: object) -> dict:
    """Validate fitted similarity.fit_encoder() dictionary structure."""
    if not isinstance(encoder, dict):
        raise ValueError("model_bundle['encoder'] must be a dictionary returned by similarity.fit_encoder()")

    required_encoder_keys = (*ENCODER_VOCAB_KEYS, "price_stats")
    missing_keys = [k for k in required_encoder_keys if k not in encoder]
    if missing_keys:
        raise ValueError(f"model_bundle['encoder'] is missing required fields: {missing_keys}")

    for key in ENCODER_VOCAB_KEYS:
        vocab = encoder[key]
        if not isinstance(vocab, (list, tuple)) or len(vocab) == 0:
            raise ValueError(f"model_bundle['encoder'][{key!r}] must be a non-empty list of strings")
        if any(not isinstance(item, str) or not item.strip() for item in vocab):
            raise ValueError(f"model_bundle['encoder'][{key!r}] must contain non-empty strings")

    price_stats = encoder["price_stats"]
    if not isinstance(price_stats, dict) or len(price_stats) == 0:
        raise ValueError("model_bundle['encoder']['price_stats'] must be a non-empty dictionary")
    for sub_cat, stats in price_stats.items():
        if not isinstance(stats, dict) or "mean" not in stats or "std" not in stats:
            raise ValueError(
                f"model_bundle['encoder']['price_stats'][{sub_cat!r}] must contain 'mean' and 'std'"
            )
        _validate_finite_scalar(
            stats["mean"], f"model_bundle['encoder']['price_stats'][{sub_cat!r}]['mean']"
        )
        std_val = _validate_finite_scalar(
            stats["std"], f"model_bundle['encoder']['price_stats'][{sub_cat!r}]['std']"
        )
        if std_val <= 0.0:
            raise ValueError(
                f"model_bundle['encoder']['price_stats'][{sub_cat!r}]['std'] must be positive, got {std_val}"
            )

    return encoder


def _validate_models(models: object) -> None:
    """Validate fitted quantile regressors exist and expose callable predict() methods."""
    if not isinstance(models, dict) or any(alpha not in models for alpha in QUANTILES):
        raise ValueError(f"model_bundle['models'] must contain quantile models for {QUANTILES}")

    for alpha in QUANTILES:
        reg = models[alpha]
        if reg is None or not callable(getattr(reg, "predict", None)):
            raise ValueError(
                f"model_bundle['models'][{alpha!r}] must expose a callable predict() method"
            )
    if "transform" in models:
        transform = models["transform"]
        if transform not in ("raw", "log1p"):
            raise ValueError(
                f"model_bundle['models']['transform'] must be 'raw' or 'log1p', got {transform!r}"
            )
        if transform == "log1p":
            smearing = _validate_finite_scalar(
                models.get("smearing"), "model_bundle['models']['smearing']"
            )
            if smearing < 1.0:
                raise ValueError(
                    f"model_bundle['models']['smearing'] must be >= 1.0, got {smearing!r}"
                )


def _validate_pool(
    pool: object,
    encoder: dict,
    feature_columns: object,
    mode: str = MODE,
    use_holidays: bool = False,
) -> None:
    """Validate historical analogue pool arrays, 8-week sales shape, and feature schema."""
    _validate_final_mode(mode)
    if not isinstance(pool, dict):
        raise ValueError("model_bundle['pool'] must be a dictionary")
    for key in ("sku_ids", "features", "sales", "feature_names"):
        if key not in pool:
            raise ValueError(f"model_bundle['pool'] is missing required key {key!r}")

    sku_ids_raw = pool["sku_ids"]
    if isinstance(sku_ids_raw, (str, bytes)) or not isinstance(
        sku_ids_raw, (list, tuple, np.ndarray, pd.Series, pd.Index)
    ):
        raise ValueError("model_bundle['pool']['sku_ids'] must be a 1D sequence of SKU IDs")
    sku_ids_arr = np.asarray(sku_ids_raw)
    if sku_ids_arr.ndim != 1 or len(sku_ids_arr) == 0:
        raise ValueError("model_bundle['pool']['sku_ids'] must be a non-empty 1D array")
    n_pool = len(sku_ids_arr)

    try:
        features_arr = np.asarray(pool["features"], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model_bundle['pool']['features'] must be numeric: {exc}") from exc
    if features_arr.ndim != 2 or features_arr.shape[0] != n_pool or features_arr.shape[1] == 0:
        raise ValueError(
            f"model_bundle['pool']['features'] must be a 2D array with {n_pool} rows, got shape {features_arr.shape}"
        )
    if not np.isfinite(features_arr).all():
        raise ValueError("model_bundle['pool']['features'] contains non-finite values")

    try:
        sales_arr = np.asarray(pool["sales"], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model_bundle['pool']['sales'] must be numeric: {exc}") from exc
    if sales_arr.ndim != 2 or sales_arr.shape != (n_pool, HORIZON):
        raise ValueError(
            f"model_bundle['pool']['sales'] must be a 2D array with shape ({n_pool}, {HORIZON}), "
            f"got shape {sales_arr.shape}"
        )
    if not np.isfinite(sales_arr).all():
        raise ValueError("model_bundle['pool']['sales'] contains non-finite values")

    pool_fnames = pool["feature_names"]
    if not isinstance(pool_fnames, (list, tuple, np.ndarray)):
        raise ValueError("model_bundle['pool']['feature_names'] must be a sequence of feature names")
    expected_sim_names = model_mod.feature_names(encoder, mode=mode)
    if list(pool_fnames) != expected_sim_names or features_arr.shape[1] != len(expected_sim_names):
        raise ValueError(
            "model_bundle['pool']['feature_names'] and pool feature width must match model_bundle['encoder']"
        )

    expected_model_cols = [
        *expected_sim_names,
        *model_mod.MODEL_EXTRA_COLS,
        *(model_mod.holiday_feature_columns() if use_holidays else []),
    ]
    if not isinstance(feature_columns, (list, tuple)) or list(feature_columns) != expected_model_cols:
        raise ValueError(
            "model_bundle['feature_columns'] must match encoded similarity features plus expected extra columns"
        )


def _validate_group_curves(group_curves: object) -> None:
    """Validate partial-pooling group curve table stored in a model bundle."""
    if not isinstance(group_curves, dict) or "__overall__" not in group_curves:
        raise ValueError("model_bundle['group_curves'] must be a dict containing '__overall__'")
    for key, val in group_curves.items():
        if key != "__overall__":
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(part, str) and bool(part.strip()) for part in key)
            ):
                raise ValueError(
                    f"model_bundle['group_curves'] key {key!r} must be '__overall__' or a (season, sub_category) tuple"
                )
        if not isinstance(val, (tuple, list)) or len(val) != 2:
            raise ValueError(
                f"model_bundle['group_curves'][{key!r}] must be a (mean_curve, n_skus) pair"
            )
        curve, n_skus = val
        try:
            curve_arr = np.asarray(curve, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"model_bundle['group_curves'][{key!r}] curve must be numeric: {exc}"
            ) from exc
        if curve_arr.shape != (HORIZON,) or not np.isfinite(curve_arr).all():
            raise ValueError(
                f"model_bundle['group_curves'][{key!r}] curve must be a finite 1D array of length {HORIZON}"
            )
        if isinstance(n_skus, bool) or not isinstance(n_skus, (int, np.integer)) or int(n_skus) < 1:
            raise ValueError(
                f"model_bundle['group_curves'][{key!r}] count must be a positive integer, got {n_skus!r}"
            )


def validate_model_bundle(
    model_bundle: dict,
    mode: str = MODE,
    require_metadata: bool = False,
    expected_cv_strategy: str | None = None,
) -> None:
    """Validate structure and required components of a model.fit_full_model() bundle."""
    _validate_final_mode(mode)
    if not isinstance(model_bundle, dict):
        raise ValueError("model_bundle must be a dictionary returned by model.fit_full_model()")

    required_keys = [
        "models",
        "pool",
        "encoder",
        "conf_threshold",
        "cat_avg",
        "feature_columns",
    ]
    if USE_PARTIAL_POOLING:
        required_keys.append("group_curves")
    missing_keys = [k for k in required_keys if k not in model_bundle]
    if missing_keys:
        raise ValueError(f"model_bundle is missing required keys: {missing_keys}")

    _validate_models(model_bundle["models"])
    encoder = _validate_encoder(model_bundle["encoder"])
    bundle_use_holidays = bool(
        model_bundle.get("use_holidays", model_bundle.get("settings", {}).get("use_holidays", False))
    )
    _validate_pool(
        model_bundle["pool"],
        encoder,
        model_bundle["feature_columns"],
        mode=mode,
        use_holidays=bundle_use_holidays,
    )
    _validate_finite_scalar(model_bundle["conf_threshold"], "model_bundle['conf_threshold']")

    cat_avg = model_bundle["cat_avg"]
    if not isinstance(cat_avg, dict) or "__overall__" not in cat_avg:
        raise ValueError("model_bundle['cat_avg'] must be a dict containing '__overall__'")
    for cat_key, avg_curve in cat_avg.items():
        try:
            avg_arr = np.asarray(avg_curve, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model_bundle['cat_avg'][{cat_key!r}] must be numeric: {exc}") from exc
        if avg_arr.shape != (HORIZON,) or not np.isfinite(avg_arr).all():
            raise ValueError(
                f"model_bundle['cat_avg'][{cat_key!r}] must be a finite 1D array of length {HORIZON}"
            )

    if USE_PARTIAL_POOLING or "group_curves" in model_bundle:
        _validate_group_curves(model_bundle["group_curves"])

    if require_metadata or "run_id" in model_bundle or "settings" in model_bundle:
        validate_artifact_metadata(
            model_bundle,
            "model_bundle",
            expected_mode=mode,
            expected_cv_strategy=expected_cv_strategy,
        )


def validate_new_skus_df(
    new_skus_df: pd.DataFrame,
    expected_skus: int | None = None,
) -> pd.DataFrame:
    """Validate evaluation SKU attribute table before encoding and prediction."""
    if not isinstance(new_skus_df, pd.DataFrame) or new_skus_df.empty:
        raise ValueError("new_skus_df must be a non-empty DataFrame")

    missing_cols = [col for col in REQUIRED_NEW_SKU_ATTRS if col not in new_skus_df.columns]
    if missing_cols:
        raise ValueError(f"new_skus_df is missing required attribute column(s): {missing_cols}")

    work = new_skus_df.copy().reset_index(drop=True)
    sku_series = work["sku_id"].astype(str).str.strip()
    if work["sku_id"].isna().any() or sku_series.isin(["", "nan", "None"]).any():
        raise ValueError("new_skus_df contains empty or missing sku_id values")
    if sku_series.duplicated().any():
        dups = sku_series[sku_series.duplicated()].unique().tolist()[:5]
        raise ValueError(f"new_skus_df contains duplicate sku_id values, e.g. {dups}")
    work["sku_id"] = sku_series

    for col in REQUIRED_CATEGORICAL_ATTRS:
        vals = work[col].astype(str).str.strip()
        if work[col].isna().any() or vals.isin(["", "nan", "None"]).any():
            raise ValueError(f"new_skus_df column {col!r} contains empty or missing values")

    _validate_colour_column(work["colour"], "new_skus_df")

    for col in REQUIRED_NUMERIC_ATTRS:
        nums = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(nums).any() or not np.isfinite(nums).all():
            raise ValueError(f"new_skus_df column {col!r} contains missing or non-finite values")

    if expected_skus is not None and len(work) != expected_skus:
        raise ValueError(
            f"Expected exactly {expected_skus} evaluation SKUs, got {len(work)}"
        )

    return work


def validate_predictions(
    preds_df: pd.DataFrame,
    expected_skus: int | None = None,
) -> pd.DataFrame:
    """Validate final calibrated predictions against submission schema and invariants."""
    if not isinstance(preds_df, pd.DataFrame) or preds_df.empty:
        raise ValueError("Predictions DataFrame must be non-empty")

    missing = [c for c in SUBMISSION_COLUMNS if c not in preds_df.columns]
    if missing:
        raise ValueError(f"Predictions DataFrame is missing required column(s): {missing}")

    out = preds_df[SUBMISSION_COLUMNS].copy()
    out["sku_id"] = out["sku_id"].astype(str).str.strip()
    if out["sku_id"].isin(["", "nan", "None"]).any():
        raise ValueError("Predictions contain empty sku_id values")

    wk = pd.to_numeric(out["week_number"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(wk).any() or not np.isfinite(wk).all() or not np.all(wk == np.round(wk)):
        raise ValueError(f"week_number must contain whole numbers 1..{HORIZON}")
    out["week_number"] = wk.astype(int)
    if not out["week_number"].between(1, HORIZON).all():
        raise ValueError(f"week_number values must be between 1 and {HORIZON}")

    if out.duplicated(["sku_id", "week_number"]).any():
        raise ValueError("Predictions contain duplicate (sku_id, week_number) pairs")

    for col in ("p10", "p50", "p90"):
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(vals).any() or not np.isfinite(vals).all():
            raise ValueError(f"Column {col!r} contains missing or non-finite values")
        if (vals < 0.0).any():
            raise ValueError(f"Column {col!r} contains negative predictions")
        out[col] = vals

    if (out["p10"] > out["p50"]).any() or (out["p50"] > out["p90"]).any():
        raise ValueError("Every prediction row must satisfy 0 <= p10 <= p50 <= p90")

    n_skus = int(out["sku_id"].nunique())
    wk_counts = out.groupby("sku_id")["week_number"].nunique()
    if not (wk_counts == HORIZON).all():
        raise ValueError(f"Every SKU must have exactly {HORIZON} forecast weeks")
    if len(out) != n_skus * HORIZON:
        raise ValueError(
            f"Expected {n_skus * HORIZON} rows ({n_skus} SKUs x {HORIZON} weeks), got {len(out)}"
        )

    if expected_skus is not None:
        expected_rows = expected_skus * HORIZON
        if n_skus != expected_skus or len(out) != expected_rows:
            raise ValueError(
                f"Expected {expected_skus} SKUs and {expected_rows} rows, "
                f"got {n_skus} SKUs and {len(out)} rows"
            )

    return out


def predict_with_details(
    new_skus_df: pd.DataFrame,
    model_bundle: dict,
    calibration_offset: float,
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = None,
    calendar: pd.DataFrame | None = None,
    use_holidays: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate calibrated 8-week national predictions plus diagnostics for new SKUs."""
    submission_df, details_df, _ = _predict_core(
        new_skus_df, model_bundle, calibration_offset, k=k, mode=mode,
        use_confidence_fallback=use_confidence_fallback, expected_skus=expected_skus,
        calendar=calendar, use_holidays=use_holidays,
    )
    return submission_df, details_df


def _predict_core(
    new_skus_df: pd.DataFrame,
    model_bundle: dict,
    calibration_offset: float,
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = None,
    use_pooling: bool = USE_PARTIAL_POOLING,
    pool_k: float = POOL_K,
    calendar: pd.DataFrame | None = None,
    use_holidays: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The one inference path shared by the batch run (predict_with_details) and predict_one():
    (submission_df, details_df, X_new), where X_new is the model feature table (8 rows per SKU,
    columns = model_bundle["feature_columns"])."""
    _validate_final_mode(mode)
    validate_model_bundle(model_bundle, mode=mode, require_metadata=False)
    bundle_use_holidays = bool(
        model_bundle.get("use_holidays", model_bundle.get("settings", {}).get("use_holidays", False))
    )
    requested_use_holidays = (
        bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    )
    if bundle_use_holidays != requested_use_holidays:
        raise ValueError(
            f"Incompatible prediction setting 'use_holidays': bundle requires "
            f"use_holidays={bundle_use_holidays!r}, got use_holidays={requested_use_holidays!r}."
        )
    if "settings" in model_bundle:
        bundle_settings = model_bundle["settings"]
        if int(k) != int(bundle_settings["k"]):
            raise ValueError(
                f"Incompatible prediction setting 'k': bundle requires k={bundle_settings['k']}, got k={k}."
            )
        if bool(use_confidence_fallback) != bool(bundle_settings["use_confidence_fallback"]):
            raise ValueError(
                "Incompatible prediction setting 'use_confidence_fallback': bundle requires "
                f"{bundle_settings['use_confidence_fallback']!r}, got {bool(use_confidence_fallback)!r}."
            )
    q = _validate_calibration_value(calibration_offset)
    skus = validate_new_skus_df(new_skus_df, expected_skus=expected_skus)

    encoder = model_bundle["encoder"]
    pool = model_bundle["pool"]

    target_features, target_sku_ids, _ = model_mod.build_sku_features(
        skus, encoder=encoder, mode=mode
    )
    blends, low_conf_flags, mean_dists, unseen_flags = model_mod.compute_query_blends(
        skus,
        target_features,
        pool["features"],
        pool["sales"],
        pool["sku_ids"],
        encoder,
        float(model_bundle["conf_threshold"]),
        model_bundle["cat_avg"],
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
    )

    if requested_use_holidays and calendar is None:
        resolved_data = data_mod.resolve_data_dir()
        calendar = data_mod.build_new_sku_weeks(
            resolved_data / "new_skus.csv",
            resolved_data / "holiday_calendar.csv",
            verbose=False,
        )

    X_new, _, keys_new = model_mod.build_training_table(
        target_sku_ids,
        target_features,
        blends,
        sales=None,
        sim_feature_names=pool["feature_names"],
        calendar=calendar if requested_use_holidays else None,
        use_holidays=requested_use_holidays,
    )
    if list(X_new.columns) != list(model_bundle["feature_columns"]):
        raise ValueError(
            "Inference feature columns do not match fitted model feature columns; "
            "ensure the fitted historical encoder matches model_bundle."
        )

    group_curves = None
    if use_pooling:
        if "group_curves" not in model_bundle:
            raise ValueError("model_bundle is missing 'group_curves' required when use_pooling=True")
        _validate_group_curves(model_bundle["group_curves"])
        group_curves = model_bundle["group_curves"]

    bands = model_mod.predict_quantile_bands(
        model_bundle["models"],
        X_new,
        X_new["analogue_blend"],
        group_curves=group_curves,
        query_attrs=skus,
        row_sku_ids=keys_new["sku_id"],
        pool_k=pool_k,
    )
    uncalibrated = pd.DataFrame({
        "sku_id": keys_new["sku_id"].to_numpy(),
        "week_number": keys_new["week_number"].to_numpy(dtype=int),
        "p10": bands["p10"].to_numpy(dtype=float),
        "p50": bands["p50"].to_numpy(dtype=float),
        "p90": bands["p90"].to_numpy(dtype=float),
    })

    calibrated = calibrate.apply_calibration(uncalibrated, q)
    submission_df = validate_predictions(calibrated, expected_skus=expected_skus)

    details_df = pd.DataFrame({
        "sku_id": submission_df["sku_id"].to_numpy(),
        "week_number": submission_df["week_number"].to_numpy(dtype=int),
        "p10": submission_df["p10"].to_numpy(dtype=float),
        "p50": submission_df["p50"].to_numpy(dtype=float),
        "p90": submission_df["p90"].to_numpy(dtype=float),
        "uncalibrated_p10": bands["p10"].to_numpy(dtype=float),
        "uncalibrated_p50": bands["p50"].to_numpy(dtype=float),
        "uncalibrated_p90": bands["p90"].to_numpy(dtype=float),
        "analogue_blend": X_new["analogue_blend"].to_numpy(dtype=float),
        "is_low_conf": np.repeat(low_conf_flags, HORIZON),
        "has_unseen": np.repeat(unseen_flags, HORIZON),
        "mean_dist": np.repeat(mean_dists, HORIZON),
        "q": np.full(len(submission_df), q, dtype=float),
    })
    return submission_df, details_df, X_new


def predict_new_skus(
    new_skus_df: pd.DataFrame,
    model_bundle: dict,
    calibration_offset: float,
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = None,
) -> pd.DataFrame:
    """Generate calibrated submission DataFrame [sku_id, week_number, p10, p50, p90]."""
    submission_df, _ = predict_with_details(
        new_skus_df=new_skus_df,
        model_bundle=model_bundle,
        calibration_offset=calibration_offset,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        expected_skus=expected_skus,
    )
    return submission_df


def save_submission(
    preds_df: pd.DataFrame,
    output_path: str | Path = DEFAULT_SUBMISSION_PATH,
    expected_skus: int | None = EXPECTED_EVAL_SKUS,
) -> Path:
    """Validate submission DataFrame and write CSV, creating parent directories if needed."""
    validated = validate_predictions(preds_df, expected_skus=expected_skus)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(out_path, index=False, lineterminator="\n")
    return out_path


def run_prediction_pipeline(
    new_skus_df: pd.DataFrame,
    model_bundle: dict,
    calibration_offset: float,
    output_path: str | Path = DEFAULT_SUBMISSION_PATH,
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = EXPECTED_EVAL_SKUS,
) -> tuple[pd.DataFrame, Path]:
    """Run final-mode inference + calibration and save validated submission CSV."""
    preds_df = predict_new_skus(
        new_skus_df=new_skus_df,
        model_bundle=model_bundle,
        calibration_offset=calibration_offset,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        expected_skus=expected_skus,
    )
    saved_path = save_submission(
        preds_df, output_path=output_path, expected_skus=expected_skus
    )
    return preds_df, saved_path


def predict_from_artifacts(
    new_skus_path: str | Path | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
    output_path: str | Path = DEFAULT_SUBMISSION_PATH,
    k: int = K_NEIGHBOURS,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = EXPECTED_EVAL_SKUS,
) -> tuple[pd.DataFrame, Path]:
    """Load saved artifacts and new_skus.csv, generate calibrated predictions, and write CSV."""
    _validate_final_mode(mode)
    new_skus_df = load_new_skus_table(new_skus_path)
    model_bundle = load_model_bundle(model_path, mode=mode, require_metadata=True)
    calibration_artifact = load_calibration_artifact(
        calibration_path, mode=mode, require_metadata=True
    )
    validate_artifact_pair(
        model_bundle,
        calibration_artifact,
        mode=mode,
        k=k,
        use_confidence_fallback=use_confidence_fallback,
    )
    calibration_q = _extract_calibration_q(calibration_artifact, str(calibration_path))
    return run_prediction_pipeline(
        new_skus_df=new_skus_df,
        model_bundle=model_bundle,
        calibration_offset=calibration_q,
        output_path=output_path,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        expected_skus=expected_skus,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for artifact-based final-mode batch prediction."""
    parser = argparse.ArgumentParser(
        description="Generate calibrated R4 submission predictions from fitted model and calibration artifacts."
    )
    parser.add_argument("--new-skus", default=None, help="Path to new_skus.csv.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to model_bundle.joblib.")
    parser.add_argument(
        "--calibration", default=str(DEFAULT_CALIBRATION_PATH), help="Path to calibration.json."
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_SUBMISSION_PATH), help="Output submission CSV path."
    )
    parser.add_argument(
        "--expected-skus",
        type=int,
        default=EXPECTED_EVAL_SKUS,
        help=f"Expected number of evaluation SKUs (default: {EXPECTED_EVAL_SKUS}).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help=f"Forecasting mode (default: config.MODE={MODE!r}; only 'final' is permitted).",
    )
    args = parser.parse_args(argv)
    selected_mode = MODE if args.mode is None else args.mode

    try:
        preds_df, out_path = predict_from_artifacts(
            new_skus_path=args.new_skus,
            model_path=args.model,
            calibration_path=args.calibration,
            output_path=args.output,
            mode=selected_mode,
            expected_skus=args.expected_skus,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved {len(preds_df)} predictions for {preds_df['sku_id'].nunique()} SKUs to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# v2 (CONTRACTS.md section 9.3). Owner: C. predict_one() forecasts one product with
# the frozen artifacts through the same _predict_core() the batch run uses, so its
# weeks and buy match submission/R4_predictions.csv and buy.csv for the 150 new SKUs.
# The private _fallback_* helpers stand in for catalog/holiday_effects only if those
# modules can't be imported.
# ---------------------------------------------------------------------------
PRODUCT_REQUIRED_KEYS = (
    "category", "sub_category", "colour", "material", "price_inr", "price_band",
    "brand_tier", "launch_date", "marketing_spend_flag",
)
LAUNCH_DATE_REQUIRED = "launch_date is required to forecast: pick a launch Monday"
CALENDAR_NOT_LOADED = "Holiday calendar not loaded; holiday effects not shown"
N_DRIVERS = 5
# Average holiday lifts from holiday_effects, loaded on first use and kept for the process:
# "overall" -> {flag: lift} and "labels" -> {flag: plain label} from lift_table(); "by_sub" ->
# {flag: {sub_category: lift}} from lift_by_subcategory(flag), filled one flag at a time.
_LIFT_CACHE: dict[str, dict] = {}
_BUNDLE_CACHE: dict[str, object] = {}  # empty until the first predict_one() call


def _frozen_artifacts() -> dict:
    """Load and cross-check the frozen artifacts on first use, as write_buy_explanations.py
    does for buy.csv: model bundle, calibration q and buy ratios. Cached; read only.
    Importing predict.py never loads them."""
    if not _BUNDLE_CACHE:
        bundle = load_model_bundle(DEFAULT_MODEL_PATH)
        calibration = load_calibration_artifact(DEFAULT_CALIBRATION_PATH)
        buy_ratios = load_buy_ratios(DEFAULT_BUY_RATIOS_PATH)
        validate_artifact_set(bundle, calibration, buy_ratios)
        q = load_calibration_offset(DEFAULT_CALIBRATION_PATH)
        _BUNDLE_CACHE.update(bundle=bundle, q=q, buy_ratios=buy_ratios)
    return _BUNDLE_CACHE


def _frozen_bundle() -> dict:
    """The cached frozen model bundle (loaded on first use)."""
    return _frozen_artifacts()["bundle"]


def _fallback_validate(product: dict) -> tuple[dict, list[str]]:
    """Stand-in for catalog.validate_product, used only if catalog.py can't be imported."""
    data_mod.resolve_data_dir()  # same FileNotFoundError as catalog when there is no data folder
    missing = [
        key for key in PRODUCT_REQUIRED_KEYS
        if key not in product or product[key] is None or str(product[key]).strip() == ""
    ]
    if missing:
        raise ValueError(f"Product is missing required key(s): {missing}")
    clean = dict(product)
    if not str(clean.get("sku_id") or "").strip():
        clean["sku_id"] = "NEW-0001"
    clean["launch_month"] = int(pd.Timestamp(clean["launch_date"]).month)
    return clean, []


def _fallback_week_flags(week_start) -> dict:
    """Stand-in for holiday_effects.week_flags, used only if holiday_effects.py can't be imported."""
    cal = pd.read_csv(data_mod.resolve_data_dir() / "holiday_calendar.csv")
    row = cal[pd.to_datetime(cal["week_start"]) == pd.Timestamp(week_start)]
    flag_cols = [c for c in cal.columns if c.endswith("_flag") or c == "has_national_holiday"]
    if row.empty:
        return {"flags": {c: 0 for c in flag_cols}, "holidays": []}
    row = row.iloc[0]
    names = row.get("holidays_in_week")
    holidays = [] if pd.isna(names) else [n.strip() for n in str(names).split(";") if n.strip()]
    return {"flags": {c: int(row[c]) for c in flag_cols}, "holidays": holidays}


def _window_has_festive_week(starts) -> bool:
    """True if any of the launch weeks is a Diwali or festive-sale week in holiday_calendar.csv."""
    cal = pd.read_csv(data_mod.resolve_data_dir() / "holiday_calendar.csv")
    in_window = cal[pd.to_datetime(cal["week_start"]).isin(pd.to_datetime(list(starts)))]
    flags = [c for c in ("diwali_week_flag", "festive_sale_flag") if c in in_window.columns]
    return bool(flags) and bool((in_window[flags].fillna(0).astype(int) == 1).any(axis=None))


def _model_row(clean: dict) -> pd.DataFrame:
    """One-row new-SKU table in the batch layout, cleaned exactly as data.load_new_skus() does."""
    row = pd.DataFrame([{col: clean[col] for col in REQUIRED_NEW_SKU_ATTRS}])
    row, _, _ = data_mod._clean_attributes(row)
    return row


def _buy(p50_total: float, is_low_conf: bool, buy_ratios: dict) -> dict:
    """Buy rule of buy.csv (write_buy_explanations.build_tables): the low-confidence ratio for
    low-confidence SKUs, else the global ratio, times the 8-week P50 total, rounded."""
    ref = buy_ratios["reference"]
    ratio = float(ref["low_conf_quantile"] if is_low_conf else ref["global_quantile"])
    return {"qty": int(np.round(ratio * p50_total)), "ratio": ratio, "low_conf": bool(is_low_conf)}


def _finite_lifts(keys, lifts) -> dict[str, float]:
    """{key: lift} for the finite lifts only."""
    out = {}
    for key, lift in zip(keys, lifts):
        val = pd.to_numeric(lift, errors="coerce")
        if pd.notna(val) and np.isfinite(val):
            out[str(key)] = float(val)
    return out


def _flag_lift(flag: str, sub_category: str) -> float | None:
    """Average lift for one holiday flag: this sub-category's lift from
    holiday_effects.lift_by_subcategory() if present and finite, else the overall lift from
    holiday_effects.lift_table(); None if neither exists. Raises if holiday_effects fails."""
    import holiday_effects

    if "overall" not in _LIFT_CACHE:
        table = holiday_effects.lift_table()
        labels = table["label"] if "label" in table.columns else [None] * len(table)
        _LIFT_CACHE["labels"] = {
            str(flag): str(label).strip()
            for flag, label in zip(table["flag"], labels)
            if label is not None and pd.notna(label) and str(label).strip()
        }
        _LIFT_CACHE["overall"] = _finite_lifts(table["flag"], table["lift"])
        _LIFT_CACHE["by_sub"] = {}
    by_sub = _LIFT_CACHE["by_sub"]
    if flag not in by_sub:
        sub_df = holiday_effects.lift_by_subcategory(flag)
        by_sub[flag] = _finite_lifts(sub_df["sub_category"], sub_df["lift"])
    lift = by_sub[flag].get(str(sub_category).strip().lower())
    return lift if lift is not None else _LIFT_CACHE["overall"].get(flag)


def _holiday_effect(p50: float, flags: dict, sub_category: str) -> tuple[float, list[str]]:
    """Explanatory holiday uplift for one week and the flags behind it.

    Units: P50 x (lift - 1) for the largest average lift among the week's switched-on flags
    (lifts are not multiplied), rounded to 0.1 and never below 0. Labels: lift_table()'s
    plain label of every switched-on flag whose lift is above 1, in flag order. (0.0, []) for a
    week with no switched-on flag or when the lifts are unavailable. Not added to P10/P50/P90.
    """
    on = [flag for flag, value in (flags or {}).items() if int(value or 0) == 1]
    if not on:
        return 0.0, []
    try:
        lifts = {flag: _flag_lift(flag, sub_category) for flag in on}
    except Exception:  # holiday_effects missing or failing (no pack, bad calendar): no effect shown
        return 0.0, []
    lifts = {flag: lift for flag, lift in lifts.items() if lift is not None}
    if not lifts:
        return 0.0, []
    units = round(p50 * max(max(lifts.values()) - 1.0, 0.0), 1)
    if units <= 0.0:
        return units, []
    names = _LIFT_CACHE.get("labels", {})
    return units, [names[flag] for flag, lift in lifts.items() if lift > 1.0 and flag in names]


def _holiday_units(p50: float, flags: dict, sub_category: str) -> float:
    """Units part of _holiday_effect()."""
    return _holiday_effect(p50, flags, sub_category)[0]


def _week_holiday_names(names: list, labels: list[str]) -> list[str]:
    """The calendar's names first, in order, then each flag label not already represented
    (case-insensitive, also when a name contains the label, e.g. "Diwali"); no duplicates.
    "National holiday" is never added when the calendar already named the week: that name is
    the national holiday."""
    out = [str(n) for n in names]
    has_calendar_name = bool(out)
    for label in labels:
        if has_calendar_name and label.strip().lower() == "national holiday":
            continue
        if not any(label.lower() in name.lower() for name in out):
            out.append(label)
    return out


def _drivers(bundle: dict, feature_rows: pd.DataFrame) -> list[dict]:
    """Top 5 drivers from explain.driver_units() as {feature, label, units} dicts; [] if explain
    can't be imported or fails (CONTRACTS.md 9.3 allows it; explain_text fills in reasons)."""
    try:
        import explain

        out = explain.driver_units(bundle, feature_rows)
        return [
            {"feature": str(r.feature), "label": str(r.label), "units": float(r.units)}
            for r in out.head(N_DRIVERS).itertuples(index=False)
        ]
    except Exception:
        return []


def predict_one(product: dict, use_holidays: bool | None = None) -> dict:
    """Forecast one new product: 8 weekly P10/P50/P90 rows, totals, buy, look-alikes,
    confidence, drivers and warnings."""
    if use_holidays is None:
        from config import USE_HOLIDAY_FEATURES

        use_holidays = USE_HOLIDAY_FEATURES
    use_holidays = bool(use_holidays)

    try:
        from catalog import validate_product
    except ImportError:
        validate_product = _fallback_validate
    try:
        from holiday_effects import week_flags
    except ImportError:
        week_flags = _fallback_week_flags
    import similarity
    import uncertainty

    clean, warnings = validate_product(product)
    clean, warnings = dict(clean), list(warnings)
    if not str(clean.get("launch_date") or "").strip():
        raise ValueError(LAUNCH_DATE_REQUIRED)

    # The frozen model through the batch inference path (one row = that SKU's batch numbers).
    artifacts = _frozen_artifacts()
    bundle = artifacts["bundle"]
    settings = bundle["settings"]
    one_calendar = None
    if use_holidays:
        resolved_data = data_mod.resolve_data_dir()
        cal_tbl = data_mod.load_holiday_calendar(resolved_data / "holiday_calendar.csv")
        sku_dates = pd.DataFrame(
            [{"sku_id": clean["sku_id"], "launch_date": pd.Timestamp(clean["launch_date"])}]
        )
        one_calendar, _ = data_mod._attach_calendar(sku_dates, cal_tbl)
    preds, details, feature_rows = _predict_core(
        _model_row(clean), bundle, artifacts["q"],
        k=settings["k"], use_confidence_fallback=settings["use_confidence_fallback"],
        calendar=one_calendar, use_holidays=use_holidays,
    )
    preds = preds.sort_values("week_number").reset_index(drop=True)

    starts = pd.date_range(clean["launch_date"], periods=HORIZON, freq="7D").strftime("%Y-%m-%d")
    weeks = []
    for i, (start, row) in enumerate(zip(starts, preds.itertuples(index=False)), start=1):
        flags = week_flags(start)
        p50 = float(row.p50)
        units, labels = _holiday_effect(p50, flags.get("flags", {}), clean["sub_category"])
        weeks.append({
            "week": i, "week_start": start,
            "p10": float(row.p10), "p50": p50, "p90": float(row.p90),
            # Calendar names, then the plain label of any flag that lifted this week.
            "holidays": _week_holiday_names(flags["holidays"], labels),
            "holiday_units": units,
        })
    if not any(w["holidays"] for w in weeks) and _window_has_festive_week(starts):
        warnings.append(CALENDAR_NOT_LOADED)
    total = {q: float(preds[q].sum()) for q in ("p10", "p50", "p90")}

    first = details.iloc[0]
    is_low_conf = bool(first["is_low_conf"])
    # CONTRACTS.md 9.5: the prediction dict score_one() receives, from predict_with_details().
    prediction = {
        "weeks": weeks, "total": total, "is_low_conf": is_low_conf,
        "has_unseen": bool(first["has_unseen"]), "mean_dist": float(first["mean_dist"]),
    }
    drivers = _drivers(bundle, feature_rows)
    return {
        "product": clean,
        "weeks": weeks,
        "total": total,
        "buy": _buy(total["p50"], is_low_conf, artifacts["buy_ratios"]),
        "neighbours": similarity.neighbours_for(clean, bundle),
        "confidence": uncertainty.score_one(clean, prediction, bundle),
        "drivers": drivers,
        "warnings": warnings,
        "holiday_source": "average lift",
    }
