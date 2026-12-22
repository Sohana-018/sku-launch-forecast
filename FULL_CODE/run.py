"""One-command final-mode orchestration pipeline for RT-04 New Product Demand Forecasting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import joblib
import numpy as np
import pandas as pd

import calibrate
import compare_models
import config as config_mod
from config import (
    ALPHA,
    CONF_PERCENTILE,
    CV_FOLDS,
    CV_STRATEGY,
    CO,
    CU,
    HORIZON,
    K_NEIGHBOURS,
    MODE,
    TARGET_COVERAGE,
    TRAIN_CUTOFF,
    TRAIN_CUTOFFS,
)
import data as data_mod
import model as model_mod
import predict as predict_mod
import uncertainty as uncertainty_mod
import validate_submission as validate_sub_mod

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DATA_FILES = data_mod.REQUIRED_DATA_FILES  # kept for callers and tests
DEFAULT_EVALUATE_SCRIPT = validate_sub_mod.EVALUATE_SCRIPT
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "artifacts" / "input_manifest.json"


class OfficialCheckError(RuntimeError):
    """Raised when the official organiser evaluator rejects a submission."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = int(returncode)


def generate_run_id() -> str:
    """Generate a unique identifier for a single end-to-end pipeline execution."""
    return str(uuid.uuid4())


def _validate_final_mode(mode: str) -> None:
    """Enforce final mode and disallow silent baseline fallback."""
    if mode != "final":
        raise ValueError(
            f"run.py requires mode='final', got {mode!r}; baseline mode is not permitted."
        )


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Locate the competition data directory: data_dir, R4_DATA, data/, then pack/data/.

    Delegates to data.resolve_data_dir() so every module shares one lookup.
    """
    return data_mod.resolve_data_dir(data_dir)


def resolve_data_paths(data_dir: str | Path | None = None) -> dict[str, Path]:
    """Resolve explicit input CSV paths inside the selected competition data directory."""
    base = resolve_data_dir(data_dir)
    return {
        "data_dir": base,
        "sku_attributes_history": base / "sku_attributes_history.csv",
        "weekly_sales_history": base / "weekly_sales_history.csv",
        "holiday_calendar": base / "holiday_calendar.csv",
        "new_skus": base / "new_skus.csv",
    }


def load_raw_history_attrs(attrs_path: str | Path) -> pd.DataFrame:
    """Load the full unfiltered historical SKU attribute table (including pre-2023-07-03 SKUs and launch_date)."""
    path = Path(attrs_path)
    if not path.is_file():
        raise FileNotFoundError(f"Required historical attributes file not found: {path}")

    try:
        raw = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Malformed sku_attributes_history.csv at {path}: {exc}") from exc

    if raw.empty:
        raise ValueError(f"sku_attributes_history.csv at {path} contains no rows")

    required_cols = [*data_mod.ATTR_COLS, "launch_date"]
    missing = [col for col in required_cols if col not in raw.columns]
    if missing:
        raise ValueError(
            f"sku_attributes_history.csv at {path} is missing required column(s): {missing}"
        )

    out = raw.copy()
    sku_series = out["sku_id"].astype(str).str.strip()
    if out["sku_id"].isna().any() or sku_series.isin(["", "nan", "None"]).any():
        raise ValueError(f"sku_attributes_history.csv at {path} contains blank or missing sku_id values")
    if sku_series.duplicated().any():
        dups = sku_series[sku_series.duplicated()].unique().tolist()[:5]
        raise ValueError(
            f"sku_attributes_history.csv at {path} contains duplicate sku_id values, e.g. {dups}"
        )
    out["sku_id"] = sku_series
    return out


def save_calibration_report(report: dict, output_path: str | Path) -> Path:
    """Validate provenance metadata and serialize calibration_report() output to JSON."""
    predict_mod.validate_artifact_metadata(report, "calibration artifact")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    out.write_text(serialized + "\n", encoding="utf-8")
    return out


def save_model_bundle(
    model_bundle: dict,
    output_path: str | Path,
    mode: str = MODE,
) -> Path:
    """Validate bundle structure/provenance metadata and serialize to joblib for predict.py."""
    _validate_final_mode(mode)
    predict_mod.validate_model_bundle(model_bundle, mode=mode, require_metadata=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, out)
    return out


def save_buy_ratios(artifact: dict, output_path: str | Path) -> Path:
    """Validate and serialize the OOF buy-ratio artifact to joblib (Playbook 2.5 handoff to decision.py)."""
    return predict_mod.save_buy_ratios(artifact, output_path)


def _repo_relative(path: str | Path) -> str:
    """Path relative to the repo root with forward slashes, so artifacts carry no local paths."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved, ROOT)).as_posix()
        except ValueError:  # different drive on Windows: keep only the file name
            return resolved.name


def _national_dev_actuals(dev_truth_path: str | Path) -> pd.DataFrame:
    """Sum dev_truth.csv cluster rows to national weekly actuals per (sku_id, week_number)."""
    path = Path(dev_truth_path)
    if not path.is_file():
        raise FileNotFoundError(f"dev_truth.csv not found: {path}")
    raw = pd.read_csv(path, dtype={"sku_id": str})
    missing = [c for c in ("sku_id", "week_number", "actual_units") if c not in raw.columns]
    if missing:
        raise ValueError(f"dev_truth.csv at {path} is missing column(s): {missing}")
    raw["sku_id"] = raw["sku_id"].astype(str).str.strip()
    units = pd.to_numeric(raw["actual_units"], errors="coerce")
    if units.isna().any() or (units < 0).any():
        raise ValueError(f"dev_truth.csv at {path} has missing or negative actual_units")
    raw["actual_units"] = units.astype(float)
    national = raw.groupby(["sku_id", "week_number"], as_index=False)["actual_units"].sum()
    counts = national.groupby("sku_id")["week_number"].apply(lambda w: sorted(int(x) for x in w))
    bad = [sku for sku, weeks in counts.items() if weeks != list(range(1, HORIZON + 1))]
    if bad:
        raise ValueError(f"dev_truth.csv SKUs without exactly weeks 1..{HORIZON}: {bad[:5]}")
    return national


def _buy_rule_outcome(actual_total: np.ndarray, buy: np.ndarray) -> dict:
    """Service level and Playbook stockout/overstock cost of a per-SKU buy quantity."""
    short = np.clip(actual_total - buy, 0.0, None)
    over = np.clip(buy - actual_total, 0.0, None)
    return {
        "total_buy": float(buy.sum()),
        "share_actual_le_buy": float(np.mean(actual_total <= buy)),
        "stockout_units": float(short.sum()),
        "overstock_units": float(over.sum()),
        "cost_inr": float(CU * short.sum() + CO * over.sum()),
    }


def run_dev_holdout(
    paths: dict[str, Path],
    raw_history_attrs: pd.DataFrame,
    eligible_attrs: pd.DataFrame,
    eligible_curves: pd.DataFrame,
    dev_truth_path: str | Path | None = None,
    train_cutoff: str = TRAIN_CUTOFF,
    n_splits: int = CV_FOLDS,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    target_coverage: float = TARGET_COVERAGE,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    dev_preds_path: str | Path | None = None,
    cohort_start: str | None = None,
    cohort_end: str | None = None,
    details_out: list[pd.DataFrame] | None = None,
    target_transform: str | None = None,
    volume_weighted: bool | None = None,
    cv_strategy: str | None = None,
    use_holidays: bool | None = None,
    max_depth: int | None = None,
    n_estimators: int | None = None,
) -> dict:
    """Honest before/after comparison on a future launch cohort the model never saw.

    Trains on eligible SKUs launched before ``train_cutoff`` (and not in the cohort), fits q
    on their OOF rows, predicts the target cohort and scores uncalibrated vs calibrated bands.
    It is a diagnostic only: it never touches the submission artifacts.
    """
    _validate_final_mode(mode)
    cutoff = pd.Timestamp(train_cutoff)
    launch = pd.to_datetime(raw_history_attrs["launch_date"], errors="coerce")
    if launch.isna().any():
        raise ValueError("sku_attributes_history.csv has unparseable launch_date values")

    if cohort_start is None and cohort_end is None:
        truth_path = Path(dev_truth_path) if dev_truth_path is not None else paths["data_dir"] / "dev_truth.csv"
        dev_actuals = _national_dev_actuals(truth_path)
        dev_ids = set(dev_actuals["sku_id"].unique())
        dev_truth_scope = _repo_relative(truth_path)
    else:
        start_ts = pd.Timestamp(cohort_start) if cohort_start is not None else cutoff
        cohort_mask = launch >= start_ts
        if cohort_end is not None:
            cohort_mask = cohort_mask & (launch < pd.Timestamp(cohort_end))
        dev_ids = set(raw_history_attrs.loc[cohort_mask.to_numpy(), "sku_id"].astype(str).str.strip())
        if not dev_ids:
            raise ValueError(f"No SKUs found for rolling cohort {cohort_start}..{cohort_end}")
        cohort_curves = eligible_curves[
            eligible_curves["sku_id"].astype(str).str.strip().isin(dev_ids)
        ].copy()
        dev_actuals = (
            cohort_curves[["sku_id", "week_number", "national_units"]]
            .rename(columns={"national_units": "actual_units"})
            .reset_index(drop=True)
        )
        missing_curves = sorted(dev_ids - set(dev_actuals["sku_id"].unique()))
        if missing_curves:
            raise ValueError(f"Rolling cohort SKUs missing complete curves: {missing_curves[:5]}")
        dev_truth_scope = f"cohort:{cohort_start or str(cutoff.date())}..{cohort_end or 'onward'}"

    missing_attrs = sorted(dev_ids - set(raw_history_attrs["sku_id"]))
    if missing_attrs:
        raise ValueError(f"dev_truth SKUs missing from sku_attributes_history.csv: {missing_attrs[:5]}")

    known_before = raw_history_attrs[
        (launch < cutoff).to_numpy() & ~raw_history_attrs["sku_id"].isin(dev_ids).to_numpy()
    ]
    allowed_ids = set(known_before["sku_id"])

    elig_ids = eligible_attrs["sku_id"].astype(str).str.strip()
    train_attrs = eligible_attrs[elig_ids.isin(allowed_ids)].reset_index(drop=True)
    curve_ids = eligible_curves["sku_id"].astype(str).str.strip()
    train_curves = eligible_curves[curve_ids.isin(allowed_ids)].reset_index(drop=True)
    if train_attrs.empty:
        raise ValueError("No eligible training SKUs remain for the dev holdout")

    use_hol = bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    oof_dev = model_mod.oof_predictions(
        train_attrs,
        train_curves,
        n_splits=n_splits,
        k=k,
        percentile=percentile,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        target_transform=target_transform,
        volume_weighted=volume_weighted,
        cv_strategy=cv_strategy,
        use_holidays=use_hol,
        max_depth=max_depth,
        n_estimators=n_estimators,
    )
    bundle = model_mod.fit_full_model(
        train_attrs,
        train_curves,
        full_history_attrs=known_before.reset_index(drop=True),
        k=k,
        percentile=percentile,
        mode=mode,
        target_transform=target_transform,
        volume_weighted=volume_weighted,
        use_holidays=use_hol,
        max_depth=max_depth,
        n_estimators=n_estimators,
    )
    q = calibrate.fit_offset(oof_dev, target_coverage=target_coverage)

    dev_skus = raw_history_attrs[raw_history_attrs["sku_id"].isin(dev_ids)][
        predict_mod.REQUIRED_NEW_SKU_ATTRS
    ].reset_index(drop=True)
    dev_calendar = None
    if use_hol:
        dev_calendar = eligible_curves[
            eligible_curves["sku_id"].astype(str).str.strip().isin(dev_ids)
        ].copy()
    _, details = predict_mod.predict_with_details(
        dev_skus,
        bundle,
        q,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        calendar=dev_calendar,
        use_holidays=use_hol,
    )
    if dev_preds_path is not None:
        preds_out = Path(dev_preds_path)
        preds_out.parent.mkdir(parents=True, exist_ok=True)
        details[
            ["sku_id", "week_number", "p10", "p50", "p90", "is_low_conf"]
        ].to_csv(preds_out, index=False, lineterminator="\n")
    holdout_df = details[["sku_id", "week_number"]].copy()
    holdout_df["p10"] = details["uncalibrated_p10"].to_numpy(dtype=float)
    holdout_df["p50"] = details["uncalibrated_p50"].to_numpy(dtype=float)
    holdout_df["p90"] = details["uncalibrated_p90"].to_numpy(dtype=float)
    holdout_df = holdout_df.merge(
        dev_actuals, on=["sku_id", "week_number"], how="left", validate="one_to_one"
    )
    if holdout_df["actual_units"].isna().any():
        raise ValueError("dev holdout predictions could not be matched to dev_truth actuals")
    if details_out is not None:
        details_out.append(
            details.merge(dev_actuals, on=["sku_id", "week_number"], how="left", validate="one_to_one")
        )

    report = calibrate.calibration_report(
        oof_dev,
        target_coverage=target_coverage,
        alpha=ALPHA,
        holdout_df=holdout_df,
    )

    # Buy-ratio rule on the same holdout: buy = training OOF 5/7 ratio quantile x predicted 8-week total.
    train_ratio = calibrate.buy_ratio_report(oof_dev)
    totals = holdout_df.groupby("sku_id", sort=True).agg(
        actual_total=("actual_units", "sum"), predicted_total=("p50", "sum")
    )
    actual_total = totals["actual_total"].to_numpy(dtype=float)
    pred_total = totals["predicted_total"].to_numpy(dtype=float)
    ratio_buy = train_ratio["buy_ratio_quantile"] * pred_total

    return {
        "scope": "dev_holdout_trained_before_cutoff",
        "train_cutoff": str(cutoff.date()),
        "dev_truth_path": dev_truth_scope,
        "n_train_skus": int(train_attrs["sku_id"].nunique()),
        "n_dev_skus": int(len(dev_ids)),
        "q": report["q"],
        "train_oof_before": report["before"],
        "train_oof_after_in_sample": report["after"],
        "holdout_before": report["holdout_before"],
        "holdout_after": report["holdout_after"],
        "buy_ratio": {
            "train_rank_k": train_ratio["rank_k"],
            "train_quantile": train_ratio["buy_ratio_quantile"],
            "ratio_rule": _buy_rule_outcome(actual_total, ratio_buy),
            "p50_rule": _buy_rule_outcome(actual_total, pred_total),
        },
    }


def save_dev_holdout_report(report: dict, output_path: str | Path) -> Path:
    """Serialize the dev holdout comparison to strict JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def _per_sku_origin_rows(
    origin_label: str,
    cutoff: str,
    weekly_df: pd.DataFrame,
    raw_history_attrs: pd.DataFrame,
    baseline_curves: pd.DataFrame,
    target_coverage: float,
) -> list[dict]:
    """Build per-SKU rows (calibrated, uncalibrated, baseline, scores) for one origin."""
    from baseline import baseline as baseline_mod

    launch = pd.to_datetime(raw_history_attrs["launch_date"], errors="coerce")
    cutoff_ts = pd.Timestamp(cutoff)
    dev_ids = set(weekly_df["sku_id"].astype(str).str.strip().unique())
    train_base_attrs = raw_history_attrs[
        (launch < cutoff_ts).to_numpy() & ~raw_history_attrs["sku_id"].isin(dev_ids).to_numpy()
    ].copy()
    train_base_curves = baseline_curves[
        baseline_curves["sku_id"].isin(set(train_base_attrs["sku_id"]))
    ].copy()
    target_base_attrs = raw_history_attrs[raw_history_attrs["sku_id"].isin(dev_ids)].copy()
    base_pred = baseline_mod.fit_predict(train_base_attrs, train_base_curves, target_base_attrs)
    base_all_df = base_pred.merge(
        weekly_df[["sku_id", "week_number", "actual_units"]],
        on=["sku_id", "week_number"],
        how="left",
        validate="one_to_one",
    )
    baseline_agg = calibrate.interval_metrics(
        base_all_df, target_coverage=target_coverage, alpha=ALPHA
    )

    launch_map = (
        raw_history_attrs.drop_duplicates("sku_id")
        .set_index("sku_id")["launch_date"]
        .astype(str)
        .to_dict()
    )
    rows: list[dict] = []
    for sku_id, sku_w in weekly_df.sort_values(["sku_id", "week_number"]).groupby("sku_id", sort=True):
        sku_b = base_pred[base_pred["sku_id"] == sku_id].sort_values("week_number")
        sku_b = sku_b.merge(
            sku_w[["week_number", "actual_units"]],
            on="week_number",
            how="left",
            validate="one_to_one",
        )
        cal_df = pd.DataFrame(
            {
                "p10": sku_w["p10"].to_numpy(dtype=float),
                "p50": sku_w["p50"].to_numpy(dtype=float),
                "p90": sku_w["p90"].to_numpy(dtype=float),
                "actual_units": sku_w["actual_units"].to_numpy(dtype=float),
            }
        )
        base_df = pd.DataFrame(
            {
                "p10": sku_b["p10"].to_numpy(dtype=float),
                "p50": sku_b["p50"].to_numpy(dtype=float),
                "p90": sku_b["p90"].to_numpy(dtype=float),
                "actual_units": sku_b["actual_units"].to_numpy(dtype=float),
            }
        )
        cal_metrics = calibrate.interval_metrics(cal_df, target_coverage=target_coverage, alpha=ALPHA)
        base_metrics = calibrate.interval_metrics(base_df, target_coverage=target_coverage, alpha=ALPHA)

        y = sku_w["actual_units"].to_numpy(dtype=float)
        cal_is = float(
            np.mean(
                calibrate._interval_score_array(
                    sku_w["p10"].to_numpy(dtype=float),
                    sku_w["p90"].to_numpy(dtype=float),
                    y,
                    alpha=ALPHA,
                )
            )
        )
        uncal_is = float(
            np.mean(
                calibrate._interval_score_array(
                    sku_w["uncalibrated_p10"].to_numpy(dtype=float),
                    sku_w["uncalibrated_p90"].to_numpy(dtype=float),
                    y,
                    alpha=ALPHA,
                )
            )
        )
        rows.append(
            {
                "origin": origin_label,
                "train_cutoff": str(cutoff),
                "sku_id": str(sku_id),
                "launch_date": launch_map.get(str(sku_id), ""),
                "p10": float(sku_w["p10"].sum()),
                "p50": float(sku_w["p50"].sum()),
                "p90": float(sku_w["p90"].sum()),
                "uncal_p10": float(sku_w["uncalibrated_p10"].sum()),
                "uncal_p50": float(sku_w["uncalibrated_p50"].sum()),
                "uncal_p90": float(sku_w["uncalibrated_p90"].sum()),
                "actual": float(y.sum()),
                "primary_score": float(cal_metrics["primary_score"]),
                "interval_score": cal_is,
                "uncal_interval_score": uncal_is,
                "baseline_p10": float(sku_b["p10"].sum()),
                "baseline_p50": float(sku_b["p50"].sum()),
                "baseline_p90": float(sku_b["p90"].sum()),
                "baseline_primary_score": float(base_metrics["primary_score"]),
            }
        )
    return rows, baseline_agg


def run_rolling_origins(
    paths: dict[str, Path],
    raw_history_attrs: pd.DataFrame,
    eligible_attrs: pd.DataFrame,
    eligible_curves: pd.DataFrame,
    cutoffs: tuple[str, ...] | list[str] = TRAIN_CUTOFFS,
    output_dir: str | Path | None = None,
    **kwargs,
) -> dict[str, dict]:
    """Evaluate all rolling origins on disjoint future cohorts and persist per-SKU predictions."""
    from baseline import baseline as baseline_mod

    sales_df = pd.read_csv(paths["weekly_sales_history"])
    base_curves = baseline_mod.launch_curves(raw_history_attrs, sales_df)
    target_cov = float(kwargs.get("target_coverage", TARGET_COVERAGE))

    call_kwargs = dict(kwargs)
    call_kwargs.pop("train_cutoff", None)
    call_kwargs.pop("cohort_start", None)
    call_kwargs.pop("cohort_end", None)
    call_kwargs.pop("details_out", None)

    reports: dict[str, dict] = {}
    json_payload: dict[str, dict] = {}
    csv_rows: list[dict] = []

    cutoff_list = [str(c) for c in cutoffs]
    has_dev_truth = (paths["data_dir"] / "dev_truth.csv").is_file() or (
        call_kwargs.get("dev_truth_path") is not None
    )

    for idx, cutoff in enumerate(cutoff_list):
        origin_label = f"O{idx + 1}"
        next_cutoff = cutoff_list[idx + 1] if idx + 1 < len(cutoff_list) else None
        weekly_capture: list[pd.DataFrame] = []
        if idx == 0 and has_dev_truth:
            report = run_dev_holdout(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                train_cutoff=cutoff,
                details_out=weekly_capture,
                **call_kwargs,
            )
            c_start, c_end = cutoff, next_cutoff
        else:
            report = run_dev_holdout(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                train_cutoff=cutoff,
                cohort_start=cutoff,
                cohort_end=next_cutoff,
                details_out=weekly_capture,
                **call_kwargs,
            )
            c_start, c_end = cutoff, next_cutoff

        origin_rows, baseline_agg = _per_sku_origin_rows(
            origin_label=origin_label,
            cutoff=cutoff,
            weekly_df=weekly_capture[0],
            raw_history_attrs=raw_history_attrs,
            baseline_curves=base_curves,
            target_coverage=target_cov,
        )
        sku_actual = weekly_capture[0].groupby("sku_id")["actual_units"].sum()
        q75 = float(sku_actual.quantile(0.75))
        top_skus = set(sku_actual[sku_actual >= q75].index)
        top_weekly = weekly_capture[0][weekly_capture[0]["sku_id"].isin(top_skus)]
        top_quartile_wape = float(
            calibrate.interval_metrics(top_weekly, target_coverage=target_cov, alpha=ALPHA)["wape"]
        )

        reports[cutoff] = report
        json_payload[cutoff] = {
            **report,
            "origin": origin_label,
            "cohort_start": c_start,
            "cohort_end": c_end,
            "baseline_holdout": baseline_agg,
            "top_quartile_wape": round(top_quartile_wape, 6),
        }
        csv_rows.extend(origin_rows)

    out_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(
        out_dir / "dev_holdout_by_origin.csv", index=False, lineterminator="\n"
    )
    (out_dir / "dev_holdout_by_origin.json").write_text(
        json.dumps(json_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return reports


def save_dev_holdout_report(report: dict, output_path: str | Path) -> Path:
    """Serialize the dev holdout comparison to strict JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def resolve_evaluate_script(
    evaluate_script: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> Path:
    """Resolve official evaluator path, checking sibling directory of data_dir if default pack/evaluate.py is absent."""
    if evaluate_script is not None:
        return Path(evaluate_script)

    default_path = Path(validate_sub_mod.EVALUATE_SCRIPT)
    if default_path.is_file():
        return default_path

    if data_dir is not None:
        sibling = Path(data_dir).resolve().parent / "evaluate.py"
        if sibling.is_file():
            return sibling

    return default_path


def validate_saved_submission(
    submission_path: str | Path,
    expected_skus: int | None = predict_mod.EXPECTED_EVAL_SKUS,
    evaluate_script: str | Path | None = None,
    require_official_check: bool = False,
) -> dict:
    """Validate submission CSV using repo schema validators and official pack/evaluate.py --check-only if present."""
    sub_path = Path(submission_path)
    if not sub_path.is_file():
        raise FileNotFoundError(f"Submission CSV was not written to {sub_path}")

    sub_df = pd.read_csv(sub_path, dtype={"sku_id": str})
    validated_pred = predict_mod.validate_predictions(sub_df, expected_skus=expected_skus)
    validated_cmp = compare_models.validate_submission(sub_df)

    eval_path = resolve_evaluate_script(evaluate_script)
    if eval_path.is_file():
        proc = subprocess.run(
            [sys.executable, str(eval_path), "--submission", str(sub_path), "--check-only"],
            capture_output=True,
            text=True,
        )
        combined_output = "\n".join(
            part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
        )
        if proc.returncode != 0:
            detail = f": {combined_output}" if combined_output else "."
            raise OfficialCheckError(
                f"Official check FAILED (exit code {proc.returncode}) for "
                f"{eval_path} --submission {sub_path} --check-only{detail}",
                returncode=proc.returncode,
            )
        official_status = "passed"
        official_returncode: int | None = int(proc.returncode)
    else:
        if require_official_check:
            raise FileNotFoundError(
                f"Official check FAILED: Official evaluator script not found at {eval_path}; "
                "cannot run --check-only validation."
            )
        official_status = "skipped_missing_pack_evaluate"
        official_returncode = None
        combined_output = ""

    return {
        "rows": int(len(validated_pred)),
        "skus": int(validated_cmp["sku_id"].nunique()),
        "official_check": official_status,
        "official_returncode": official_returncode,
        "official_output": combined_output,
        "evaluate_script": str(eval_path),
    }


def _compute_uncertainty_summary(
    new_skus_df: pd.DataFrame,
    raw_history_attrs: pd.DataFrame,
    sales_path: Path,
    preds_df: pd.DataFrame,
    k: int,
) -> dict:
    """Compute cold-start uncertainty scores using full raw history and predicted bands."""
    raw_weekly_sales = pd.read_csv(sales_path)
    scores_df, is_partial = uncertainty_mod.unsure_score(
        new_skus_df=new_skus_df,
        history_df=raw_history_attrs,
        weekly_sales_df=raw_weekly_sales,
        predictions_df=preds_df,
        k=k,
    )
    scores_series = scores_df["unsure_score"]
    return {
        "n_scored_skus": int(len(scores_df)),
        "is_partial": bool(is_partial),
        "n_unseen": int((scores_df["unseen"] > 0).sum()),
        "min_score": float(scores_series.min()),
        "median_score": float(scores_series.median()),
        "max_score": float(scores_series.max()),
    }


def run_pipeline(
    data_dir: str | Path | None = None,
    model_path: str | Path = predict_mod.DEFAULT_MODEL_PATH,
    calibration_path: str | Path = predict_mod.DEFAULT_CALIBRATION_PATH,
    submission_path: str | Path = predict_mod.DEFAULT_SUBMISSION_PATH,
    buy_ratios_path: str | Path | None = None,
    dev_holdout_path: str | Path | None = None,
    dev_truth_path: str | Path | None = None,
    n_splits: int = CV_FOLDS,
    k: int = K_NEIGHBOURS,
    percentile: float = CONF_PERCENTILE,
    target_coverage: float = TARGET_COVERAGE,
    mode: str = MODE,
    use_confidence_fallback: bool = False,
    expected_skus: int | None = predict_mod.EXPECTED_EVAL_SKUS,
    evaluate_script: str | Path | None = None,
    require_official_check: bool = False,
    compute_uncertainty: bool = True,
    verbose: bool = False,
    dev_preds_path: str | Path | None = None,
    verify_inputs: bool = True,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    cv_strategy: str | None = None,
    use_holidays: bool | None = None,
) -> dict:
    """Execute end-to-end training, OOF conformal calibration, artifact persistence, and submission prediction.

    Note: Never reads or uses dev_truth.csv in training, OOF calibration, or submission generation.
    dev_truth.csv is read only when ``dev_holdout_path`` is given, for a separate diagnostic
    model whose results are written to that JSON file and never reach the submission.
    ``buy_ratios_path`` defaults to ``buy_ratios.joblib`` beside ``model_path`` so the three
    artifacts of one run stay together.
    """
    _validate_final_mode(mode)
    selected_cv_strategy = str(config_mod.CV_STRATEGY if cv_strategy is None else cv_strategy)
    selected_use_holidays = (
        bool(config_mod.USE_HOLIDAY_FEATURES) if use_holidays is None else bool(use_holidays)
    )
    run_settings = predict_mod.build_artifact_settings(
        mode=mode,
        k=k,
        percentile=percentile,
        use_confidence_fallback=use_confidence_fallback,
        target_coverage=target_coverage,
        cv_strategy=selected_cv_strategy,
        use_holidays=selected_use_holidays,
    )
    run_id = generate_run_id()
    paths = resolve_data_paths(data_dir)
    if verify_inputs:
        data_mod.verify_inputs(paths["data_dir"], Path(manifest_path), require_all=True)
        print("Inputs verified against artifacts/input_manifest.json")

    # 1. Load unfiltered full-history attributes (e.g. 1,200 SKUs) for encoder & uncertainty.
    raw_history_attrs = load_raw_history_attrs(paths["sku_attributes_history"])

    # 2. Build eligible training curves & attributes (~1,050 SKUs with complete 8-week curves >= MIN_LAUNCH_DATE).
    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=verbose,
    )
    if eligible_curves.empty or eligible_attrs.empty:
        raise ValueError("data.build_training_table() produced an empty eligible history set")

    raw_ids = set(raw_history_attrs["sku_id"].tolist())
    eligible_ids = set(eligible_attrs["sku_id"].astype(str).str.strip().tolist())
    if not eligible_ids.issubset(raw_ids):
        raise ValueError("Eligible history SKUs must be a subset of full historical attributes")

    # 3. Validate new evaluation SKUs early before model fitting (e.g. 150 SKUs).
    new_skus_df = predict_mod.load_new_skus_table(paths["new_skus"])
    new_skus_df = predict_mod.validate_new_skus_df(new_skus_df, expected_skus=expected_skus)

    # 4. Leak-free SKU-grouped out-of-fold predictions on eligible training SKUs only.
    oof_df = model_mod.oof_predictions(
        eligible_attrs,
        eligible_curves,
        n_splits=n_splits,
        k=k,
        percentile=percentile,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        cv_strategy=selected_cv_strategy,
        use_holidays=selected_use_holidays,
    )

    # 5. Fit normalized CQR calibration on training OOF rows and persist calibration report.
    cal_report = calibrate.calibration_report(
        oof_df,
        target_coverage=target_coverage,
        alpha=ALPHA,
    )
    cal_artifact = {
        **cal_report,
        "run_id": run_id,
        "settings": dict(run_settings),
    }
    saved_cal_path = save_calibration_report(cal_artifact, calibration_path)

    # 5b. Per-SKU OOF buy ratios (Playbook 2.5): actual / max(predicted, 1) over 8 weeks, every SKU.
    buy_ratio_tbl = calibrate.buy_ratio_table(oof_df, forecast_col="p50", min_denominator=1.0)
    buy_ratio_artifact = predict_mod.build_buy_ratio_artifact(
        buy_ratio_tbl, run_id=run_id, settings=run_settings, n_splits=n_splits
    )
    if buy_ratios_path is None:
        buy_ratios_path = Path(model_path).parent / predict_mod.DEFAULT_BUY_RATIOS_PATH.name
    saved_buy_ratios_path = save_buy_ratios(buy_ratio_artifact, buy_ratios_path)

    # 6. Fit final full model (encoder on raw_history_attrs; analogue pool & GBDT on eligible SKUs).
    model_bundle = model_mod.fit_full_model(
        eligible_attrs,
        eligible_curves,
        full_history_attrs=raw_history_attrs,
        k=k,
        percentile=percentile,
        mode=mode,
        use_holidays=selected_use_holidays,
    )
    bundle_artifact = {
        **model_bundle,
        "run_id": run_id,
        "settings": dict(run_settings),
    }
    saved_model_path = save_model_bundle(bundle_artifact, model_path, mode=mode)

    # 6b. Reload all three saved artifacts and confirm they share one run_id and settings.
    predict_mod.validate_artifact_set(
        predict_mod.load_model_bundle(
            saved_model_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        predict_mod.load_calibration_artifact(
            saved_cal_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        predict_mod.load_buy_ratios(
            saved_buy_ratios_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        mode=mode,
    )

    # 7. Reload saved artifacts via predict.py and generate calibrated submission CSV.
    preds_df, saved_submission_path = predict_mod.predict_from_artifacts(
        new_skus_path=paths["new_skus"],
        model_path=saved_model_path,
        calibration_path=saved_cal_path,
        output_path=submission_path,
        k=k,
        mode=mode,
        use_confidence_fallback=use_confidence_fallback,
        expected_skus=expected_skus,
    )

    # 8. Validate written submission CSV cleanly (and official --check-only if available).
    resolved_eval_script = resolve_evaluate_script(evaluate_script, data_dir=paths["data_dir"])
    validation_summary = validate_saved_submission(
        saved_submission_path,
        expected_skus=expected_skus,
        evaluate_script=resolved_eval_script,
        require_official_check=require_official_check,
    )

    # 9. Compute optional uncertainty summary using full raw history + calibrated predictions.
    uncertainty_summary = None
    if compute_uncertainty:
        uncertainty_summary = _compute_uncertainty_summary(
            new_skus_df=new_skus_df,
            raw_history_attrs=raw_history_attrs,
            sales_path=paths["weekly_sales_history"],
            preds_df=preds_df,
            k=k,
        )

    # 10. Optional honest dev-holdout before/after comparison (separate model, diagnostic only).
    dev_holdout = None
    saved_dev_path = None
    saved_dev_preds_path = None
    if dev_holdout_path is not None or dev_preds_path is not None:
        dev_holdout = run_dev_holdout(
            paths,
            raw_history_attrs,
            eligible_attrs,
            eligible_curves,
            dev_truth_path=dev_truth_path,
            n_splits=n_splits,
            k=k,
            percentile=percentile,
            target_coverage=target_coverage,
            mode=mode,
            use_confidence_fallback=use_confidence_fallback,
            dev_preds_path=dev_preds_path,
        )
        dev_holdout["run_id"] = run_id
        if dev_holdout_path is not None:
            saved_dev_path = save_dev_holdout_report(dev_holdout, dev_holdout_path)
        if dev_preds_path is not None:
            saved_dev_preds_path = Path(dev_preds_path)

    ref = buy_ratio_artifact["reference"]
    artifacts = {
        "model_bundle": str(saved_model_path),
        "calibration": str(saved_cal_path),
        "buy_ratios": str(saved_buy_ratios_path),
        "submission": str(saved_submission_path),
    }
    if saved_dev_path is not None:
        artifacts["dev_holdout"] = str(saved_dev_path)
    if saved_dev_preds_path is not None:
        artifacts["dev_preds"] = str(saved_dev_preds_path)

    return {
        "run_id": run_id,
        "settings": dict(run_settings),
        "mode": mode,
        "data_dir": str(paths["data_dir"]),
        "artifacts": artifacts,
        "buy_ratios": {
            "n_skus": int(buy_ratio_artifact["n_skus"]),
            "n_denominator_guarded": int(buy_ratio_artifact["n_denominator_guarded"]),
            "critical_level": f"{ref['tau_num']}/{ref['tau_den']}",
            "k": int(ref["k"]),
            "global_quantile": float(ref["global_quantile"]),
            "n_low_conf": int(ref["n_low_conf"]),
            "low_conf_quantile": ref["low_conf_quantile"],
        },
        "dev_holdout": dev_holdout,
        "counts": {
            "full_history_skus": int(len(raw_history_attrs)),
            "eligible_history_skus": int(len(bundle_artifact["pool"]["sku_ids"])),
            "encoder_feature_dim": int(bundle_artifact["pool"]["features"].shape[1]),
            "horizon_weeks": int(HORIZON),
            "oof_rows": int(len(oof_df)),
            "new_skus": int(len(new_skus_df)),
            "submission_rows": int(len(preds_df)),
        },
        "calibration_report": cal_artifact,
        "validation": validation_summary,
        "uncertainty": uncertainty_summary,
    }


def predict_from_saved_artifacts(
    data_dir: str | Path | None = None,
    model_path: str | Path = predict_mod.DEFAULT_MODEL_PATH,
    calibration_path: str | Path = predict_mod.DEFAULT_CALIBRATION_PATH,
    buy_ratios_path: str | Path | None = None,
    submission_path: str | Path = predict_mod.DEFAULT_SUBMISSION_PATH,
    mode: str = MODE,
    expected_skus: int | None = predict_mod.EXPECTED_EVAL_SKUS,
    evaluate_script: str | Path | None = None,
    require_official_check: bool = False,
    verify_inputs: bool = True,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    cv_strategy: str | None = None,
    use_holidays: bool | None = None,
) -> dict:
    """Load-only path: write the submission from saved artifacts with no training.

    Loads model_bundle.joblib, calibration.json and buy_ratios.joblib with predict.py's loaders,
    checks all three come from one run with matching settings, predicts new_skus.csv using the
    saved k / fallback settings, writes the submission and runs the official check.
    """
    _validate_final_mode(mode)
    paths = resolve_data_paths(data_dir)
    if verify_inputs:
        data_mod.verify_inputs(paths["data_dir"], Path(manifest_path), require_all=True)
        print("Inputs verified against artifacts/input_manifest.json")
    if buy_ratios_path is None:
        buy_ratios_path = Path(model_path).parent / predict_mod.DEFAULT_BUY_RATIOS_PATH.name
    selected_cv_strategy = str(config_mod.CV_STRATEGY if cv_strategy is None else cv_strategy)
    run_id, settings = predict_mod.validate_artifact_set(
        predict_mod.load_model_bundle(
            model_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        predict_mod.load_calibration_artifact(
            calibration_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        predict_mod.load_buy_ratios(
            buy_ratios_path, mode=mode, expected_cv_strategy=selected_cv_strategy
        ),
        mode=mode,
    )
    preds_df, saved_submission_path = predict_mod.predict_from_artifacts(
        new_skus_path=paths["new_skus"],
        model_path=model_path,
        calibration_path=calibration_path,
        output_path=submission_path,
        k=settings["k"],
        mode=mode,
        use_confidence_fallback=settings["use_confidence_fallback"],
        expected_skus=expected_skus,
    )
    validation = validate_saved_submission(
        saved_submission_path,
        expected_skus=expected_skus,
        evaluate_script=resolve_evaluate_script(evaluate_script, data_dir=paths["data_dir"]),
        require_official_check=require_official_check,
    )
    return {
        "run_id": run_id,
        "settings": settings,
        "data_dir": str(paths["data_dir"]),
        "artifacts": {
            "model_bundle": str(model_path),
            "calibration": str(calibration_path),
            "buy_ratios": str(buy_ratios_path),
            "submission": str(saved_submission_path),
        },
        "submission_rows": int(len(preds_df)),
        "validation": validation,
    }


def _print_official_check(val: dict) -> None:
    eval_label = val.get("evaluate_script", DEFAULT_EVALUATE_SCRIPT)
    if val["official_check"] == "passed":
        detail = f" — {val['official_output']}" if val.get("official_output") else ""
        print(f"Official check : PASSED ({eval_label} --check-only){detail}")
    else:
        print(
            f"Official check : SKIPPED (evaluator not found at {eval_label}; "
            "pass --require-official-check to enforce official validation)"
        )


def _write_metrics_final(args, dev_holdout_out: str, dev_preds_out: str, submission: str) -> int:
    """Write metrics_final.json via write_metrics_final.main(); returns its exit code (0 when skipped)."""
    metrics_dir = Path(args.calibration_out).parent
    if args.dev_truth is not None:
        print(
            "metrics_final  : SKIPPED (custom --dev-truth; write_metrics_final.py scores against "
            "<data-dir>/dev_truth.csv)"
        )
        return 0
    if Path(dev_holdout_out).parent != metrics_dir or Path(dev_preds_out).parent != metrics_dir:
        print(
            "metrics_final  : SKIPPED (calibration, dev holdout and dev predictions must share one "
            "folder for write_metrics_final.py)"
        )
        return 0
    import write_metrics_final  # lazy: write_metrics_final imports run

    metrics_argv = ["--artifacts-dir", str(metrics_dir), "--submission", str(submission)]
    if args.data_dir is not None:
        metrics_argv += ["--data-dir", str(args.data_dir)]
    rc = write_metrics_final.main(metrics_argv)
    if rc != 0:
        print("ERROR: write_metrics_final.py failed; see message above.", file=sys.stderr)
    return rc


def _write_sku_outputs(args, submission: str) -> None:
    """At the end of a successful run, write buy.csv, explanations.csv and least_confident_10.csv.

    They go to FULL_CODE/ for the default submission path, otherwise beside --output. buy.csv is
    written first because write_least_confident.py cross-checks against it. A failure is reported
    loudly but does not fail the run: the submission is already written and checked.
    """
    import write_buy_explanations
    import write_least_confident

    if Path(args.output).resolve() == predict_mod.DEFAULT_SUBMISSION_PATH.resolve():
        out_dir = write_least_confident.DEFAULT_OUTPUT_PATH.parent
    else:
        out_dir = Path(args.output).parent
    buy_out = out_dir / write_buy_explanations.DEFAULT_BUY_PATH.name
    common = [
        "--submission", str(submission),
        "--model", str(args.model_out),
        "--calibration", str(args.calibration_out),
    ]
    if args.data_dir is not None:
        common += ["--data-dir", str(args.data_dir)]

    be_argv = common + [
        "--buy-out", str(buy_out),
        "--explanations-out", str(out_dir / write_buy_explanations.DEFAULT_EXPLANATIONS_PATH.name),
    ]
    if args.buy_ratios_out is not None:
        be_argv += ["--buy-ratios", str(args.buy_ratios_out)]
    if write_buy_explanations.main(be_argv) != 0:
        print("WARNING: buy.csv / explanations.csv were not written; see message above.", file=sys.stderr)

    lc_argv = common + [
        "--buy-csv", str(buy_out),
        "--output", str(out_dir / write_least_confident.DEFAULT_OUTPUT_PATH.name),
    ]
    if write_least_confident.main(lc_argv) != 0:
        print("WARNING: least_confident_10.csv was not written; see message above.", file=sys.stderr)

    import write_products

    prod_out = Path(args.calibration_out).parent / write_products.DEFAULT_OUTPUT_PATH.name
    prod_argv = ["--output", str(prod_out)]
    if args.data_dir is not None:
        prod_argv += ["--data-dir", str(args.data_dir)]
    if write_products.main(prod_argv) != 0:
        print("WARNING: products.csv was not written; see message above.", file=sys.stderr)

    import write_summary

    summary_out = Path(args.calibration_out).parent / write_summary.DEFAULT_OUTPUT_PATH.name
    summary_argv = [
        "--submission", str(submission),
        "--buy-csv", str(buy_out),
        "--output", str(summary_out),
    ]
    if args.data_dir is not None:
        summary_argv += ["--data-dir", str(args.data_dir)]
    if write_summary.main(summary_argv) != 0:
        print("WARNING: summary.csv was not written; see message above.", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for executing the full RT-04 training, calibration, and submission pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Run end-to-end final-mode RT-04 training, OOF calibration, and submission generation. "
            "Pass --require-official-check for final competition submissions."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory containing competition CSV files (default: R4_DATA -> data/ -> pack/data/).",
    )
    parser.add_argument(
        "--model-out",
        default=str(predict_mod.DEFAULT_MODEL_PATH),
        help=f"Output path for fitted model bundle (default: {predict_mod.DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--calibration-out",
        default=str(predict_mod.DEFAULT_CALIBRATION_PATH),
        help=f"Output path for calibration report JSON (default: {predict_mod.DEFAULT_CALIBRATION_PATH}).",
    )
    parser.add_argument(
        "--buy-ratios-out",
        default=None,
        help="Output path for OOF buy-ratio artifact (default: buy_ratios.joblib beside --model-out).",
    )
    parser.add_argument(
        "--dev-holdout-out",
        default=None,
        help=(
            "JSON path for the honest dev_truth before/after comparison (default: dev_holdout.json "
            "beside --model-out). Trains a separate model on SKUs launched before TRAIN_CUTOFF; "
            "the submission is unaffected. Runs by default; see --skip-dev-holdout."
        ),
    )
    parser.add_argument(
        "--dev-truth",
        default=None,
        help="Optional dev_truth.csv path for --dev-holdout-out (default: <data-dir>/dev_truth.csv).",
    )
    parser.add_argument(
        "--dev-preds-out",
        default=None,
        help=(
            "CSV path for dev-holdout predictions (sku_id, week_number, p10, p50, p90, is_low_conf) "
            "(default: R4_dev_predictions.csv beside --model-out)."
        ),
    )
    parser.add_argument(
        "--skip-dev-holdout",
        action="store_true",
        help="Skip the dev holdout, its predictions CSV and metrics_final.json (faster).",
    )
    parser.add_argument(
        "--rolling-origins",
        action="store_true",
        help="Run all four rolling-origin holdouts, persist dev_holdout_by_origin.* and update metrics_final.json.",
    )
    parser.add_argument(
        "--from-artifacts",
        action="store_true",
        help=(
            "Load-only: write the submission from saved model_bundle.joblib, calibration.json and "
            "buy_ratios.joblib (paths from --model-out/--calibration-out/--buy-ratios-out) with no training."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(predict_mod.DEFAULT_SUBMISSION_PATH),
        help=f"Output submission CSV path (default: {predict_mod.DEFAULT_SUBMISSION_PATH}).",
    )
    parser.add_argument(
        "--expected-skus",
        type=int,
        default=predict_mod.EXPECTED_EVAL_SKUS,
        help=f"Expected number of new evaluation SKUs (default: {predict_mod.EXPECTED_EVAL_SKUS}).",
    )
    parser.add_argument(
        "--evaluate-script",
        default=None,
        help=(
            "Optional path to organiser evaluate.py for --check-only "
            f"(default: {DEFAULT_EVALUATE_SCRIPT} or sibling of resolved data directory)."
        ),
    )
    parser.add_argument(
        "--require-official-check",
        action="store_true",
        help="Require official evaluate.py --check-only to exist and pass (recommended for final submission).",
    )
    parser.add_argument(
        "--skip-uncertainty",
        action="store_true",
        help="Skip computing post-prediction cold-start uncertainty diagnostics.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print underlying data.build_training_table() summary output.",
    )
    parser.add_argument(
        "--confidence-fallback",
        action="store_true",
        default=False,
        help=(
            "Blend low-confidence SKUs 50/50 with their category average curve "
            "(config.LOW_CONF_BLEND_WEIGHT). Default: off."
        ),
    )
    parser.add_argument(
        "--mode",
        default=None,
        help=f"Forecasting mode (default: config.MODE={MODE!r}; only 'final' is permitted).",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help=f"Path to input_manifest.json (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write FULL_CODE/artifacts/input_manifest.json from the resolved pack data directory and exit.",
    )
    parser.add_argument(
        "--no-verify-inputs",
        action="store_true",
        help="Bypass data.verify_inputs() check against input_manifest.json.",
    )
    args = parser.parse_args(argv)
    selected_mode = MODE if args.mode is None else args.mode

    if args.write_manifest:
        try:
            resolved_dir = resolve_data_dir(args.data_dir)
            manifest = data_mod.input_manifest(resolved_dir)
            out_manifest = Path(args.manifest)
            out_manifest.parent.mkdir(parents=True, exist_ok=True)
            out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"ERROR: --write-manifest failed: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote {out_manifest} ({len(manifest)} files)")
        return 0

    if args.rolling_origins:
        try:
            _validate_final_mode(selected_mode)
            paths = resolve_data_paths(args.data_dir)
            if not args.no_verify_inputs:
                data_mod.verify_inputs(paths["data_dir"], Path(args.manifest), require_all=True)
            raw_history_attrs = load_raw_history_attrs(paths["sku_attributes_history"])
            eligible_curves, eligible_attrs = data_mod.build_training_table(
                attrs_path=paths["sku_attributes_history"],
                sales_path=paths["weekly_sales_history"],
                calendar_path=paths["holiday_calendar"],
                verbose=args.verbose,
            )
            artifacts_dir = Path(args.calibration_out).parent
            run_rolling_origins(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                cutoffs=TRAIN_CUTOFFS,
                output_dir=artifacts_dir,
                mode=selected_mode,
                use_confidence_fallback=args.confidence_fallback,
            )
            import write_metrics_final

            metrics_argv = ["--artifacts-dir", str(artifacts_dir), "--submission", str(args.output)]
            if args.data_dir is not None:
                metrics_argv += ["--data-dir", str(args.data_dir)]
            return write_metrics_final.main(metrics_argv)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"ERROR: --rolling-origins failed: {exc}", file=sys.stderr)
            return 1

    if args.from_artifacts:
        try:
            loaded = predict_from_saved_artifacts(
                data_dir=args.data_dir,
                model_path=args.model_out,
                calibration_path=args.calibration_out,
                buy_ratios_path=args.buy_ratios_out,
                submission_path=args.output,
                mode=selected_mode,
                expected_skus=args.expected_skus,
                evaluate_script=args.evaluate_script,
                require_official_check=args.require_official_check,
                verify_inputs=not args.no_verify_inputs,
                manifest_path=args.manifest,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"ERROR: --from-artifacts failed: {exc}", file=sys.stderr)
            return 1
        val = loaded["validation"]
        print("Mode           : --from-artifacts (load-only, no training)")
        print(f"Run ID         : {loaded['run_id']}")
        print(f"Model bundle   : {loaded['artifacts']['model_bundle']}")
        print(f"Calibration    : {loaded['artifacts']['calibration']}")
        print(f"Buy ratios     : {loaded['artifacts']['buy_ratios']}")
        print(f"Submission     : {loaded['artifacts']['submission']} ({val['rows']} rows, {val['skus']} SKUs)")
        _print_official_check(val)
        _write_sku_outputs(args, loaded["artifacts"]["submission"])
        return 0

    # Dev holdout and metrics_final.json run by default, beside the model bundle.
    # If dev_truth.csv is unavailable and no dev output was asked for explicitly, skip with a note
    # instead of failing after training.
    artifacts_dir = Path(args.model_out).parent
    dev_holdout_out = args.dev_holdout_out
    dev_preds_out = args.dev_preds_out
    run_default_dev = not args.skip_dev_holdout
    if run_default_dev and dev_holdout_out is None and dev_preds_out is None and args.dev_truth is None:
        try:
            has_truth = (resolve_data_dir(args.data_dir) / "dev_truth.csv").is_file()
        except FileNotFoundError:
            has_truth = True  # let run_pipeline report the missing data directory
        if not has_truth:
            run_default_dev = False
            print("Dev holdout    : SKIPPED (no dev_truth.csv in the data directory)")
    if run_default_dev:
        dev_holdout_out = dev_holdout_out or str(artifacts_dir / "dev_holdout.json")
        dev_preds_out = dev_preds_out or str(artifacts_dir / "R4_dev_predictions.csv")

    try:
        summary = run_pipeline(
            data_dir=args.data_dir,
            model_path=args.model_out,
            calibration_path=args.calibration_out,
            submission_path=args.output,
            buy_ratios_path=args.buy_ratios_out,
            dev_holdout_path=dev_holdout_out,
            dev_truth_path=args.dev_truth,
            mode=selected_mode,
            use_confidence_fallback=args.confidence_fallback,
            expected_skus=args.expected_skus,
            evaluate_script=args.evaluate_script,
            require_official_check=args.require_official_check,
            compute_uncertainty=not args.skip_uncertainty,
            verbose=args.verbose,
            dev_preds_path=dev_preds_out,
            verify_inputs=not args.no_verify_inputs,
            manifest_path=args.manifest,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    counts = summary["counts"]
    cal = summary["calibration_report"]
    val = summary["validation"]
    print(f"Run ID         : {summary['run_id']}")
    print(f"Data directory : {summary['data_dir']}")
    print(
        f"SKUs           : full_history={counts['full_history_skus']}, "
        f"eligible_pool={counts['eligible_history_skus']}, "
        f"new_eval={counts['new_skus']}, "
        f"features={counts['encoder_feature_dim']}"
    )
    print(
        f"OOF Cal ({cal['method']}): q={cal['q']:.6f}, "
        f"before_cov={cal['before']['coverage']:.3f}, "
        f"in_sample_cov={cal['after']['coverage']:.3f}, "
        f"wape={cal['after']['wape']:.4f}"
    )
    print(f"Model bundle   : {summary['artifacts']['model_bundle']}")
    print(f"Calibration    : {summary['artifacts']['calibration']}")
    br = summary["buy_ratios"]
    print(
        f"Buy ratios     : {summary['artifacts']['buy_ratios']} "
        f"(n={br['n_skus']}, {br['critical_level']} quantile k={br['k']}: {br['global_quantile']:.4f}, "
        f"guarded={br['n_denominator_guarded']})"
    )
    print(
        f"Submission     : {summary['artifacts']['submission']} "
        f"({val['rows']} rows, {val['skus']} SKUs)"
    )
    _print_official_check(val)
    if summary["dev_holdout"] is not None:
        dh = summary["dev_holdout"]
        hb, ha = dh["holdout_before"], dh["holdout_after"]

        def _fmt(val: float | None) -> str:
            return "n/a" if val is None else f"{val:.4f}"

        if "dev_holdout" in summary["artifacts"]:
            print(
                f"Dev holdout    : {summary['artifacts']['dev_holdout']} "
                f"(train={dh['n_train_skus']}, dev={dh['n_dev_skus']}, q={dh['q']:.4f}; "
                f"coverage {hb['coverage']:.3f} -> {ha['coverage']:.3f}, "
                f"primary {_fmt(hb['primary_score'])} -> {_fmt(ha['primary_score'])})"
            )
        if "dev_preds" in summary["artifacts"]:
            print(f"Dev preds      : {summary['artifacts']['dev_preds']}")
    if summary["uncertainty"] is not None:
        u = summary["uncertainty"]
        print(
            f"Uncertainty    : min={u['min_score']:.2f}, median={u['median_score']:.2f}, "
            f"max={u['max_score']:.2f}, unseen={u['n_unseen']}/{u['n_scored_skus']}"
        )

    if run_default_dev:
        rc = _write_metrics_final(args, dev_holdout_out, dev_preds_out, summary["artifacts"]["submission"])
        if rc != 0:
            return rc
    _write_sku_outputs(args, summary["artifacts"]["submission"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
