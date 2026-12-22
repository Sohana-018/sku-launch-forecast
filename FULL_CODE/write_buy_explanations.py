"""Write buy.csv and explanations.csv for the new SKUs from the saved artifacts (no training).

buy.csv (one row per new SKU, new_skus.csv order):
  sku_id, buy_qty, p50_total, ratio_used, is_low_conf, pack_size, min_order
  p50_total  = 8-week sum of the submission P50
  ratio_used = buy_ratios.joblib low_conf_quantile if is_low_conf else global_quantile
  buy_qty    = round(ratio_used * p50_total)

explanations.csv (same order): an exact additive split of p50_total.
  P50 = 0.5 * analogue_blend + 0.5 * median_GBDT (model.predict_quantile_bands), so over 8 weeks
  p50_total = analogue_blend_units + base_units + sum(driver_i_units) + other_drivers_units
  analogue_blend_units = 0.5 * sum of the (clipped) analogue blend
  base_units           = 0.5 * 8 * SHAP expected value of the median model
  driver_i             = the 5 features with the largest |0.5 * sum of SHAP over 8 weeks|
  other_drivers_units  = the remaining features' SHAP units

This reproduces the buy.csv / explanations.csv added in commit 0c576da exactly from the
artifacts of that time, and must reproduce the committed submission before writing.

Usage (from FULL_CODE/):  python write_buy_explanations.py --data-dir <pack data dir>
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from config import HORIZON
import model as model_mod
import predict as predict_mod
import similarity

ROOT = Path(__file__).resolve().parent
DEFAULT_SUBMISSION_PATH = ROOT.parent / "submission" / "R4_predictions.csv"
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
DEFAULT_BUY_PATH = ROOT / "buy.csv"
DEFAULT_EXPLANATIONS_PATH = ROOT / "explanations.csv"
N_DRIVERS = 5
DISAGREE_CV_THRESHOLD = 0.40
AGREE_CV_THRESHOLD = 0.25

_COUNT_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}

_DRIVER_PHRASES = {
    "analogue_blend": "sales of those similar past launches",
    "price_inr_scaled": "its price",
    "marketing_spend_flag": "planned marketing support",
    "launch_month_sin": "its launch time of year",
    "launch_month_cos": "its launch time of year",
    "week_number": "launch timing across the first eight weeks",
    "brand_tier_private_label": "being a store-owned brand",
    "brand_tier_national_brand": "being a national brand",
    "brand_tier_premium_brand": "being a premium brand",
}

_SUBCAT_PHRASES = {
    "t_shirts": "being a t-shirt",
    "kurtas": "being a kurta",
    "sarees": "being a saree",
    "jeans": "being jeans",
    "sneakers": "being sneakers",
    "rainwear": "being rainwear",
    "winterwear": "being winterwear",
    "bedsheets": "being a bedsheet",
    "curtains": "being a curtain",
    "cookware": "being cookware",
    "dinnerware": "being dinnerware",
    "ethnic_footwear": "being ethnic footwear",
}

_CAT_PHRASES = {
    "apparel": "being clothing",
    "footwear": "being footwear",
    "home_textiles": "being home textiles",
    "kitchenware": "being kitchenware",
}


def _count_word(n: int) -> str:
    """Return lowercase English word for small counts, else digits."""
    return _COUNT_WORDS.get(int(n), str(int(n)))


def _driver_phrase(driver_name: str) -> str:
    """Translate an internal model feature name into ordinary buyer language."""
    name = str(driver_name or "").strip()
    if name in _DRIVER_PHRASES:
        return _DRIVER_PHRASES[name]
    if name.startswith("sub_category_"):
        raw = name[len("sub_category_"):]
        return _SUBCAT_PHRASES.get(raw, f"being in the {raw.replace('_', ' ')} group")
    if name.startswith("category_"):
        raw = name[len("category_"):]
        return _CAT_PHRASES.get(raw, f"being in {raw.replace('_', ' ')}")
    if name.startswith("brand_tier_"):
        raw = name[len("brand_tier_"):].replace("_", " ")
        return f"being a {raw} item"
    if name.startswith("price_band_"):
        raw = name[len("price_band_"):].replace("_", " ")
        return f"being in the {raw} price tier"
    if name.startswith("colour_"):
        raw = name[len("colour_"):].strip().lower()
        return f"its {raw} colour"
    if name.startswith("material_"):
        raw = name[len("material_"):].strip()
        if raw.lower() == "unknown":
            return "not having a listed material"
        return f"its {raw.lower()} material"
    return name.replace("_", " ")


def _driver_clause(driver_name: str, driver_units: float) -> str:
    """Describe the biggest driver's direction in plain words without jargon."""
    phrase = _driver_phrase(driver_name)
    if float(driver_units) >= 0.0:
        return f"the biggest lift comes from {phrase}"
    return f"the biggest pull downward comes from {phrase}"


def build_plain_statement(
    *,
    p10_total: float,
    p50_total: float,
    p90_total: float,
    is_low_conf: bool,
    driver_1_name: str,
    driver_1_units: float,
    neighbours: list[dict],
    has_unseen: bool = False,
) -> str:
    """Deterministically build 2 plain sentences for a non-technical buyer (no acronyms or column names)."""
    n_nbrs = len(neighbours)
    n_word = _count_word(n_nbrs)
    nbr_units = np.asarray([float(n["units_8wk"]) for n in neighbours], dtype=float) if n_nbrs else np.zeros(1)
    nbr_avg = int(round(float(np.mean(nbr_units))))
    nbr_lo = int(round(float(np.min(nbr_units))))
    nbr_hi = int(round(float(np.max(nbr_units))))
    nbr_mean = float(np.mean(nbr_units))
    cv = float(np.std(nbr_units) / nbr_mean) if (len(nbr_units) > 1 and nbr_mean >= 1.0) else 0.0

    p10_r = int(round(float(p10_total)))
    p50_r = int(round(float(p50_total)))
    p90_r = int(round(float(p90_total)))

    if n_nbrs == 1:
        resemblance = f"This style looks like one past launch that sold about {nbr_avg:,} units in eight weeks"
    else:
        resemblance = f"This style looks like {n_word} past launches that averaged about {nbr_avg:,} units in eight weeks"

    sentence_1 = (
        f"{resemblance}, and the forecast is about {p50_r:,} units "
        f"(with a likely range of {p10_r:,} to {p90_r:,} units)."
    )

    disagree = cv >= DISAGREE_CV_THRESHOLD
    close_agree = cv < AGREE_CV_THRESHOLD
    if is_low_conf:
        if has_unseen and disagree:
            why = (
                f"it uses a colour or material never sold before and those {n_word} past launches "
                f"disagree widely ({nbr_lo:,} to {nbr_hi:,} units)"
            )
        elif has_unseen:
            why = "it uses a colour or material never sold before"
        elif disagree:
            why = (
                f"no past launch matches it closely and those {n_word} styles "
                f"disagree widely ({nbr_lo:,} to {nbr_hi:,} units)"
            )
        else:
            why = "it sits far from past launches in our history"
        conf_clause = f"We have low confidence because {why}"
    elif disagree:
        conf_clause = (
            f"We are cautious because those {n_word} similar launches disagree widely with each other "
            f"(selling between {nbr_lo:,} and {nbr_hi:,} units)"
        )
    elif close_agree:
        conf_clause = (
            f"We are fairly confident because those {n_word} past styles agree closely with each other "
            f"({nbr_lo:,} to {nbr_hi:,} units)"
        )
    else:
        conf_clause = (
            f"We are moderately confident because this style matches past launches closely, "
            f"though those {n_word} sold between {nbr_lo:,} and {nbr_hi:,} units"
        )

    if str(driver_1_name or "").strip() == "analogue_blend":
        return f"{conf_clause}. {sentence_1}"

    sentence_2 = f"{conf_clause}, and {_driver_clause(driver_1_name, driver_1_units)}."
    return f"{sentence_1} {sentence_2}"


def add_plain_statements(
    expl_df: pd.DataFrame,
    new_skus_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    buy_df: pd.DataFrame,
    bundle: dict | None = None,
    encoder: dict | None = None,
) -> pd.DataFrame:
    """Return a copy of expl_df with an appended deterministic plain_statement column."""
    if encoder is None and isinstance(bundle, Mapping):
        encoder = bundle.get("encoder")
    if encoder is None:
        encoder, _, _, _, _ = similarity._resolve_pool_from_bundle_or_data(bundle)

    pred_totals = submission_df.groupby("sku_id", as_index=True)[["p10", "p50", "p90"]].sum()
    low_conf_map = buy_df.set_index("sku_id")["is_low_conf"].to_dict()
    new_by_id = {str(r["sku_id"]).strip(): r.to_dict() for _, r in new_skus_df.iterrows()}

    statements: list[str] = []
    for _, erow in expl_df.iterrows():
        sid = str(erow["sku_id"]).strip()
        sku_row = new_by_id[sid]
        nbrs = similarity.neighbours_for(sku_row, bundle=bundle)
        has_unseen = bool(similarity.has_unseen_attributes(sku_row, encoder)) if encoder is not None else False
        tots = pred_totals.loc[sid]
        statements.append(
            build_plain_statement(
                p10_total=float(tots["p10"]),
                p50_total=float(erow["p50_total"]),
                p90_total=float(tots["p90"]),
                is_low_conf=bool(low_conf_map[sid]),
                driver_1_name=str(erow["driver_1_name"]),
                driver_1_units=float(erow["driver_1_units"]),
                neighbours=nbrs,
                has_unseen=has_unseen,
            )
        )

    out = expl_df.copy()
    out["plain_statement"] = statements
    return out


def build_tables(
    new_skus_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    model_bundle: dict,
    q: float,
    buy_ratios: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (buy_df, explanations_df) for new_skus_df using the saved model bundle."""
    import shap  # heavy import, only needed here

    settings = model_bundle["settings"]
    k, fallback = settings["k"], settings["use_confidence_fallback"]
    preds, details = predict_mod.predict_with_details(
        new_skus_df, model_bundle, q, k=k, use_confidence_fallback=fallback
    )
    cmp = submission_df.merge(preds, on=["sku_id", "week_number"], suffixes=("_sub", "_new"), validate="one_to_one")
    if len(cmp) != len(submission_df) or len(cmp) != len(preds) or not all(
        np.allclose(cmp[f"{c}_sub"], cmp[f"{c}_new"], rtol=0, atol=1e-9) for c in ("p10", "p50", "p90")
    ):
        raise ValueError("Saved artifacts do not reproduce the submission; refusing to write buy/explanations.")

    # Rebuild the exact inference feature table predict_with_details used, for SHAP.
    encoder, pool = model_bundle["encoder"], model_bundle["pool"]
    target_features, target_ids, _ = model_mod.build_sku_features(new_skus_df, encoder=encoder, mode="final")
    blends, _, _, _ = model_mod.compute_query_blends(
        new_skus_df, target_features, pool["features"], pool["sales"], pool["sku_ids"], encoder,
        float(model_bundle["conf_threshold"]), model_bundle["cat_avg"], k=k, mode="final",
        use_confidence_fallback=fallback,
    )
    X, _, keys = model_mod.build_training_table(
        target_ids, target_features, blends, sales=None, sim_feature_names=pool["feature_names"]
    )
    explainer = shap.TreeExplainer(model_bundle["models"][0.5])
    shap_values = explainer.shap_values(X)
    expected = float(np.ravel(explainer.expected_value)[0])

    ref = buy_ratios["reference"]
    p50_by_sku = preds.groupby("sku_id")["p50"].sum()
    low_by_sku = details.groupby("sku_id")["is_low_conf"].first().astype(bool)
    key_ids = keys["sku_id"].to_numpy()

    buy_rows, expl_rows = [], []
    for sku in new_skus_df["sku_id"]:
        p50_total = float(p50_by_sku[sku])
        low = bool(low_by_sku[sku])
        ratio = float(ref["low_conf_quantile"] if low else ref["global_quantile"])
        buy_rows.append({
            "sku_id": sku,
            "buy_qty": int(np.round(ratio * p50_total)),
            "p50_total": p50_total,
            "ratio_used": ratio,
            "is_low_conf": low,
            "pack_size": 1,
            "min_order": 0,
        })

        mask = key_ids == sku
        contrib = pd.Series(0.5 * shap_values[mask].sum(axis=0), index=X.columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False, kind="mergesort").index).head(N_DRIVERS)
        row = {
            "sku_id": sku,
            "p50_total": p50_total,
            "analogue_blend_units": 0.5 * float(np.clip(X.loc[mask, "analogue_blend"], 0.0, None).sum()),
            "base_units": 0.5 * HORIZON * expected,
        }
        for i, (name, val) in enumerate(top.items(), 1):
            row[f"driver_{i}_name"] = name
            row[f"driver_{i}_units"] = float(val)
        row["other_drivers_units"] = float(contrib.sum() - top.sum())
        expl_rows.append(row)

    buy_df, expl_df = pd.DataFrame(buy_rows), pd.DataFrame(expl_rows)
    parts = expl_df[["analogue_blend_units", "base_units", "other_drivers_units"]].sum(axis=1) + expl_df[
        [f"driver_{i}_units" for i in range(1, N_DRIVERS + 1)]
    ].sum(axis=1)
    if not np.allclose(parts, expl_df["p50_total"], rtol=0, atol=1e-6):
        raise ValueError("explanations do not add up to p50_total (P50 clipped at 0 for some SKU?)")
    expl_df = add_plain_statements(
        expl_df,
        new_skus_df=new_skus_df,
        submission_df=preds,
        buy_df=buy_df,
        bundle=model_bundle,
        encoder=encoder,
    )
    return buy_df, expl_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write buy.csv and explanations.csv from saved artifacts.")
    parser.add_argument("--data-dir", default=None, help="Pack data directory (same resolution as run.py).")
    parser.add_argument("--submission", default=str(DEFAULT_SUBMISSION_PATH))
    parser.add_argument("--model", default=str(DEFAULT_ARTIFACTS_DIR / "model_bundle.joblib"))
    parser.add_argument("--calibration", default=str(DEFAULT_ARTIFACTS_DIR / "calibration.json"))
    parser.add_argument("--buy-ratios", default=None, help="Default: buy_ratios.joblib beside --model.")
    parser.add_argument("--buy-out", default=str(DEFAULT_BUY_PATH))
    parser.add_argument("--explanations-out", default=str(DEFAULT_EXPLANATIONS_PATH))
    parser.add_argument(
        "--add-statements-only",
        action="store_true",
        help="Append/refresh plain_statement in --explanations-out using existing CSVs (no model load).",
    )
    args = parser.parse_args(argv)

    import run as run_mod  # lazy: run.py imports this module for its hook

    if args.add_statements_only:
        paths = run_mod.resolve_data_paths(args.data_dir)
        new_skus_df = predict_mod.validate_new_skus_df(predict_mod.load_new_skus_table(paths["new_skus"]))
        submission_df = pd.read_csv(Path(args.submission), dtype={"sku_id": str})
        buy_df = pd.read_csv(Path(args.buy_out), dtype={"sku_id": str})
        expl_path = Path(args.explanations_out)
        expl_df = pd.read_csv(expl_path, dtype={"sku_id": str})
        if "plain_statement" in expl_df.columns:
            expl_df = expl_df.drop(columns=["plain_statement"])
        raw_hist = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
        encoder = similarity.fit_encoder(raw_hist)
        updated = add_plain_statements(
            expl_df,
            new_skus_df=new_skus_df,
            submission_df=submission_df,
            buy_df=buy_df,
            encoder=encoder,
        )
        updated.to_csv(expl_path, index=False, lineterminator="\n")
        print(f"Wrote {expl_path} with plain_statement ({len(updated)} SKUs)")
        return 0

    try:
        paths = run_mod.resolve_data_paths(args.data_dir)
        new_skus_df = predict_mod.validate_new_skus_df(predict_mod.load_new_skus_table(paths["new_skus"]))
        submission_path = Path(args.submission)
        if not submission_path.is_file():
            raise FileNotFoundError(f"Submission not found: {submission_path}")
        submission_df = pd.read_csv(submission_path, dtype={"sku_id": str})
        model_path = Path(args.model)
        buy_ratios_path = Path(args.buy_ratios) if args.buy_ratios else model_path.parent / "buy_ratios.joblib"
        bundle = predict_mod.load_model_bundle(model_path)
        calibration = predict_mod.load_calibration_artifact(args.calibration)
        buy_ratios = predict_mod.load_buy_ratios(buy_ratios_path)
        predict_mod.validate_artifact_set(bundle, calibration, buy_ratios)
        q = predict_mod.load_calibration_offset(args.calibration)
        buy_df, expl_df = build_tables(new_skus_df, submission_df, bundle, q, buy_ratios)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: buy.csv / explanations.csv not written: {exc}", file=sys.stderr)
        return 1

    for df, out in ((buy_df, Path(args.buy_out)), (expl_df, Path(args.explanations_out))):
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, lineterminator="\n")
        print(f"Wrote {out} ({len(df)} SKUs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
