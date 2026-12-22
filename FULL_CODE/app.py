"""Interactive Streamlit dashboard for the new-SKU 8-week launch forecast."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import CO, CU, HORIZON, MODE, TARGET_COVERAGE  # noqa: E402
import compare_models  # noqa: E402
import data as data_mod  # noqa: E402
import decision  # noqa: E402
import explain  # noqa: E402
import predict as predict_mod  # noqa: E402
import uncertainty  # noqa: E402
import ui_theme
from ui_new_product import render_new_product_tab
from ui_holidays import render_holiday_tab


st.set_page_config(
    page_title="SKU Launch Demand Forecast",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.1rem;
    padding-bottom: 1.5rem;
}
div[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
}
.conf-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.conf-high {
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.45);
}
.conf-low {
    background: rgba(245, 158, 11, 0.16);
    color: #f59e0b;
    border: 1px solid rgba(245, 158, 11, 0.45);
}
.quiet-source {
    font-size: 0.75rem;
    opacity: 0.65;
    margin-top: 0.75rem;
}
</style>
"""


def _style_table(
    df: pd.DataFrame,
    low_conf_col: str | None = None,
) -> "pd.io.formats.style.Styler":
    """Apply slate-800 theme styling (with subtle amber highlight for low-confidence rows)."""
    styler = df.style.set_properties(
        **{
            "background-color": "#1e293b",
            "color": "#e2e8f0",
            "border-color": "#334155",
        }
    )
    if low_conf_col and low_conf_col in df.columns:
        def _highlight_row(row: pd.Series) -> list[str]:
            if bool(row[low_conf_col]):
                return ["background-color: rgba(245, 158, 11, 0.14); color: #fde68a"] * len(row)
            return [""] * len(row)

        styler = styler.apply(_highlight_row, axis=1)
    return styler


@st.cache_resource(show_spinner=False)
def _load_calibration_and_ratios() -> tuple[dict, dict]:
    """Load calibration JSON and buy-ratio artifact without unpickling sklearn trees."""
    cal = predict_mod.load_calibration_artifact()
    ratios = predict_mod.load_buy_ratios()
    return cal, ratios


@st.cache_resource(show_spinner=False)
def _try_load_model_bundle() -> dict | None:
    """Load saved model bundle, returning None if missing or incompatible with installed scikit-learn."""
    try:
        return predict_mod.load_model_bundle()
    except (TypeError, ValueError, AttributeError, ModuleNotFoundError, FileNotFoundError, OSError, EOFError):
        return None


@st.cache_resource(show_spinner=False)
def _load_bundle_and_ratios() -> tuple[dict, dict, dict]:
    """Load saved model bundle, calibration JSON, and buy-ratio artifact."""
    bundle = predict_mod.load_model_bundle()
    cal, ratios = _load_calibration_and_ratios()
    return bundle, cal, ratios


@st.cache_data(show_spinner=False)
def _load_static_artifacts() -> dict[str, object]:
    """Load precomputed CSV/JSON artifacts shipped in FULL_CODE/ and submission/."""
    out: dict[str, object] = {}
    sub_path = ROOT_DIR / "submission" / "R4_predictions.csv"
    out["submission_df"] = pd.read_csv(sub_path, dtype={"sku_id": str}) if sub_path.is_file() else None

    for key, path in (
        ("buy_df", CODE_DIR / "buy.csv"),
        ("explanations_df", CODE_DIR / "explanations.csv"),
        ("least_conf_df", CODE_DIR / "least_confident_10.csv"),
        ("uncertainty_detail_df", CODE_DIR / "outputs" / "uncertainty_detail.csv"),
        ("baseline_dev_df", CODE_DIR / "artifacts" / "baseline" / "R4_dev_predictions.csv"),
        ("model_dev_df", CODE_DIR / "artifacts" / "R4_dev_predictions.csv"),
    ):
        out[key] = pd.read_csv(path, dtype={"sku_id": str}) if path.is_file() else None

    metrics_path = CODE_DIR / "artifacts" / "metrics_final.json"
    out["metrics_final"] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    )
    return out


@st.cache_data(show_spinner=False)
def _run_live_data_or_fallback(data_dir_str: str) -> dict[str, object]:
    """Load live data from DATA_DIR when present, falling back cleanly to committed artifacts."""
    data_dir = Path(data_dir_str)
    static = _load_static_artifacts()
    cal, ratios = _load_calibration_and_ratios()

    new_skus_path = data_dir / "new_skus.csv"
    if new_skus_path.is_file():
        new_skus_df = data_mod.load_new_skus(new_skus_path)
        raw_new = pd.read_csv(new_skus_path, dtype={"sku_id": str})
        raw_new["sku_id"] = raw_new["sku_id"].astype(str).str.strip()
        if "sku_name" in raw_new.columns and "sku_name" not in new_skus_df.columns:
            new_skus_df = new_skus_df.merge(
                raw_new[["sku_id", "sku_name"]].drop_duplicates("sku_id"),
                on="sku_id",
                how="left",
            )
        if data_dir.parent.name == "pack":
            src_label = f"{data_dir.parent.name}/{data_dir.name}"
        else:
            src_label = data_dir.name or str(data_dir)
        bundle = _try_load_model_bundle()
        if bundle is not None:
            preds_df, details_df = predict_mod.predict_with_details(
                new_skus_df=new_skus_df,
                model_bundle=bundle,
                calibration_offset=float(cal["offset"]),
                mode=MODE,
                expected_skus=len(new_skus_df),
            )
            source_mode = f"Live inference ({src_label})"
        else:
            preds_df = static["submission_df"]
            details_df = None
            source_mode = f"Precomputed artifacts + {src_label} data"
    else:
        new_skus_df = None
        preds_df = static["submission_df"]
        details_df = None
        source_mode = "Precomputed artifacts (submission/R4_predictions.csv)"

    # Optional full-150 uncertainty breakdown when history CSVs are available in DATA_DIR
    unc_scores_df = None
    hist_path = data_dir / "sku_attributes_history.csv"
    sales_path = data_dir / "weekly_sales_history.csv"
    if new_skus_df is not None and hist_path.is_file() and sales_path.is_file() and preds_df is not None:
        raw_hist = pd.read_csv(hist_path, dtype={"sku_id": str})
        raw_sales = pd.read_csv(sales_path, dtype={"sku_id": str})
        unc_scores_df, _ = uncertainty.unsure_score(
            new_skus_df=new_skus_df,
            history_df=raw_hist,
            weekly_sales_df=raw_sales,
            predictions_df=preds_df,
        )

    dev_truth_path = data_dir / "dev_truth.csv"
    truth_df = compare_models.load_truth(dev_truth_path) if dev_truth_path.is_file() else None

    return {
        "source_mode": source_mode,
        "new_skus_df": new_skus_df,
        "preds_df": preds_df,
        "details_df": details_df,
        "unc_scores_df": unc_scores_df,
        "truth_df": truth_df,
        "cal": cal,
        "ratios": ratios,
        **static,
    }


def _build_sku_summary(ctx: dict[str, object]) -> tuple[pd.DataFrame, bool]:
    """Assemble one row per SKU with reconciled P50, buy quantity, confidence, and attributes."""
    preds_df: pd.DataFrame | None = ctx["preds_df"]  # type: ignore[assignment]
    buy_df: pd.DataFrame | None = ctx["buy_df"]  # type: ignore[assignment]
    details_df: pd.DataFrame | None = ctx["details_df"]  # type: ignore[assignment]
    new_skus_df: pd.DataFrame | None = ctx["new_skus_df"]  # type: ignore[assignment]
    unc_scores_df: pd.DataFrame | None = ctx["unc_scores_df"]  # type: ignore[assignment]
    ratios: dict = ctx["ratios"]  # type: ignore[assignment]

    if preds_df is None or preds_df.empty:
        return pd.DataFrame(), False

    agg = (
        preds_df.groupby("sku_id", as_index=False)
        .agg(
            p10_total=("p10", "sum"),
            p50_total=("p50", "sum"),
            p90_total=("p90", "sum"),
        )
    )

    p50_reconciled = True
    if buy_df is not None and not buy_df.empty:
        merged_check = agg[["sku_id", "p50_total"]].merge(
            buy_df[["sku_id", "p50_total"]], on="sku_id", suffixes=("_pred", "_buy")
        )
        diff = abs(float(agg["p50_total"].sum()) - float(buy_df["p50_total"].sum()))
        p50_reconciled = len(merged_check) == len(agg) and diff <= 1.0
        agg = agg.merge(
            buy_df[["sku_id", "buy_qty", "ratio_used", "is_low_conf"]],
            on="sku_id",
            how="left",
        )
    else:
        ref = ratios["reference"]
        g_ratio = float(ref["global_quantile"])
        lc_ratio = float(ref["low_conf_quantile"])
        if details_df is not None:
            lc_map = details_df.groupby("sku_id")["is_low_conf"].first().astype(bool)
            agg["is_low_conf"] = agg["sku_id"].map(lc_map).fillna(False)
        else:
            agg["is_low_conf"] = False
        agg["ratio_used"] = np.where(agg["is_low_conf"], lc_ratio, g_ratio)
        agg["buy_qty"] = np.round(agg["ratio_used"] * agg["p50_total"]).astype(int)

    if new_skus_df is not None:
        attr_cols = [c for c in ("sku_id", "sku_name", "category", "sub_category", "price_band", "brand_tier", "launch_month") if c in new_skus_df.columns]
        agg = agg.merge(new_skus_df[attr_cols].drop_duplicates("sku_id"), on="sku_id", how="left")

    if unc_scores_df is not None:
        agg = agg.merge(
            unc_scores_df[["sku_id", "unsure_score", "distance", "disagreement", "range_width", "unseen"]],
            on="sku_id",
            how="left",
        )
    elif ctx["least_conf_df"] is not None:
        lc_df: pd.DataFrame = ctx["least_conf_df"]  # type: ignore[assignment]
        agg = agg.merge(lc_df[["sku_id", "unsure_score", "reason"]], on="sku_id", how="left")

    return agg, p50_reconciled


def _reconcile_dev_costs(
    truth_df: pd.DataFrame,
    baseline_dev_df: pd.DataFrame,
    model_dev_df: pd.DataFrame,
) -> dict[str, object]:
    """Compute baseline vs model metrics and verify strict SKU/week reconciliation before showing costs."""
    base_clean = compare_models.validate_submission(baseline_dev_df)
    model_clean = compare_models.validate_submission(model_dev_df)

    base_metrics = compare_models.score(base_clean, truth_df)
    model_metrics = compare_models.score(model_clean, truth_df)

    actuals = truth_df.groupby(["sku_id", "week_number"], as_index=False)["actual_units"].sum()
    truth_ids = set(actuals["sku_id"].astype(str))
    base_ids = set(base_clean["sku_id"].astype(str))
    model_ids = set(model_clean["sku_id"].astype(str))

    costs_reconciled = False
    baseline_cost = None
    model_cost = None
    if truth_ids == base_ids == model_ids and len(actuals) == len(base_clean) == len(model_clean):
        m_base = actuals.merge(base_clean, on=["sku_id", "week_number"], how="inner", validate="one_to_one")
        m_mod = actuals.merge(model_clean, on=["sku_id", "week_number"], how="inner", validate="one_to_one")
        if len(m_base) == len(actuals) and len(m_mod) == len(actuals):
            qb = decision.buy_from_band(m_base["p10"], m_base["p90"])
            qm = decision.buy_from_band(m_mod["p10"], m_mod["p90"])
            baseline_cost = float(
                np.maximum(m_base["actual_units"].to_numpy() - qb, 0).sum() * CU
                + np.maximum(qb - m_base["actual_units"].to_numpy(), 0).sum() * CO
            )
            model_cost = float(
                np.maximum(m_mod["actual_units"].to_numpy() - qm, 0).sum() * CU
                + np.maximum(qm - m_mod["actual_units"].to_numpy(), 0).sum() * CO
            )
            costs_reconciled = bool(np.isfinite(baseline_cost) and np.isfinite(model_cost))

    return {
        "n_skus": len(truth_ids),
        "baseline_metrics": base_metrics,
        "model_metrics": model_metrics,
        "costs_reconciled": costs_reconciled,
        "baseline_cost": baseline_cost,
        "model_cost": model_cost,
    }


PLAIN_COLUMNS = {
    "sku_id": st.column_config.TextColumn("SKU"),
    "sku_name": st.column_config.TextColumn("Product", width="large"),
    "category": st.column_config.TextColumn("Category"),
    "sub_category": st.column_config.TextColumn("Sub-category"),
    "price_band": st.column_config.TextColumn("Price band"),
    "brand_tier": st.column_config.TextColumn("Brand tier"),
    "launch_month": st.column_config.NumberColumn("Launch month", format="%d"),
    "p10_total": st.column_config.NumberColumn("Low estimate", format="%,.0f"),
    "p50_total": st.column_config.NumberColumn("Expected units", format="%,.0f"),
    "p90_total": st.column_config.NumberColumn("High estimate", format="%,.0f"),
    "buy_qty": st.column_config.NumberColumn("Recommended buy", format="%,d"),
    "is_low_conf": st.column_config.CheckboxColumn("Needs a closer look"),
    "unsure_score": st.column_config.NumberColumn("Uncertainty score (0-100)", format="%.1f"),
    "reason": st.column_config.TextColumn("Why", width="large"),
}
COMPONENT_NAMES = {
    "distance": "Closest past products are far from it",
    "disagreement": "Similar past products sold very different amounts",
    "range_width": "Forecast range is wide",
    "unseen": "Colour or material never sold before",
}


def _plain_values(df: pd.DataFrame) -> pd.DataFrame:
    """Display copy with readable category values (t_shirts -> t shirts)."""
    out = df.copy()
    for col in ("category", "sub_category", "price_band", "brand_tier"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: v.replace("_", " ") if isinstance(v, str) else v)
    return out


@st.cache_data(show_spinner=False)
def _launch_dates(data_dir_str: str) -> dict[str, str]:
    """launch_date per SKU from new_skus.csv in the data folder ({} when it is not there)."""
    path = Path(data_dir_str) / "new_skus.csv"
    if not path.is_file():
        return {}
    raw = pd.read_csv(path, dtype={"sku_id": str})
    if "launch_date" not in raw.columns:
        return {}
    raw["sku_id"] = raw["sku_id"].astype(str).str.strip()
    return {
        sku: str(pd.Timestamp(day).date())
        for sku, day in zip(raw["sku_id"], raw["launch_date"])
        if pd.notna(day)
    }


def _product_names(summary_df: pd.DataFrame, ctx: dict[str, object]) -> dict[str, str]:
    """sku_id -> product name from new_skus.csv, else outputs/uncertainty_detail.csv (top 10 only)."""
    names: dict[str, str] = {}
    unc_detail: pd.DataFrame | None = ctx["uncertainty_detail_df"]  # type: ignore[assignment]
    if unc_detail is not None and "sku_name" in unc_detail.columns:
        names.update({str(s): str(n) for s, n in zip(unc_detail["sku_id"], unc_detail["sku_name"]) if pd.notna(n)})
    if "sku_name" in summary_df.columns:
        names.update({str(s): str(n) for s, n in zip(summary_df["sku_id"], summary_df["sku_name"]) if pd.notna(n)})
    return names


def _product_label(sku: str, names: dict[str, str]) -> str:
    name = names.get(sku)
    return f"{name}  ({sku})" if name else sku


def _week_holiday_effect(week_start: str, p50: float, sub_category: object) -> tuple[list[str], float]:
    """(holidays, holiday_units) for one week, exactly as predict.predict_one() makes them:
    holiday_effects.week_flags() for the week's flags and calendar names, then
    predict._holiday_effect() for the average-lift units and flag labels, merged by
    predict._week_holiday_names(). ([], 0.0) when that can't be done (no launch date, missing
    module, pack or calendar)."""
    if not week_start:
        return [], 0.0
    try:
        import holiday_effects

        flags = holiday_effects.week_flags(week_start)
        units, labels = predict_mod._holiday_effect(p50, flags.get("flags", {}), str(sub_category or ""))
        return predict_mod._week_holiday_names(flags["holidays"], labels), float(units)
    except Exception:  # missing module, pack, calendar or data folder: no holiday shown
        return [], 0.0


def _sku_confidence(sku: str, row: pd.Series, summary_df: pd.DataFrame, ctx: dict[str, object]) -> dict:
    """CONTRACTS 9.2 confidence dict for an existing SKU, from the committed files.

    Level: from the uncertainty score's percentile among all products (thirds, as
    uncertainty.score_one does) when every product has a score; otherwise Low for products
    flagged for a closer look or in the 10 least-confident list, High for the rest.
    """
    unc_detail: pd.DataFrame | None = ctx["uncertainty_detail_df"]  # type: ignore[assignment]
    lc_df: pd.DataFrame | None = ctx["least_conf_df"]  # type: ignore[assignment]
    unc_scores: pd.DataFrame | None = ctx["unc_scores_df"]  # type: ignore[assignment]
    score = float(row["unsure_score"]) if "unsure_score" in row.index and pd.notna(row["unsure_score"]) else None

    reasons: list[str] = []
    if unc_detail is not None and sku in set(unc_detail["sku_id"]):
        u_row = unc_detail[unc_detail["sku_id"] == sku].iloc[0]
        reasons = [str(u_row[c]) for c in ("reason_1", "reason_2") if c in u_row.index and pd.notna(u_row[c])]
    elif unc_scores is not None and {"reason_1", "reason_2"} <= set(unc_scores.columns) and sku in set(unc_scores["sku_id"]):
        u_row = unc_scores[unc_scores["sku_id"] == sku].iloc[0]
        reasons = [str(u_row["reason_1"]), str(u_row["reason_2"])]
    elif lc_df is not None and sku in set(lc_df["sku_id"]):
        reasons = [p.strip() for p in str(lc_df[lc_df["sku_id"] == sku].iloc[0]["reason"]).split(";") if p.strip()]

    is_low = bool(row["is_low_conf"])
    in_top10 = lc_df is not None and sku in set(lc_df["sku_id"])
    if "unsure_score" in summary_df.columns and summary_df["unsure_score"].notna().all() and score is not None:
        pct = float((summary_df["unsure_score"] < score).mean() * 100.0)
        level = "Low" if pct >= 200.0 / 3.0 else "Medium" if pct >= 100.0 / 3.0 else "High"
    else:
        level = "Low" if (is_low or in_top10) else "High"
    if not reasons:
        reasons = (
            ["Its 5 most similar past products are less alike than for most launches"]
            if is_low
            else ["Its 5 most similar past products are a close match"]
        )
    return {"score": score if score is not None else float("nan"), "level": level, "reasons": reasons[:2]}


def _sku_result(sku: str, summary_df: pd.DataFrame, ctx: dict[str, object], launch_dates: dict[str, str]) -> dict:
    """A CONTRACTS-9.3-shaped result for an existing SKU built from the committed files:
    submission predictions (weeks, total), buy.csv (buy), explanations.csv (drivers),
    uncertainty_detail.csv / least_confident_10.csv (confidence) and holiday_effects (holidays).
    Works offline: anything missing is simply left out."""
    row = summary_df[summary_df["sku_id"] == sku].iloc[0]
    preds_df: pd.DataFrame = ctx["preds_df"]  # type: ignore[assignment]
    sku_weeks = preds_df[preds_df["sku_id"] == sku].sort_values("week_number")

    launch = launch_dates.get(sku)
    product: dict[str, object] = {"sku_id": sku}
    new_skus_df: pd.DataFrame | None = ctx["new_skus_df"]  # type: ignore[assignment]
    unc_detail: pd.DataFrame | None = ctx["uncertainty_detail_df"]  # type: ignore[assignment]
    if new_skus_df is not None and sku in set(new_skus_df["sku_id"]):
        product.update(new_skus_df[new_skus_df["sku_id"] == sku].iloc[0].to_dict())
    elif unc_detail is not None and sku in set(unc_detail["sku_id"]):
        u_row = unc_detail[unc_detail["sku_id"] == sku].iloc[0]
        product.update({c: u_row[c] for c in ("sku_name", "category", "sub_category", "price_band", "colour", "material")})
    if launch:
        product["launch_date"] = launch

    weeks = []
    for wk in sku_weeks.itertuples(index=False):
        n = int(wk.week_number)
        start = str((pd.Timestamp(launch) + pd.Timedelta(weeks=n - 1)).date()) if launch else ""
        p50 = float(wk.p50)
        hol, units = _week_holiday_effect(start, p50, product.get("sub_category"))
        weeks.append({
            "week": n, "week_start": start,
            "p10": float(wk.p10), "p50": p50, "p90": float(wk.p90),
            "holidays": hol,
            "holiday_units": units,
        })

    drivers: list[dict] = []
    exp_df: pd.DataFrame | None = ctx["explanations_df"]  # type: ignore[assignment]
    if exp_df is not None and sku in set(exp_df["sku_id"]):
        erow = exp_df[exp_df["sku_id"] == sku].iloc[0]
        for idx in range(1, 6):
            name = erow.get(f"driver_{idx}_name")
            if pd.notna(name):
                drivers.append({
                    "feature": str(name),
                    "label": explain.plain_label(name),
                    "units": float(erow[f"driver_{idx}_units"]),
                })

    return {
        "product": product,
        "weeks": weeks,
        "total": {q: float(sku_weeks[q].sum()) for q in ("p10", "p50", "p90")},
        "buy": {
            "qty": int(row["buy_qty"]),
            "ratio": float(row["ratio_used"]),
            "low_conf": bool(row["is_low_conf"]),
        },
        "neighbours": [],
        "confidence": _sku_confidence(sku, row, summary_df, ctx),
        "drivers": drivers,
        "warnings": [],
        "holiday_source": "average lift",
    }


def _headline_metrics(filtered_summary: pd.DataFrame, total_products: int) -> None:
    # Drawn here rather than with ui_theme.metric_row() so the "of N in total" note has no arrow.
    metrics = [
        {"label": "Products forecast", "value": f"{len(filtered_summary):,}", "delta": f"of {total_products:,} in total"},
        {"label": "Expected 8-week units", "value": f"{filtered_summary['p50_total'].sum():,.0f}"},
        {"label": "Recommended buy", "value": f"{int(filtered_summary['buy_qty'].sum()):,}"},
        {"label": "Products needing a closer look", "value": f"{int(filtered_summary['is_low_conf'].sum()):,}"},
    ]
    for column, metric in zip(st.columns(len(metrics)), metrics):
        with column:
            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
                delta_color="off",
                delta_arrow="off",
            )


def _render_overview_tab(
    filtered_summary: pd.DataFrame,
    total_products: int,
    names: dict[str, str],
    ctx: dict[str, object],
    p50_reconciled: bool,
) -> None:
    """Headline numbers, the 10 least-confident products, the category chart, all products,
    and the accuracy check at the bottom."""
    _headline_metrics(filtered_summary, total_products)

    st.subheader("10 products that need a closer look")
    least_conf_df: pd.DataFrame | None = ctx["least_conf_df"]  # type: ignore[assignment]
    if least_conf_df is not None and not least_conf_df.empty:
        lc_view = least_conf_df.copy()
        lc_view.insert(1, "sku_name", lc_view["sku_id"].map(names))
        st.dataframe(
            _style_table(lc_view, low_conf_col="is_low_conf"),
            width="stretch",
            hide_index=True,
            column_config=PLAIN_COLUMNS,
        )
    else:
        st.caption("The list of least-confident products (least_confident_10.csv) was not found.")

    has_cats = "category" in filtered_summary.columns and filtered_summary["category"].notna().any()
    n_cats = int(filtered_summary["category"].dropna().nunique()) if (not filtered_summary.empty and has_cats) else 0
    cat_word = "category" if n_cats == 1 else "categories"
    st.subheader(f"By category ({n_cats} {cat_word})")
    if filtered_summary.empty:
        st.info("No products match the filters.")
    elif has_cats:
        cat_df = (
            _plain_values(filtered_summary)
            .groupby("category", as_index=False)
            .agg(products=("sku_id", "count"), expected=("p50_total", "sum"), recommended=("buy_qty", "sum"))
            .rename(columns={"expected": "Expected units", "recommended": "Recommended buy"})
        )
        cat_chart = (
            alt.Chart(
                cat_df.melt(
                    id_vars=["category", "products"],
                    value_vars=["Expected units", "Recommended buy"],
                    var_name="series",
                    value_name="units",
                )
            )
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("category:N", title="Category"),
                y=alt.Y("units:Q", title="Units over 8 weeks"),
                xOffset="series:N",
                color=alt.Color(
                    "series:N",
                    title=None,
                    scale=alt.Scale(domain=["Expected units", "Recommended buy"], range=["#60a5fa", "#10b981"]),
                ),
                tooltip=[
                    alt.Tooltip("category:N", title="Category"),
                    alt.Tooltip("products:Q", title="Products"),
                    alt.Tooltip("series:N", title="Measure"),
                    alt.Tooltip("units:Q", title="Units", format=",.0f"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(cat_chart, width="stretch")
    else:
        st.caption("The category breakdown appears when the product list (new_skus.csv) is available.")

    if not filtered_summary.empty:
        with st.expander("All products"):
            display_cols = [
                c
                for c in ("sku_id", "sku_name", "category", "sub_category", "price_band", "p10_total",
                          "p50_total", "p90_total", "buy_qty", "is_low_conf", "unsure_score")
                if c in filtered_summary.columns
            ]
            st.dataframe(
                _style_table(_plain_values(filtered_summary[display_cols]), low_conf_col="is_low_conf"),
                width="stretch",
                hide_index=True,
                column_config=PLAIN_COLUMNS,
            )

    with st.expander("How accurate is this?"):
        _render_accuracy(ctx, p50_reconciled)


def _weekly_chart(result: dict) -> alt.LayerChart:
    """Weekly expected units with the likely range, holiday weeks shaded and labelled."""
    weeks = pd.DataFrame(result["weeks"])
    weeks["Week"] = weeks["week"].map(lambda n: f"Week {n}")
    weeks["Holiday"] = weeks["holidays"].map(lambda h: ", ".join(h))
    order = list(weeks["Week"])
    x = alt.X("Week:O", sort=order, title="Week after launch")
    layers = []
    hol = weeks[weeks["Holiday"] != ""]
    if not hol.empty:
        layers.append(
            alt.Chart(hol).mark_rect(opacity=0.18, color="#f59e0b").encode(
                x=x, tooltip=[alt.Tooltip("Holiday:N", title="Holiday")]
            )
        )
        layers.append(
            alt.Chart(hol).mark_text(baseline="top", dy=4, color="#f59e0b", fontWeight="bold").encode(
                x=x, y=alt.value(0), text="Holiday:N"
            )
        )
    tooltip = [
        alt.Tooltip("Week:O", title="Week"),
        alt.Tooltip("p50:Q", title="Expected units", format=",.0f"),
        alt.Tooltip("p10:Q", title="Low estimate", format=",.0f"),
        alt.Tooltip("p90:Q", title="High estimate", format=",.0f"),
    ]
    layers.append(
        alt.Chart(weeks).mark_area(opacity=0.22, color="#3b82f6").encode(
            x=x, y=alt.Y("p10:Q", title="Units"), y2="p90:Q", tooltip=tooltip
        )
    )
    layers.append(
        alt.Chart(weeks).mark_line(point=True, strokeWidth=2.5, color="#2563eb").encode(
            x=x, y="p50:Q", tooltip=tooltip
        )
    )
    return alt.layer(*layers).properties(height=300)


def _render_product_details_tab(
    selected_sku: str,
    summary_df: pd.DataFrame,
    names: dict[str, str],
    ctx: dict[str, object],
    launch_dates: dict[str, str],
) -> None:
    """Plain statements first, then the weekly chart; the technical breakdown behind a toggle."""
    result = _sku_result(selected_sku, summary_df, ctx, launch_dates)
    text = explain.explain_text(result)
    st.subheader(names.get(selected_sku, selected_sku))
    if selected_sku in names:
        st.caption(f"SKU {selected_sku}")
    ui_theme.statement_block(
        "What to expect",
        [text["headline"], text["range"], *text["reasons"], text["confidence"], text["buy"], text["holiday"]],
    )

    st.markdown("#### Week by week")
    st.altair_chart(_weekly_chart(result), width="stretch")
    if not launch_dates:
        st.caption("Holiday weeks are shown when the product list with launch dates (new_skus.csv) is available.")

    if st.toggle("Show details", value=False):
        _render_product_breakdown(selected_sku, summary_df, ctx, result)


def _render_product_breakdown(selected_sku: str, summary_df: pd.DataFrame, ctx: dict[str, object], result: dict) -> None:
    """How the expected units add up, what drives the uncertainty, and the weekly table."""
    sku_meta = summary_df[summary_df["sku_id"] == selected_sku].iloc[0]
    st.markdown("#### How the expected units add up")
    exp_df: pd.DataFrame | None = ctx["explanations_df"]  # type: ignore[assignment]
    if exp_df is not None and selected_sku in set(exp_df["sku_id"]):
        erow = exp_df[exp_df["sku_id"] == selected_sku].iloc[0]
        parts = [
            {"Part": "Sales of similar past products (half of the forecast)", "Units": float(erow["analogue_blend_units"])},
            {"Part": "Typical starting point for any product", "Units": float(erow["base_units"])},
        ]
        for idx in range(1, 6):
            parts.append({
                "Part": f"#{idx}: {explain.plain_label(erow[f'driver_{idx}_name'])}",
                "Units": float(erow[f"driver_{idx}_units"]),
            })
        parts.append({"Part": "All other factors", "Units": float(erow["other_drivers_units"])})
        parts_df = pd.DataFrame(parts)
        parts_df["Direction"] = np.where(parts_df["Units"] >= 0, "Adds", "Takes away")
        st.altair_chart(
            alt.Chart(parts_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Units:Q", title="Units over 8 weeks"),
                y=alt.Y("Part:N", sort=None, title=None),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(domain=["Adds", "Takes away"], range=["#10b981", "#ef4444"]),
                    legend=None,
                ),
                tooltip=["Part", alt.Tooltip("Units:Q", format=",.0f")],
            )
            .properties(height=280),
            width="stretch",
        )
        st.caption(
            f"The parts add up to {float(parts_df['Units'].sum()):,.0f} units, "
            f"the expected {float(erow['p50_total']):,.0f} units."
        )
    else:
        st.caption("The breakdown needs explanations.csv.")

    st.markdown("#### What makes this forecast less certain")
    unc_detail_df: pd.DataFrame | None = ctx["uncertainty_detail_df"]  # type: ignore[assignment]
    comp_source = None
    if unc_detail_df is not None and selected_sku in set(unc_detail_df["sku_id"]):
        comp_source = unc_detail_df[unc_detail_df["sku_id"] == selected_sku].iloc[0]
    elif "distance" in sku_meta.index and pd.notna(sku_meta["distance"]):
        comp_source = sku_meta
    if comp_source is not None:
        comp_df = pd.DataFrame(
            {"Signal": list(COMPONENT_NAMES.values()), "Score": [float(comp_source[c]) for c in COMPONENT_NAMES]}
        )
        st.altair_chart(
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusEnd=4, color="#f59e0b")
            .encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Strength (0 to 1)"),
                y=alt.Y("Signal:N", sort=None, title=None),
                tooltip=["Signal", alt.Tooltip("Score:Q", format=".2f")],
            )
            .properties(height=180),
            width="stretch",
        )
    else:
        st.caption(
            "These signals are shown for the 10 least-confident products, or for every product when "
            "the history files are available."
        )

    weeks_view = pd.DataFrame(result["weeks"])[["week", "p10", "p50", "p90"]]
    st.dataframe(
        weeks_view,
        width="stretch",
        hide_index=True,
        column_config={
            "week": st.column_config.NumberColumn("Week", format="%d"),
            "p10": st.column_config.NumberColumn("Low estimate", format="%,.0f"),
            "p50": st.column_config.NumberColumn("Expected units", format="%,.0f"),
            "p90": st.column_config.NumberColumn("High estimate", format="%,.0f"),
        },
    )


def _render_buy_plan_tab(
    selected_sku: str,
    summary_df: pd.DataFrame,
    names: dict[str, str],
    ctx: dict[str, object],
    launch_dates: dict[str, str],
) -> None:
    """Recommended buy with the plain buy sentence, manual override log, and CSV download."""
    if "override_history" not in st.session_state:
        st.session_state.override_history = []

    sku_row = summary_df[summary_df["sku_id"] == selected_sku].iloc[0]
    recommended = int(sku_row["buy_qty"])
    p50_val = float(sku_row["p50_total"])
    text = explain.explain_text(_sku_result(selected_sku, summary_df, ctx, launch_dates))

    st.subheader(names.get(selected_sku, selected_sku))
    ui_theme.statement_block("Buy plan", [text["buy"]])
    ui_theme.metric_row([
        {"label": "Recommended buy for this product", "value": f"{recommended:,} units"},
        {"label": "Expected units for this product", "value": f"{p50_val:,.0f} units"},
        {"label": "Extra cover added", "value": "Yes" if bool(sku_row["is_low_conf"]) else "No"},
    ])

    override_qty = st.number_input(
        "Your purchase quantity",
        min_value=0,
        value=recommended,
        step=1,
        key=f"override_{selected_sku}",
    )

    if st.button("Save quantity override", type="primary"):
        st.session_state.override_history.append(
            {
                "SKU": selected_sku,
                "Recommended": recommended,
                "Your quantity": int(override_qty),
                "Difference": int(override_qty) - recommended,
            }
        )
        st.session_state.override_history = st.session_state.override_history[-10:]
        st.success(f"Override saved for {selected_sku}: {int(override_qty):,} units.")

    if st.session_state.override_history:
        st.markdown("#### Recent overrides")
        st.dataframe(_style_table(pd.DataFrame(st.session_state.override_history)), width="stretch", hide_index=True)
    else:
        st.info("No overrides saved in this session.")

    export_df = summary_df[["sku_id", "buy_qty", "p50_total", "ratio_used", "is_low_conf"]].copy()
    if st.session_state.override_history:
        latest = pd.DataFrame(st.session_state.override_history).drop_duplicates("SKU", keep="last")
        ov_map = dict(zip(latest["SKU"], latest["Your quantity"]))
        export_df["planner_buy_qty"] = export_df["sku_id"].map(ov_map).fillna(export_df["buy_qty"]).astype(int)
    else:
        export_df["planner_buy_qty"] = export_df["buy_qty"]

    st.download_button(
        "Download buy plan (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="buy_plan_with_overrides.csv",
        mime="text/csv",
    )


STOCK_COST_MODELS = ["Organisers' baseline", "Our model"]


def _stock_cost_chart(baseline_cost: float, model_cost: float) -> alt.LayerChart:
    """Two vertical bars (organisers' baseline, our model) with the cost printed above each.

    Fixed width: the chart sits in a collapsed expander, where a container-width chart is
    measured at almost no width (no visible bars, rotated and clipped labels)."""
    cost_df = pd.DataFrame({
        "Model": STOCK_COST_MODELS,
        "Cost": [float(baseline_cost), float(model_cost)],
    }).astype({"Model": str, "Cost": float})
    top = float(cost_df["Cost"].max()) * 1.15 or 1.0  # headroom for the labels above the bars
    base = alt.Chart(cost_df).encode(
        x=alt.X(
            "Model:N", sort=STOCK_COST_MODELS, title=None,
            axis=alt.Axis(labelAngle=0, labelLimit=0, labelFontSize=13),
        ),
        y=alt.Y(
            "Cost:Q", title="Stock cost on 107 held-back products",
            scale=alt.Scale(domain=[0.0, top], zero=True, nice=False),
            axis=alt.Axis(format=",.0f"),
        ),
    )
    bars = base.mark_bar(size=90, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        color=alt.Color(
            "Model:N", scale=alt.Scale(domain=STOCK_COST_MODELS, range=["#64748b", "#10b981"]), legend=None,
        ),
        tooltip=[alt.Tooltip("Model:N", title="Model"), alt.Tooltip("Cost:Q", title="Stock cost", format=",.0f")],
    )
    labels = base.mark_text(baseline="bottom", dy=-6, fontSize=13, fontWeight="bold", color="#e2e8f0").encode(
        text=alt.Text("Cost:Q", format=",.0f"),
    )
    return alt.layer(bars, labels).properties(width=440, height=260)


def _render_accuracy(ctx: dict[str, object], p50_reconciled: bool) -> None:
    """Dev holdout accuracy vs the organisers' baseline, and the strictly reconciled cost comparison."""
    truth_df: pd.DataFrame | None = ctx["truth_df"]  # type: ignore[assignment]
    baseline_dev_df: pd.DataFrame | None = ctx["baseline_dev_df"]  # type: ignore[assignment]
    model_dev_df: pd.DataFrame | None = ctx["model_dev_df"]  # type: ignore[assignment]
    metrics_final: dict | None = ctx["metrics_final"]  # type: ignore[assignment]

    reconciled_dev = None
    if truth_df is not None and baseline_dev_df is not None and model_dev_df is not None:
        reconciled_dev = _reconcile_dev_costs(truth_df, baseline_dev_df, model_dev_df)

    if reconciled_dev is not None:
        bm = reconciled_dev["baseline_metrics"]
        mm = reconciled_dev["model_metrics"]
        source_caption = "Checked live against dev_truth.csv: 107 past products held back from training."
    elif metrics_final is not None:
        bm = metrics_final["organizers_baseline_dev"]["metrics"]
        mm = metrics_final["dev_holdout"]["holdout_after"]
        source_caption = "From artifacts/metrics_final.json: 107 past products held back from training."
    else:
        st.caption("The accuracy check needs dev_truth.csv or artifacts/metrics_final.json.")
        return

    st.caption(source_caption)
    ui_theme.metric_row([
        {"label": "Forecast error (lower is better)", "value": f"{mm['wape']:.4f}",
         "delta": f"{bm['wape'] - mm['wape']:+.4f} better than the baseline"},
        {"label": "Sales inside our range", "value": f"{mm['coverage']:.2%}", "delta": f"target {TARGET_COVERAGE:.0%}"},
        {"label": "Competition score (higher is better)", "value": f"{mm['primary_score']:.4f}",
         "delta": f"{mm['primary_score'] - bm['primary_score']:+.4f} vs the baseline"},
    ])
    comp_tbl = pd.DataFrame(
        {
            "Measure": [
                "Forecast error (lower is better)",
                "Sales inside our range (target 80%)",
                "Competition score (higher is better)",
            ],
            "Organisers' baseline": [bm["wape"], bm["coverage"], bm["primary_score"]],
            "Our model": [mm["wape"], mm["coverage"], mm["primary_score"]],
        }
    )
    st.dataframe(
        _style_table(comp_tbl).format({"Organisers' baseline": "{:.4f}", "Our model": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Stock cost")
    st.caption("Cost weights are set in the sidebar.")
    if reconciled_dev is not None and reconciled_dev["costs_reconciled"] and p50_reconciled:
        bc = float(reconciled_dev["baseline_cost"])  # type: ignore[arg-type]
        mc = float(reconciled_dev["model_cost"])  # type: ignore[arg-type]
        ui_theme.metric_row([
            {"label": "Baseline Cost", "value": f"{bc:,.0f}"},
            {"label": "Our Model Cost", "value": f"{mc:,.0f}"},
            {"label": "Cost Reduction", "value": f"{bc - mc:,.0f}"},
        ])
        st.altair_chart(_stock_cost_chart(bc, mc), width="content")
    else:
        st.caption("The cost comparison is shown only when dev_truth.csv matches the same products and weeks exactly.")

    fig_dir = CODE_DIR / "artifacts" / "figures"
    figs = [
        ("Summary vs baseline", fig_dir / "summary_vs_baseline.png"),
        ("Range coverage before and after calibration", fig_dir / "coverage_before_after.png"),
        ("Range quality before and after calibration", fig_dir / "interval_score_before_after.png"),
    ]
    available_figs = [(label, path) for label, path in figs if path.is_file()]
    if available_figs:
        st.markdown("#### Charts")
        cols = st.columns(len(available_figs))
        for col, (label, path) in zip(cols, available_figs):
            col.image(str(path), caption=label, width="stretch")


def main() -> None:
    """Render the New SKU Launch Demand Forecast dashboard."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("New SKU Launch Demand Forecast")
    st.caption("How many units each new product will sell in its first 8 weeks, and how many to buy")

    if os.environ.get("R4_DATA"):
        data_dir_str = os.environ["R4_DATA"]
    elif (data_mod.DATA_DIR / "new_skus.csv").is_file() or (data_mod.DATA_DIR / "dev_truth.csv").is_file():
        data_dir_str = str(data_mod.DATA_DIR)
    elif (ROOT_DIR / "pack" / "data" / "new_skus.csv").is_file():
        data_dir_str = str(ROOT_DIR / "pack" / "data")
    else:
        data_dir_str = str(data_mod.DATA_DIR)
    ctx = _run_live_data_or_fallback(data_dir_str)
    summary_df, p50_reconciled = _build_sku_summary(ctx)
    names = _product_names(summary_df, ctx) if not summary_df.empty else {}
    launch_dates = _launch_dates(data_dir_str)

    with st.sidebar:
        st.header("Controls")
        st.sidebar.markdown("**Filters**")

        filtered_summary = summary_df.copy()
        if not filtered_summary.empty:
            if "category" in filtered_summary.columns and filtered_summary["category"].notna().any():
                cats = ["All"] + sorted(filtered_summary["category"].dropna().unique().tolist())
                chosen_cat = st.selectbox(
                    "Category", cats, format_func=lambda c: c if c == "All" else str(c).replace("_", " ")
                )
                if chosen_cat != "All":
                    filtered_summary = filtered_summary[filtered_summary["category"] == chosen_cat]

            conf_filter = st.radio("Show", ["All products", "Confident", "Needs a closer look"], horizontal=False)
            if conf_filter == "Confident":
                filtered_summary = filtered_summary[~filtered_summary["is_low_conf"].astype(bool)]
            elif conf_filter == "Needs a closer look":
                filtered_summary = filtered_summary[filtered_summary["is_low_conf"].astype(bool)]

            st.sidebar.caption("If a filter leaves no products, clear it here.")
            st.sidebar.markdown("**Product**")
            sku_options = filtered_summary["sku_id"].tolist() or summary_df["sku_id"].tolist()
            selected_sku = st.selectbox(
                "Find a product (type to search)",
                sku_options,
                format_func=lambda s: _product_label(s, names),
            )
        else:
            st.sidebar.caption("If a filter leaves no products, clear it here.")
            selected_sku = ""

        st.sidebar.markdown("**Costs**")
        st.caption(f"Stockout cost = {CU}, Leftover cost = {CO}")
        st.markdown(
            f'<div class="quiet-source">Data source: {ctx["source_mode"]}</div>',
            unsafe_allow_html=True,
        )

    if summary_df.empty:
        st.error("No forecast predictions found in DATA_DIR or submission/R4_predictions.csv.")
        return

    active_summary = filtered_summary if not filtered_summary.empty else summary_df
    tab_overview, tab_product, tab_buy, tab_new, tab_holiday = st.tabs(
        ["Overview", "Product details", "Buy plan", "New product", "Holiday impact"]
    )

    with tab_overview:
        _render_overview_tab(filtered_summary, len(summary_df), names, ctx, p50_reconciled)

    with tab_product:
        _render_product_details_tab(selected_sku, active_summary, names, ctx, launch_dates)

    with tab_buy:
        _render_buy_plan_tab(selected_sku, active_summary, names, ctx, launch_dates)

    with tab_new:
        render_new_product_tab()

    with tab_holiday:
        render_holiday_tab()


if __name__ == "__main__":
    main()
