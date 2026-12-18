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


def _pretty_driver_label(name: str) -> str:
    """Format an encoded model feature name into a concise display label."""
    if name in explain.PLAIN_NAMES:
        return explain.PLAIN_NAMES[name]
    special = {
        "price_inr_scaled": "Price (relative to sub-category)",
        "marketing_spend_flag": "Marketing campaign flag",
        "launch_month_sin": "Launch month seasonality (sin)",
        "launch_month_cos": "Launch month seasonality (cos)",
        "week_number": "Week after launch",
    }
    if name in special:
        return special[name]
    for prefix, label in (
        ("sub_category_", "Sub-category"),
        ("category_", "Category"),
        ("brand_tier_", "Brand tier"),
        ("price_band_", "Price band"),
        ("colour_", "Colour"),
        ("material_", "Material"),
    ):
        if name.startswith(prefix):
            return f"{label}: {name[len(prefix):]}"
    return name.replace("_", " ")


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


def _render_overview_tab(
    filtered_summary: pd.DataFrame,
    least_conf_df: pd.DataFrame | None,
) -> None:
    """Render Top-10 uncertain SKUs (wired to least_confident_10.csv) and filtered portfolio view."""
    st.subheader("Top-10 Most Uncertain SKUs")
    if least_conf_df is not None and not least_conf_df.empty:
        lc_view = least_conf_df.copy()
        lc_chart = (
            alt.Chart(lc_view)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("unsure_score:Q", title="Uncertainty (0-100)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("sku_id:N", sort="-x", title=None),
                color=alt.Color(
                    "is_low_conf:N",
                    title="Low Confidence",
                    scale=alt.Scale(domain=[False, True], range=["#3b82f6", "#f59e0b"]),
                ),
                tooltip=[
                    alt.Tooltip("sku_id:N", title="SKU"),
                    alt.Tooltip("unsure_score:Q", title="Uncertainty", format=".1f"),
                    alt.Tooltip("p50_total:Q", title="Expected demand", format=",.0f"),
                    alt.Tooltip("is_low_conf:N", title="Low Conf"),
                    alt.Tooltip("reason:N", title="Reason"),
                ],
            )
            .properties(height=300)
        )
        col_chart, col_tbl = st.columns([1.05, 1.35])
        with col_chart:
            st.altair_chart(lc_chart, width="stretch")
        with col_tbl:
            st.dataframe(
                _style_table(lc_view, low_conf_col="is_low_conf"),
                width="stretch",
                hide_index=True,
                column_config={
                    "sku_id": st.column_config.TextColumn("SKU"),
                    "unsure_score": st.column_config.NumberColumn("Uncertainty", format="%.1f"),
                    "p50_total": st.column_config.NumberColumn("Expected demand", format="%,d"),
                    "is_low_conf": st.column_config.CheckboxColumn("Low Conf"),
                    "reason": st.column_config.TextColumn("Diagnostic Reason", width="large"),
                },
            )
    else:
        st.caption("FULL_CODE/least_confident_10.csv not found.")

    st.divider()
    st.subheader(f"Filtered Portfolio ({len(filtered_summary)} SKUs)")
    if filtered_summary.empty:
        st.info("No SKUs match the active filters.")
        return

    if "category" in filtered_summary.columns and filtered_summary["category"].notna().any():
        cat_df = (
            filtered_summary.groupby("category", as_index=False)
            .agg(skus=("sku_id", "count"), expected=("p50_total", "sum"), recommended=("buy_qty", "sum"))
            .rename(columns={"expected": "Expected demand", "recommended": "Recommended buy"})
        )
        cat_chart = (
            alt.Chart(
                cat_df.melt(
                    id_vars=["category", "skus"],
                    value_vars=["Expected demand", "Recommended buy"],
                    var_name="series",
                    value_name="units",
                )
            )
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("category:N", title="Category"),
                y=alt.Y("units:Q", title="Total 8-Week Units"),
                xOffset="series:N",
                color=alt.Color(
                    "series:N",
                    title="Metric",
                    scale=alt.Scale(domain=["Expected demand", "Recommended buy"], range=["#60a5fa", "#10b981"]),
                ),
                tooltip=["category", "skus", "series", alt.Tooltip("units:Q", format=",.0f")],
            )
            .properties(height=260)
        )
        st.altair_chart(cat_chart, width="stretch")

    display_cols = [
        c
        for c in (
            "sku_id",
            "sku_name",
            "category",
            "sub_category",
            "price_band",
            "p10_total",
            "p50_total",
            "p90_total",
            "ratio_used",
            "buy_qty",
            "is_low_conf",
            "unsure_score",
        )
        if c in filtered_summary.columns
    ]
    st.dataframe(
        _style_table(filtered_summary[display_cols], low_conf_col="is_low_conf"),
        width="stretch",
        hide_index=True,
        column_config={
            "p10_total": st.column_config.NumberColumn("8-Wk P10", format="%,.0f"),
            "p50_total": st.column_config.NumberColumn("Expected demand", format="%,.0f"),
            "p90_total": st.column_config.NumberColumn("8-Wk P90", format="%,.0f"),
            "ratio_used": st.column_config.NumberColumn("Ratio Used", format="%.4f"),
            "buy_qty": st.column_config.NumberColumn("Recommended buy", format="%,d"),
            "is_low_conf": st.column_config.CheckboxColumn("Low Conf"),
            "unsure_score": st.column_config.NumberColumn("Uncertainty", format="%.1f"),
        },
    )


def _render_sku_explorer_tab(
    selected_sku: str,
    summary_df: pd.DataFrame,
    ctx: dict[str, object],
) -> None:
    """Render weekly P10-P90 fan chart, confidence details, and SHAP decomposition for one SKU."""
    sku_meta = summary_df[summary_df["sku_id"] == selected_sku].iloc[0]
    preds_df: pd.DataFrame = ctx["preds_df"]  # type: ignore[assignment]
    sku_weeks = preds_df[preds_df["sku_id"] == selected_sku].sort_values("week_number").copy()

    details_df: pd.DataFrame | None = ctx["details_df"]  # type: ignore[assignment]
    if details_df is not None:
        d_sub = details_df[details_df["sku_id"] == selected_sku][["week_number", "analogue_blend"]]
        sku_weeks = sku_weeks.merge(d_sub, on="week_number", how="left")

    title_name = str(sku_meta["sku_name"]) if "sku_name" in sku_meta.index and pd.notna(sku_meta["sku_name"]) else selected_sku
    st.subheader(title_name)
    is_low = bool(sku_meta["is_low_conf"])
    pill_cls = "conf-low" if is_low else "conf-high"
    pill_txt = "Low Confidence" if is_low else "High Confidence"
    st.markdown(f'<span class="conf-pill {pill_cls}">{pill_txt}</span> &nbsp; `{selected_sku}`', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SKU expected demand (units)", f"{sku_meta['p50_total']:,.0f}")
    c2.metric("Calibrated P10–P90", f"{sku_meta['p10_total']:,.0f} – {sku_meta['p90_total']:,.0f}")
    c3.metric("SKU recommended buy (units)", f"{int(sku_meta['buy_qty']):,}", f"ratio {sku_meta['ratio_used']:.4f}")
    if "unsure_score" in sku_meta.index and pd.notna(sku_meta["unsure_score"]):
        c4.metric("SKU uncertainty", f"{float(sku_meta['unsure_score']):.1f} / 100")
    else:
        c4.metric("SKU uncertainty", "Not in top-10 risk")

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.markdown("#### 8-Week Demand Fan Chart (P10–P90 Band)")
        band = (
            alt.Chart(sku_weeks)
            .mark_area(opacity=0.22, color="#3b82f6")
            .encode(
                x=alt.X("week_number:O", title="Week After Launch"),
                y=alt.Y("p10:Q", title="Units"),
                y2="p90:Q",
            )
        )
        p50_line = (
            alt.Chart(sku_weeks)
            .mark_line(point=True, strokeWidth=2.5, color="#2563eb")
            .encode(
                x="week_number:O",
                y="p50:Q",
                tooltip=[
                    alt.Tooltip("week_number:O", title="Week"),
                    alt.Tooltip("p10:Q", format=",.1f"),
                    alt.Tooltip("p50:Q", format=",.1f"),
                    alt.Tooltip("p90:Q", format=",.1f"),
                ],
            )
        )
        layers = [band, p50_line]
        if "analogue_blend" in sku_weeks.columns and sku_weeks["analogue_blend"].notna().any():
            blend_line = (
                alt.Chart(sku_weeks)
                .mark_line(strokeDash=[5, 4], point=False, color="#f59e0b")
                .encode(
                    x="week_number:O",
                    y="analogue_blend:Q",
                    tooltip=[alt.Tooltip("analogue_blend:Q", title="Analogue Blend", format=",.1f")],
                )
            )
            layers.append(blend_line)
        st.altair_chart(alt.layer(*layers).properties(height=300), width="stretch")

        with st.expander("Weekly forecast table"):
            st.dataframe(
                _style_table(sku_weeks).format(
                    {col: "{:,.1f}" for col in ("p10", "p50", "p90", "analogue_blend") if col in sku_weeks.columns}
                ),
                width="stretch",
                hide_index=True,
            )

    with col_right:
        st.markdown("#### Confidence & Uncertainty")
        unc_detail_df: pd.DataFrame | None = ctx["uncertainty_detail_df"]  # type: ignore[assignment]
        lc_df: pd.DataFrame | None = ctx["least_conf_df"]  # type: ignore[assignment]
        if unc_detail_df is not None and selected_sku in set(unc_detail_df["sku_id"]):
            u_row = unc_detail_df[unc_detail_df["sku_id"] == selected_sku].iloc[0]
            comp_df = pd.DataFrame(
                {
                    "Component": ["Distance", "Disagreement", "Range Width", "Unseen Attrs"],
                    "Score": [u_row["distance"], u_row["disagreement"], u_row["range_width"], u_row["unseen"]],
                }
            )
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusEnd=4, color="#f59e0b")
                .encode(
                    x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Normalized Contribution (0-1)"),
                    y=alt.Y("Component:N", sort=None, title=None),
                    tooltip=["Component", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(height=180)
            )
            st.altair_chart(comp_chart, width="stretch")
            st.info(f"{u_row['reason_1']}. {u_row['reason_2']}.")
        elif "distance" in sku_meta.index and pd.notna(sku_meta["distance"]):
            comp_df = pd.DataFrame(
                {
                    "Component": ["Distance", "Disagreement", "Range Width", "Unseen Attrs"],
                    "Score": [sku_meta["distance"], sku_meta["disagreement"], sku_meta["range_width"], sku_meta["unseen"]],
                }
            )
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusEnd=4, color="#3b82f6")
                .encode(
                    x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Normalized Contribution (0-1)"),
                    y=alt.Y("Component:N", sort=None, title=None),
                )
                .properties(height=180)
            )
            st.altair_chart(comp_chart, width="stretch")
        elif lc_df is not None and selected_sku in set(lc_df["sku_id"]):
            st.info(str(lc_df[lc_df["sku_id"] == selected_sku].iloc[0]["reason"]))
        else:
            st.caption("Detailed per-component uncertainty bars are available for the top-10 uncertain SKUs or when history CSVs are loaded in data/ (or R4_DATA).")

    st.divider()
    st.markdown("#### Expected Demand Decomposition (Analogue Blend + Top SHAP Drivers)")
    exp_df: pd.DataFrame | None = ctx["explanations_df"]  # type: ignore[assignment]
    if exp_df is not None and selected_sku in set(exp_df["sku_id"]):
        erow = exp_df[exp_df["sku_id"] == selected_sku].iloc[0]
        parts = [
            {"Part": "Analogue blend (50% share)", "Units": float(erow["analogue_blend_units"])},
            {"Part": "Model baseline (50% GBDT intercept)", "Units": float(erow["base_units"])},
        ]
        for idx in range(1, 6):
            dname = str(erow[f"driver_{idx}_name"])
            dval = float(erow[f"driver_{idx}_units"])
            parts.append({"Part": f"SHAP #{idx}: {_pretty_driver_label(dname)}", "Units": dval})
        parts.append({"Part": "Other 107 features", "Units": float(erow["other_drivers_units"])})
        parts_df = pd.DataFrame(parts)
        parts_df["Direction"] = np.where(parts_df["Units"] >= 0, "Positive", "Negative")

        shap_chart = (
            alt.Chart(parts_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Units:Q", title="Expected demand contribution (units)"),
                y=alt.Y("Part:N", sort=None, title=None),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(domain=["Positive", "Negative"], range=["#10b981", "#ef4444"]),
                    legend=None,
                ),
                tooltip=["Part", alt.Tooltip("Units:Q", format=",.1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(shap_chart, width="stretch")
        parts_sum = float(parts_df["Units"].sum())
        st.caption(f"Parts total: {parts_sum:,.2f} units vs. Expected demand: {float(erow['p50_total']):,.2f} units.")
    else:
        st.caption("FULL_CODE/explanations.csv not found for SHAP decomposition.")


def _render_buy_override_tab(selected_sku: str, summary_df: pd.DataFrame) -> None:
    """Render buy-quantity recommendation, manual override log, and CSV download."""
    if "override_history" not in st.session_state:
        st.session_state.override_history = []

    sku_row = summary_df[summary_df["sku_id"] == selected_sku].iloc[0]
    recommended = int(sku_row["buy_qty"])
    p50_val = float(sku_row["p50_total"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Override baseline buy", f"{recommended:,} units")
    col2.metric("Override expected demand", f"{p50_val:,.0f} units")
    col3.metric("Buy Ratio Applied", f"{float(sku_row['ratio_used']):.4f}", "Low conf" if sku_row["is_low_conf"] else "Global")

    override_qty = st.number_input(
        "Enter planner purchase quantity",
        min_value=0,
        value=recommended,
        step=1,
        key=f"override_{selected_sku}",
    )

    if st.button("Save Quantity Override", type="primary"):
        st.session_state.override_history.append(
            {
                "SKU": selected_sku,
                "System Recommendation": recommended,
                "Manual Quantity": int(override_qty),
                "Difference": int(override_qty) - recommended,
            }
        )
        st.session_state.override_history = st.session_state.override_history[-10:]
        st.success(f"Override saved for {selected_sku}: {int(override_qty):,} units.")

    if st.session_state.override_history:
        st.subheader("Recent Quantity Overrides")
        ov_df = pd.DataFrame(st.session_state.override_history)
        st.dataframe(_style_table(ov_df), width="stretch", hide_index=True)
    else:
        st.info("No manual overrides recorded in this session.")

    export_df = summary_df[["sku_id", "buy_qty", "p50_total", "ratio_used", "is_low_conf"]].copy()
    if st.session_state.override_history:
        latest = pd.DataFrame(st.session_state.override_history).drop_duplicates("SKU", keep="last")
        ov_map = dict(zip(latest["SKU"], latest["Manual Quantity"]))
        export_df["planner_buy_qty"] = export_df["sku_id"].map(ov_map).fillna(export_df["buy_qty"]).astype(int)
    else:
        export_df["planner_buy_qty"] = export_df["buy_qty"]

    st.download_button(
        "Download Buy Plan CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="buy_plan_with_overrides.csv",
        mime="text/csv",
    )


def _render_benchmark_tab(ctx: dict[str, object], p50_reconciled: bool) -> None:
    """Render holdout WAPE/coverage/primary metrics and strictly reconciled cost comparison."""
    truth_df: pd.DataFrame | None = ctx["truth_df"]  # type: ignore[assignment]
    baseline_dev_df: pd.DataFrame | None = ctx["baseline_dev_df"]  # type: ignore[assignment]
    model_dev_df: pd.DataFrame | None = ctx["model_dev_df"]  # type: ignore[assignment]
    metrics_final: dict | None = ctx["metrics_final"]  # type: ignore[assignment]

    reconciled_dev = None
    if truth_df is not None and baseline_dev_df is not None and model_dev_df is not None:
        reconciled_dev = _reconcile_dev_costs(truth_df, baseline_dev_df, model_dev_df)

    st.subheader("107-SKU Dev Holdout vs Organizers' Baseline")
    if reconciled_dev is not None:
        bm = reconciled_dev["baseline_metrics"]
        mm = reconciled_dev["model_metrics"]
        source_caption = "Evaluated live against dev_truth.csv"
    elif metrics_final is not None:
        bm = metrics_final["organizers_baseline_dev"]["metrics"]
        mm = metrics_final["dev_holdout"]["holdout_after"]
        source_caption = "Loaded from FULL_CODE/artifacts/metrics_final.json"
    else:
        st.caption("The baseline comparison needs dev_truth.csv or artifacts/metrics_final.json.")
        return

    st.caption(source_caption)
    comp_tbl = pd.DataFrame(
        {
            "Metric": ["WAPE (lower is better)", "P10–P90 Coverage (target 80%)", "Primary Score (higher is better)"],
            "Organizers' Baseline": [bm["wape"], bm["coverage"], bm["primary_score"]],
            "Final Model": [mm["wape"], mm["coverage"], mm["primary_score"]],
        }
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Model WAPE", f"{mm['wape']:.4f}", f"{bm['wape'] - mm['wape']:+.4f} better vs baseline")
    c2.metric("Model Coverage", f"{mm['coverage']:.2%}", f"Target {TARGET_COVERAGE:.0%}")
    c3.metric("Primary Score", f"{mm['primary_score']:.4f}", f"{mm['primary_score'] - bm['primary_score']:+.4f} vs baseline")
    st.dataframe(
        _style_table(comp_tbl).format({"Organizers' Baseline": "{:.4f}", "Final Model": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Inventory Cost Analysis")
    st.caption(f"Unit cost weights: Stockout cost = {CU}, Leftover cost = {CO} (no currency assumed).")

    if reconciled_dev is not None and reconciled_dev["costs_reconciled"] and p50_reconciled:
        bc = float(reconciled_dev["baseline_cost"])  # type: ignore[arg-type]
        mc = float(reconciled_dev["model_cost"])  # type: ignore[arg-type]
        saved = bc - mc
        k1, k2, k3 = st.columns(3)
        k1.metric("Baseline Cost", f"{bc:,.0f}")
        k2.metric("Our Model Cost", f"{mc:,.0f}")
        k3.metric("Cost Reduction", f"{saved:,.0f}")

        cost_chart = (
            alt.Chart(pd.DataFrame({"Model": ["Organizers' Baseline", "Final Model"], "Cost": [bc, mc]}))
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Model:N", title=None),
                y=alt.Y("Cost:Q", title="Total Dev Holdout Cost (units * weight)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(domain=["Organizers' Baseline", "Final Model"], range=["#64748b", "#10b981"]),
                    legend=None,
                ),
                tooltip=["Model", alt.Tooltip("Cost:Q", format=",.0f")],
            )
            .properties(height=240)
        )
        st.altair_chart(cost_chart, width="stretch")
    else:
        st.caption("Cost comparison is displayed only when live dev_truth.csv ties out across identical SKUs and weeks.")

    fig_dir = CODE_DIR / "artifacts" / "figures"
    figs = [
        ("Summary vs Baseline", fig_dir / "summary_vs_baseline.png"),
        ("Coverage Before & After CQR", fig_dir / "coverage_before_after.png"),
        ("Interval Score Before & After CQR", fig_dir / "interval_score_before_after.png"),
    ]
    available_figs = [(label, path) for label, path in figs if path.is_file()]
    if available_figs:
        with st.expander("Diagnostic Figures"):
            cols = st.columns(len(available_figs))
            for col, (label, path) in zip(cols, available_figs):
                col.image(str(path), caption=label, width="stretch")


def main() -> None:
    """Render the New SKU Launch Demand Forecast dashboard."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("New SKU Launch Demand Forecast")
    st.caption("8-week cold-start demand forecasting, uncertainty diagnostics, and buy-quantity decisions")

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

    with st.sidebar:
        st.header("Controls")
        st.caption(f"Stockout cost = {CU}, Leftover cost = {CO}")

        filtered = summary_df.copy()
        if not filtered.empty:
            if "category" in filtered.columns and filtered["category"].notna().any():
                cats = ["All"] + sorted(filtered["category"].dropna().unique().tolist())
                chosen_cat = st.selectbox("Category", cats)
                if chosen_cat != "All":
                    filtered = filtered[filtered["category"] == chosen_cat]

            conf_filter = st.radio("Confidence", ["All", "High Confidence", "Low Confidence"], horizontal=False)
            if conf_filter == "High Confidence":
                filtered = filtered[~filtered["is_low_conf"].astype(bool)]
            elif conf_filter == "Low Confidence":
                filtered = filtered[filtered["is_low_conf"].astype(bool)]

            sku_options = filtered["sku_id"].tolist() or summary_df["sku_id"].tolist()
            selected_sku = st.selectbox("Inspect SKU", sku_options)
        else:
            selected_sku = ""

        st.markdown(
            f'<div class="quiet-source">Data source: {ctx["source_mode"]}</div>',
            unsafe_allow_html=True,
        )

    if summary_df.empty:
        st.error("No forecast predictions found in DATA_DIR or submission/R4_predictions.csv.")
        return

    metrics_final: dict | None = ctx["metrics_final"]  # type: ignore[assignment]
    primary_score = (
        f"{metrics_final['dev_holdout']['holdout_after']['primary_score']:.4f}"
        if metrics_final and "dev_holdout" in metrics_final
        else "—"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Forecasted SKUs", f"{len(filtered):,}", f"of {len(summary_df):,} total")
    k2.metric("Expected demand (units)", f"{filtered['p50_total'].sum():,.0f}")
    k3.metric("Recommended buy (units)", f"{int(filtered['buy_qty'].sum()):,}")
    k4.metric("Low-Confidence SKUs", f"{int(filtered['is_low_conf'].sum()):,}", f"Dev score {primary_score}")
    tab_overview, tab_sku, tab_buy, tab_bench, tab_new, tab_holiday = st.tabs(
        [
            "Portfolio Overview",
            "SKU Explorer",
            "Buy Override & Export",
            "Holdout & Costs",
            "New Product",
            "Holiday Impact",
        ]
    )

    with tab_overview:
        _render_overview_tab(filtered, ctx["least_conf_df"])

    with tab_sku:
        _render_sku_explorer_tab(selected_sku, summary_df, ctx)

    with tab_buy:
        _render_buy_override_tab(selected_sku, summary_df)

    with tab_bench:
        _render_benchmark_tab(ctx, p50_reconciled)

    with tab_new:
        render_new_product_tab()

    with tab_holiday:
        render_holiday_tab()


if __name__ == "__main__":
    main()