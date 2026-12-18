"""SHAP-based demand driver explanations for the P50 median model."""

from __future__ import annotations

import pandas as pd
import shap

from config import TOP_N_DRIVERS

PLAIN_NAMES = {
    "analogue_blend": "analogue blend (5 most similar past launches)",
    "brand_tier": "brand tier",
    "price_band": "price band",
    "season": "launch month seasonality",
    "marketing": "marketing campaign flag",
    "week": "week after launch",
    "cat_top": "category is top",
    "cat_dress": "category is dress",
    "cat_jeans": "category is jeans",
}


def drivers(p50_model, X_new, columns, top_n: int = TOP_N_DRIVERS) -> pd.Series:
    """Compute top_n mean SHAP values for p50_model on X_new, sorted by |value| descending."""
    shap_vals = shap.TreeExplainer(p50_model).shap_values(X_new)
    series = pd.Series(shap_vals.mean(axis=0), index=columns)
    return series.reindex(series.abs().sort_values(ascending=False).index).head(top_n)


def plain_names(series: pd.Series) -> pd.Series:
    """Rename driver Series index labels to plain-English display names."""
    return series.rename(index=PLAIN_NAMES)


DRIVER_UNITS_COLUMNS = ["feature", "label", "units"]


def driver_units(bundle, feature_rows):
    """
    Calculate SHAP driver contributions in demand units
    for one product across its 8 forecast weeks.
    """
    model = bundle["models"][0.5]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feature_rows)

    # Sum SHAP values across all 8 weeks.
    # Multiply by 0.5 to match the existing explanation pipeline.
    contributions = 0.5 * shap_values.sum(axis=0)

    result = pd.DataFrame({
        "feature": feature_rows.columns,
        "label": [
            PLAIN_NAMES.get(col, col.replace("_", " ").title())
            for col in feature_rows.columns
        ],
        "units": contributions
    })

    # Sort by absolute contribution, highest first.
    result = result.reindex(
        result["units"].abs().sort_values(
            ascending=False,
            kind="mergesort"
        ).index
    ).reset_index(drop=True)

    return result


def explain_text(result):
    """Return plain-language forecast statements (CONTRACTS.md 9.2): headline, range,
    2-3 reasons, confidence, buy and holiday (holiday may be "")."""
    return {
        "headline": "Forecast explanation coming soon.",
        "range": "",
        "reasons": [
            "Reason 1 will explain the biggest driver of this forecast.",
            "Reason 2 will explain the next driver.",
        ],
        "confidence": "",
        "buy": "",
        "holiday": "",
    }