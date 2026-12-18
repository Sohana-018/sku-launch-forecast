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
def driver_units(bundle, feature_rows):
    """Return SHAP driver units for the supplied feature rows."""
    return []


def explain_text(result):
    """Return plain-language forecast statements."""
    return {
        "headline": "Forecast explanation coming soon.",
        "range": "",
        "reasons": [],
        "confidence": "",
        "buy": "",
        "holiday": "",
    }
