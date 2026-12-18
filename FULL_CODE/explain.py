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


def driver_units(bundle, feature_rows) -> pd.DataFrame:
    """Return SHAP driver units for the supplied feature rows (CONTRACTS.md 9.2).

    Phase 0 STUB: fixed rows in the agreed shape, a DataFrame with feature, label and units
    (summed over the 8 weeks), sorted by absolute units.
    """
    rows = [
        ("analogue_blend", "sales of similar past products", 2049.9),
        ("sub_category_t_shirts", "being a t-shirt", 205.1),
        ("brand_tier_private_label", "being private label", -50.7),
        ("price_inr_scaled", "its price", -48.3),
        ("launch_month_cos", "its launch month", 33.2),
    ]
    out = pd.DataFrame(rows, columns=DRIVER_UNITS_COLUMNS)
    return out.reindex(out["units"].abs().sort_values(ascending=False).index).reset_index(drop=True)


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
