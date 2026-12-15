"""Interactive demo for the new-SKU launch forecast.

Run:  streamlit run app.py
Same logic as forecast.ipynb, wrapped in a small web page.
Data is synthetic (data/sample_sales.csv), not the organizers' dataset.
"""
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor

from config import (
    BASELINE_BRAND_WEIGHT,
    BASELINE_CATEGORY_WEIGHT,
    BASELINE_EPS,
    BASELINE_MARKETING_WEIGHT,
    BASELINE_PRICE_WEIGHT,
    BASELINE_SEASON_WEIGHT,
    BRAND_NUM,
    CO,
    CONF_PERCENTILE,
    CU,
    DEFAULT_SELECT_INDEX,
    FINAL_EPS,
    GBDT_PARAMS,
    HORIZON,
    K_NEIGHBOURS,
    LOW_CONF_BAND_FACTOR,
    LOW_CONF_BLEND_WEIGHT,
    MONTHS_PER_YEAR,
    PRICE_NUM,
    QUANTILES,
    SEASON_AMP,
    SEASON_PEAK_MONTH,
    TARGET_COVERAGE,
    TOP_N_DRIVERS,
)

WEEKS = [f"week_{i}" for i in range(1, HORIZON + 1)]
STOCKOUT_COST = CU   # margin lost per unit not stocked (Rs.)
MARKDOWN_COST = CO   # loss per unsold unit cleared at markdown (Rs.)
COLS = ["cat_top", "cat_dress", "cat_jeans", "price_band",
        "brand_tier", "season", "marketing", "week", "analogue_blend"]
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


def season(month):
    return 1 + SEASON_AMP * np.cos(2 * np.pi * (month - SEASON_PEAK_MONTH) / MONTHS_PER_YEAR)


def features(category, price_band, brand_tier, launch_month, marketing):
    return np.array([
        BASELINE_CATEGORY_WEIGHT * (category == "top"),
        BASELINE_CATEGORY_WEIGHT * (category == "dress"),
        BASELINE_CATEGORY_WEIGHT * (category == "jeans"),
        BASELINE_PRICE_WEIGHT * PRICE_NUM[price_band],
        BASELINE_BRAND_WEIGHT * BRAND_NUM[brand_tier],
        BASELINE_SEASON_WEIGHT * season(launch_month),
        BASELINE_MARKETING_WEIGHT * marketing,
    ])


def analogue_blends(pool_features, pool_sales):
    """Leave-one-out blend: each SKU from its 5 nearest neighbours, excluding itself."""
    blends = np.zeros_like(pool_sales)
    mean_dists = np.zeros(len(pool_features))
    for i in range(len(pool_features)):
        rest_f = np.delete(pool_features, i, axis=0)
        rest_s = np.delete(pool_sales, i, axis=0)
        d = np.linalg.norm(rest_f - pool_features[i], axis=1)
        near = np.argsort(d)[:K_NEIGHBOURS]
        mean_dists[i] = d[near].mean()
        w = 1.0 / (d[near] + FINAL_EPS)
        w = w / w.sum()
        blends[i] = (rest_s[near] * w[:, None]).sum(axis=0)
    return blends, mean_dists


@st.cache_resource
def load_and_train():
    """Load data and train the 3 quantile models once (P10, P50, P90)."""
    df = pd.read_csv("data/sample_sales.csv")
    sku_features = np.array([features(r.category, r.price_band, r.brand_tier,
                                      r.launch_month, r.marketing)
                             for r in df.itertuples()])
    sku_sales = df[WEEKS].to_numpy(dtype=float)
    loo, loo_mean_dists = analogue_blends(sku_features, sku_sales)
    conf_threshold = float(np.percentile(loo_mean_dists, CONF_PERCENTILE))
    cat_avg = {cat: sku_sales[df["category"].to_numpy() == cat].mean(axis=0)
               for cat in df["category"].unique()}

    rows, ys = [], []
    for i in range(len(df)):
        for wk in range(1, HORIZON + 1):
            rows.append(np.append(sku_features[i], [wk, loo[i, wk - 1]]))
            ys.append(sku_sales[i, wk - 1])
    X = pd.DataFrame(rows, columns=COLS)
    y = np.array(ys)
    models = {a: GradientBoostingRegressor(loss="quantile", alpha=a, **GBDT_PARAMS).fit(X, y)
              for a in QUANTILES}
    return df, sku_features, X, models, conf_threshold, cat_avg


def forecast_new_sku(new_sku):
    """Steps 1-4 of the notebook for one new SKU, with confidence-aware fallback."""
    df, sku_features, X, models, conf_threshold, cat_avg = load_and_train()
    new_f = features(**new_sku)

    # Step 1: 5 most similar past launches + confidence check
    dist = np.linalg.norm(sku_features - new_f, axis=1)
    idx = np.argsort(dist)[:K_NEIGHBOURS]
    nearest = df.iloc[idx].copy()
    nearest["distance"] = dist[idx].round(2)

    mean_dist = float(dist[idx].mean())
    is_low_conf = mean_dist > conf_threshold
    confidence = "Low" if is_low_conf else "High"
    reason = "closest analogue is far" if is_low_conf else "close analogues found in history"

    # Step 2: blended launch curve (50/50 category-average fallback if low confidence)
    w = 1 / (dist[idx] + BASELINE_EPS)
    w = w / w.sum()
    blend = (nearest[WEEKS].to_numpy(dtype=float) * w[:, None]).sum(axis=0)
    if is_low_conf:
        blend = LOW_CONF_BLEND_WEIGHT * blend + (1.0 - LOW_CONF_BLEND_WEIGHT) * cat_avg[new_sku["category"]]

    # Step 3: quantile band, re-centred on (blend + median) / 2 (1.3x wider if low confidence)
    X_new = pd.DataFrame([np.append(new_f, [wk, blend[wk - 1]]) for wk in range(1, HORIZON + 1)],
                         columns=COLS)
    q10, q50, q90 = np.sort(np.vstack([models[a].predict(X_new) for a in QUANTILES]), axis=0)
    mid = (blend + q50) / 2
    safe = np.maximum(q50, BASELINE_EPS)
    low = mid * (q10 / safe)
    high = mid * (q90 / safe)
    if is_low_conf:
        low = np.maximum(0.0, mid - LOW_CONF_BAND_FACTOR * (mid - low))
        high = mid + LOW_CONF_BAND_FACTOR * (high - mid)

    # Step 4: newsvendor buy quantity
    ratio = STOCKOUT_COST / (STOCKOUT_COST + MARKDOWN_COST)
    buy = np.round(low + ratio * (high - low)).astype(int)

    # SHAP: what pushed this product's P50 prediction up or down (average over 8 weeks)
    shap_vals = shap.TreeExplainer(models[QUANTILES[1]]).shap_values(X_new)
    drivers = pd.Series(shap_vals.mean(axis=0), index=COLS)
    drivers = drivers.reindex(drivers.abs().sort_values(ascending=False).index).head(TOP_N_DRIVERS)

    forecast = pd.DataFrame({"week": range(1, HORIZON + 1), "low (P10)": np.round(low),
                             "forecast (P50)": np.round(mid), "high (P90)": np.round(high),
                             "buy qty": buy}).set_index("week")
    return nearest, forecast, ratio, drivers, confidence, reason, mean_dist, conf_threshold


def main():
    st.set_page_config(page_title="New-SKU launch forecast", layout="wide")
    st.title("New-SKU launch forecast (ZENITH RT-04 demo)")
    st.caption("Predicts weeks 1-8 demand for a product with no sales history. "
               "Data is synthetic sample data (64 past products), not the organizers' dataset.")

    st.sidebar.header("New product")
    new_sku = {
        "category": st.sidebar.selectbox("Category", ["top", "dress", "jeans"]),
        "price_band": st.sidebar.selectbox("Price band", ["low", "mid", "high"], index=DEFAULT_SELECT_INDEX),
        "brand_tier": st.sidebar.selectbox("Brand tier", ["value", "mid", "premium"], index=DEFAULT_SELECT_INDEX),
        "launch_month": st.sidebar.slider("Launch month", 1, MONTHS_PER_YEAR, SEASON_PEAK_MONTH),
        "marketing": int(st.sidebar.checkbox("Marketing campaign", value=True)),
    }

    nearest, fc, ratio, drivers, confidence, reason, mean_dist, thresh = forecast_new_sku(new_sku)

    if confidence == "Low":
        st.warning(
            f"**Confidence: Low** — {reason} "
            f"(mean 5-NN distance `{mean_dist:.2f}` > threshold `{thresh:.2f}`). "
            "Applying 50/50 category-average blend fallback and 1.3x wider P10-P90 band."
        )
    else:
        st.success(
            f"**Confidence: High** — {reason} "
            f"(mean 5-NN distance `{mean_dist:.2f}` <= threshold `{thresh:.2f}`)."
        )

    st.subheader("1. Five most similar past launches")
    st.dataframe(nearest[["sku_id", "category", "price_band", "brand_tier",
                          "launch_month", "marketing", "distance"]],
                 hide_index=True)

    st.subheader("2. Weeks 1-8 forecast band")
    chart = fc[["low (P10)", "forecast (P50)", "high (P90)", "buy qty"]]
    st.line_chart(chart)
    st.caption("Low and high are the P10 and P90 of the band. Past data showed about 70% of "
               f"real weekly sales landing inside it (target was {int(TARGET_COVERAGE * 100)}%).")

    st.subheader("3. Buy quantity")
    st.write(f"Margin lost per stock-out unit Rs.{STOCKOUT_COST}, markdown loss per unsold unit "
             f"Rs.{MARKDOWN_COST}, so critical ratio = {ratio:.2f}. "
             f"Buy = low + {ratio:.2f} x (high - low), each week.")
    st.metric("Total buy for 8 weeks", f"{int(fc['buy qty'].sum()):,} units")
    st.dataframe(fc)

    st.subheader("4. Top demand drivers (SHAP, P50 model)")
    st.write("Positive = pushes this product's weekly demand up, negative = pushes it down "
             "(units per week, averaged over weeks 1-8).")
    named = drivers.rename(index=PLAIN_NAMES)
    st.bar_chart(named)


if __name__ == "__main__":
    main()
