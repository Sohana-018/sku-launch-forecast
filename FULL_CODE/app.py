
import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent

sys.path.insert(0, str(CODE_DIR))

# --------------------------------------------------
# PROJECT MODULES
# --------------------------------------------------

import data
import predict
import decision
import explain
import uncertainty

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SKU Launch Forecast",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

st.title("📊 New SKU Launch Demand Forecast")

st.caption(
    "Demand forecasting and inventory decision support"
)

st.info(
    "Welcome! The forecasting dashboard is being configured."
)

# --------------------------------------------------
# NEW SKU DATA
# --------------------------------------------------

st.header("New SKUs")

new_skus = None
try:
    new_skus = data.load_new_skus()

    st.success(
        f"Successfully loaded {len(new_skus)} new SKUs!"
    )

    st.dataframe(
        new_skus,
        width="stretch"
    )

except Exception as e:
    st.error(f"Could not load new SKUs: {e}")

# --------------------------------------------------
# FORECASTING MODEL ARTIFACTS
# --------------------------------------------------

st.header("Forecasting Model")

predictions = None
try:
    model_bundle = predict.load_model_bundle()

    calibration = predict.load_calibration_artifact()

    buy_ratios = predict.load_buy_ratios()

    st.success(
        "Model, calibration and buy-quantity artifacts "
        "loaded successfully!"
    )
    if new_skus is None:
        st.caption("Forecast generation needs new_skus.csv.")
    else:
        # Generate 8-week forecasts
        predictions, prediction_details = predict.predict_with_details(
            new_skus_df=new_skus,
            model_bundle=model_bundle,
            calibration_offset=float(calibration["offset"]),
            mode="final",
            expected_skus=len(new_skus)
        )
        # Calculate recommended buy quantity
        predictions["recommended_buy"] = decision.buy_from_band(
            predictions["p10"],
            predictions["p90"]
        )

        st.subheader("8-Week Demand Forecast")

        st.success("Forecasts generated successfully!")

        st.dataframe(
            predictions,
            width="stretch"
        )

except Exception as e:
    st.error(
        f"Could not load model artifacts: {e}"
    )
# --------------------------------------------------
# NAIVE VS MODEL COMPARISON
# --------------------------------------------------

st.divider()
st.header("📊 Naive vs Model Comparison")

truth_df = None
baseline_df = None
model_df = None
try:
    truth_path = data.DATA_DIR / "dev_truth.csv"
    if not truth_path.is_file():
        st.caption("The baseline comparison needs dev_truth.csv.")
    else:
        import compare_models

        baseline_path = CODE_DIR / "artifacts" / "baseline" / "R4_dev_predictions.csv"
        model_path = CODE_DIR / "artifacts" / "R4_dev_predictions.csv"

        baseline_df = pd.read_csv(baseline_path)
        model_df = pd.read_csv(model_path)

        truth_df = compare_models.load_truth(truth_path)

        baseline_result = compare_models.score(
            compare_models.validate_submission(baseline_df),
            truth_df
        )

        model_result = compare_models.score(
            compare_models.validate_submission(model_df),
            truth_df
        )

        st.success("Both models evaluated successfully!")

        comparison = pd.DataFrame({
            "Metric": ["WAPE ↓", "Coverage", "Primary Score ↑"],
            "Baseline": [
                baseline_result["wape"],
                baseline_result["coverage"],
                baseline_result["primary_score"]
            ],
            "Our Model": [
                model_result["wape"],
                model_result["coverage"],
                model_result["primary_score"]
            ]
        })

        st.dataframe(
            comparison.style.format({
                "Baseline": "{:.4f}",
                "Our Model": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model WAPE",
            f"{model_result['wape']:.4f}",
            f"{baseline_result['wape'] - model_result['wape']:.4f} improvement"
        )

        col2.metric(
            "Model Coverage",
            f"{model_result['coverage']:.2%}"
        )

        col3.metric(
            "Primary Score",
            f"{model_result['primary_score']:.4f}",
            f"+{model_result['primary_score'] - baseline_result['primary_score']:.4f}"
        )

except Exception as e:
    st.error(f"Could not generate model comparison: {e}")
    # --------------------------------------------------
# INVENTORY COST COMPARISON
# --------------------------------------------------

st.divider()
st.header("💰 Inventory Cost Analysis")

from config import CU, CO

st.write(f"Understocking cost per unit: ₹{CU}")
st.write(f"Overstocking cost per unit: ₹{CO}")

st.info(
    "The cost calculation uses the actual demand from the development "
    "dataset and the predicted median demand."
)
# Calculate inventory costs using development actuals

if truth_df is None or baseline_df is None or model_df is None:
    st.caption("Inventory cost analysis needs dev_truth.csv.")
else:
    try:
        actuals = (
            truth_df.groupby(["sku_id", "week_number"], as_index=False)
            ["actual_units"].sum()
        )

        model_cost_data = actuals.merge(
            model_df,
            on=["sku_id", "week_number"]
        )

        baseline_cost_data = actuals.merge(
            baseline_df,
            on=["sku_id", "week_number"]
        )

        def calculate_inventory_cost(df):
            buy_qty = decision.buy_from_band(df["p10"], df["p90"])

            understock_cost = (
                np.maximum(df["actual_units"].to_numpy() - buy_qty, 0).sum() * CU
            )

            overstock_cost = (
                np.maximum(buy_qty - df["actual_units"].to_numpy(), 0).sum() * CO
            )

            return understock_cost + overstock_cost

        baseline_cost = calculate_inventory_cost(baseline_cost_data)
        model_cost = calculate_inventory_cost(model_cost_data)

        st.subheader("Development Inventory Cost")

        col1, col2, col3 = st.columns(3)

        col1.metric("Baseline Cost", f"₹{baseline_cost:,.0f}")
        col2.metric("Our Model Cost", f"₹{model_cost:,.0f}")
        col3.metric(
            "Cost Saved",
            f"₹{baseline_cost - model_cost:,.0f}"
        )

    except Exception as e:
        st.error(f"Could not calculate inventory costs: {e}")
    # --------------------------------------------------
# MANUAL BUY QUANTITY OVERRIDE
# --------------------------------------------------

st.divider()
st.header("📝 Manual Buy Quantity Override")

if "override_history" not in st.session_state:
    st.session_state.override_history = []

if predictions is not None and not predictions.empty:

    # Calculate total recommended quantity per SKU
    sku_buys = (
        predictions.groupby("sku_id", as_index=False)
        .agg(
            recommended_buy=("recommended_buy", "sum"),
            forecast_demand=("p50", "sum")
        )
    )

    selected_sku = st.selectbox(
        "Select SKU",
        sku_buys["sku_id"].tolist()
    )

    sku_row = sku_buys[
        sku_buys["sku_id"] == selected_sku
    ].iloc[0]

    recommended = int(sku_row["recommended_buy"])

    st.metric(
        "System Recommended Quantity",
        f"{recommended:,} units"
    )

    override_qty = st.number_input(
        "Enter your preferred purchase quantity",
        min_value=0,
        value=recommended,
        step=1,
        key=f"override_{selected_sku}"
    )

    if st.button("Save Quantity Override"):

        st.session_state.override_history.append({
            "SKU": selected_sku,
            "System Recommendation": recommended,
            "Manual Quantity": int(override_qty),
            "Difference": int(override_qty) - recommended
        })

        st.session_state.override_history = (
            st.session_state.override_history[-10:]
        )

        st.success(
            f"Override saved for {selected_sku}!"
        )

    # Display override history
    st.subheader("Last 10 Quantity Overrides")

    if st.session_state.override_history:

        history_df = pd.DataFrame(
            st.session_state.override_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No manual overrides have been recorded yet.")

else:
    st.warning("Forecast predictions are not available.")
    # --------------------------------------------------
# TOP 10 SKUs BY RECOMMENDED BUY QUANTITY
# --------------------------------------------------

st.divider()
st.header("🏆 Top 10 SKUs by Recommended Purchase Quantity")

if predictions is not None and not predictions.empty:

    top_10_skus = (
        predictions.groupby("sku_id", as_index=False)
        .agg(
            recommended_buy=("recommended_buy", "sum"),
            forecast_demand=("p50", "sum")
        )
        .sort_values(
            by="recommended_buy",
            ascending=False
        )
        .head(10)
        .reset_index(drop=True)
    )

    top_10_skus.index += 1
    top_10_skus.index.name = "Rank"

    st.dataframe(
        top_10_skus,
        use_container_width=True
    )

else:
    st.warning("Forecast predictions are not available.")
    # --------------------------------------------------
# MODEL MODE
# --------------------------------------------------

st.divider()
st.header("⚙️ Model Configuration")

from config import MODE

st.success(f"Active Forecasting Mode: {MODE.upper()}")
# --------------------------------------------------
# FORECAST METRICS PANEL
# --------------------------------------------------

st.divider()
st.header("📈 Forecast Metrics")

if predictions is not None and not predictions.empty:

    total_skus = predictions["sku_id"].nunique()

    total_demand = predictions.groupby("sku_id")["p50"].sum().sum()

    total_buy = predictions.groupby("sku_id")["recommended_buy"].sum().sum()

    average_weekly_demand = predictions["p50"].mean()

    low_confidence_count = (
        prediction_details.groupby("sku_id")["is_low_conf"]
        .max()
        .sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total SKUs Forecasted", f"{total_skus:,}")
    col2.metric("Total 8-Week Demand", f"{total_demand:,.0f} units")
    col3.metric("Total Recommended Buy", f"{total_buy:,.0f} units")

    col4, col5 = st.columns(2)

    col4.metric(
        "Average Weekly Demand",
        f"{average_weekly_demand:,.2f} units"
    )

    col5.metric(
        "Low-Confidence SKUs",
        f"{int(low_confidence_count)}"
    )

else:
    st.warning("Forecast metrics are unavailable.")