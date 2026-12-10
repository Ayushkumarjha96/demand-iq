import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go

from pathlib import Path
from datetime import timedelta


# =========================================================
# DEMANDIQ - AI SALES FORECASTING & INVENTORY INTELLIGENCE
# =========================================================

st.set_page_config(
    page_title="DemandIQ | AI Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data/processed/demand_features.csv"
FORECAST_PATH = BASE_DIR / "reports/forecast_results.csv"

MODEL_PATH = BASE_DIR / "models/best_demand_model.joblib"
CONFIG_PATH = BASE_DIR / "models/model_config.json"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b0f19;
}

section[data-testid="stSidebar"] {
    background-color: #171923;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(135deg, #172554, #111827);
    border: 1px solid #263b65;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
}

.hero p {
    font-size: 16px;
    color: #cbd5e1;
}

.section-title {
    font-size: 25px;
    font-weight: 750;
    margin-top: 30px;
    margin-bottom: 15px;
    color: white;
}

div[data-testid="stMetric"] {
    background: #151c2b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263449;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    forecast = pd.read_csv(FORECAST_PATH)

    df["date"] = pd.to_datetime(df["date"])

    forecast["date"] = pd.to_datetime(forecast["date"])

    df = df.sort_values("date").reset_index(drop=True)

    forecast = forecast.sort_values("date").reset_index(drop=True)

    return df, forecast


@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH, "r") as file:

        config = json.load(file)

    return model, config


try:

    df, forecast = load_data()

    model, config = load_model()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.stop()


# =========================================================
# VALIDATE DATA
# =========================================================

required_forecast_columns = [
    "date",
    "actual_sales",
    "predicted_sales"
]

required_features = config["features"]

if not all(col in forecast.columns for col in required_forecast_columns):

    st.error("Forecast results file is missing required columns.")

    st.stop()


if "total_sales" not in df.columns:

    st.error("The processed dataset must contain total_sales.")

    st.stop()


missing_features = [
    col for col in required_features
    if col not in df.columns
]

if missing_features:

    st.error(f"Missing training features: {missing_features}")

    st.stop()


if df.empty or forecast.empty:

    st.error("Dataset or forecast results are empty.")

    st.stop()


if not pd.api.types.is_numeric_dtype(forecast["actual_sales"]):

    st.error("Actual sales must contain numeric values.")

    st.stop()


if not pd.api.types.is_numeric_dtype(forecast["predicted_sales"]):

    st.error("Predicted sales must contain numeric values.")

    st.stop()


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">

<h1>📦 DemandIQ</h1>

<p>AI-Powered Sales Forecasting & Inventory Intelligence</p>

<p>
Predict future demand • Optimize inventory • Reduce stockout risk
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

st.sidebar.title("⚙️ Inventory Settings")

st.sidebar.markdown("### Inventory Parameters")

lead_time = st.sidebar.slider(
    "Supplier Lead Time (Days)",
    1,
    30,
    7
)

service_level = st.sidebar.slider(
    "Target Service Level (%)",
    90,
    99,
    95
)

current_inventory = st.sidebar.number_input(
    "Current Available Inventory",
    min_value=0,
    value=5000000,
    step=100000
)


# =========================================================
# FUTURE FORECAST SETTINGS
# =========================================================

st.sidebar.markdown("---")

st.sidebar.markdown("### 🔮 Future Forecast Settings")

forecast_days = st.sidebar.selectbox(
    "Forecast Period",
    [7, 14, 30],
    index=0
)


latest_row = df.iloc[-1]


expected_promotion = st.sidebar.number_input(
    "Expected Daily Promotion",
    min_value=0.0,
    value=float(latest_row["total_promotion"]),
    step=100.0
)

active_stores = st.sidebar.number_input(
    "Active Stores",
    min_value=1,
    value=int(latest_row["active_stores"])
)

product_families = st.sidebar.number_input(
    "Product Families",
    min_value=1,
    value=int(latest_row["product_families"])
)

expected_oil_price = st.sidebar.number_input(
    "Expected Oil Price",
    min_value=0.0,
    value=float(latest_row["oil_price"]),
    step=1.0
)

is_holiday = st.sidebar.checkbox(
    "Holiday during forecast period",
    value=False
)


# =========================================================
# SERVICE LEVEL Z-SCORES
# =========================================================

z_scores = {

    90: 1.28,
    91: 1.34,
    92: 1.41,
    93: 1.48,
    94: 1.55,
    95: 1.65,
    96: 1.75,
    97: 1.88,
    98: 2.05,
    99: 2.33

}

z = z_scores[service_level]


# =========================================================
# HISTORICAL DEMAND
# =========================================================

recent_demand = (

    df.sort_values("date")
    .tail(30)["total_sales"]
    .astype(float)

)

average_daily_demand = recent_demand.mean()


# =========================================================
# GENERATE FUTURE FORECAST
# =========================================================

def generate_future_forecast(
    df,
    model,
    features,
    days,
    promotion,
    stores,
    families,
    oil_price,
    holiday
):

    history = (
        df.sort_values("date")["total_sales"]
        .astype(float)
        .tolist()
    )

    last_date = df["date"].max()

    future_results = []

    for i in range(1, days + 1):

        current_date = last_date + timedelta(days=i)

        row = {}

        # Known future features

        row["total_promotion"] = promotion

        row["active_stores"] = stores

        row["product_families"] = families

        row["oil_price"] = oil_price

        row["is_holiday"] = int(holiday)

        # Calendar features

        row["year"] = current_date.year

        row["month"] = current_date.month

        row["day"] = current_date.day

        row["day_of_week"] = current_date.dayofweek

        row["week_of_year"] = int(
            current_date.isocalendar().week
        )

        row["is_weekend"] = int(
            current_date.dayofweek >= 5
        )

        row["quarter"] = current_date.quarter

        row["day_of_year"] = current_date.dayofyear

        row["week_of_month"] = (
            (current_date.day - 1) // 7
        ) + 1

        # Lagged features

        row["sales_lag_1"] = history[-1]

        row["sales_lag_7"] = (
            history[-7] if len(history) >= 7 else history[-1]
        )

        row["sales_lag_14"] = (
            history[-14] if len(history) >= 14 else history[-1]
        )

        row["sales_lag_28"] = (
            history[-28] if len(history) >= 28 else history[-1]
        )

        # Rolling features

        row["sales_rolling_7"] = np.mean(history[-7:])

        row["sales_rolling_14"] = np.mean(history[-14:])

        row["sales_rolling_28"] = np.mean(history[-28:])

        # Promotion ratio

        prior_28_day_mean = np.mean(history[-28:])

        row["promotion_ratio"] = (
            promotion / (prior_28_day_mean + 1)
        )

        # Arrange features in training order

        X = pd.DataFrame(
            [[row[col] for col in features]],
            columns=features
        )

        # Model prediction

        prediction = float(model.predict(X)[0])

        prediction = max(0, prediction)

        # Save result

        future_results.append({

            "date": current_date,

            "predicted_sales": prediction

        })

        # Recursive forecasting

        history.append(prediction)

    return pd.DataFrame(future_results)


# =========================================================
# RUN FUTURE FORECAST
# =========================================================

try:

    future_forecast = generate_future_forecast(

        df=df,

        model=model,

        features=required_features,

        days=forecast_days,

        promotion=expected_promotion,

        stores=active_stores,

        families=product_families,

        oil_price=expected_oil_price,

        holiday=is_holiday

    )

except Exception as e:

    st.error(f"Future forecasting failed: {e}")

    st.stop()


# =========================================================
# FORECAST UNCERTAINTY
# =========================================================

errors = (

    forecast["actual_sales"]
    - forecast["predicted_sales"]

)

lower_error = errors.quantile(0.05)

upper_error = errors.quantile(0.95)


future_forecast["lower_bound"] = np.maximum(

    0,

    future_forecast["predicted_sales"] + lower_error

)

future_forecast["upper_bound"] = np.maximum(

    future_forecast["predicted_sales"] + upper_error,

    future_forecast["lower_bound"]

)


# =========================================================
# BUSINESS CALCULATIONS
# =========================================================

latest_forecast = future_forecast.iloc[0]["predicted_sales"]

expected_daily_demand = (

    0.7 * future_forecast["predicted_sales"].mean()

    + 0.3 * average_daily_demand

)

demand_std = recent_demand.std()

error_std = errors.std()

demand_uncertainty = max(

    demand_std if pd.notna(demand_std) else 0,

    error_std if pd.notna(error_std) else 0

)


# =========================================================
# INVENTORY OPTIMIZATION
# =========================================================

safety_stock = (

    z
    * demand_uncertainty
    * np.sqrt(lead_time)

)

reorder_point = (

    expected_daily_demand * lead_time

    + safety_stock

)

recommended_inventory = (

    expected_daily_demand * 14

    + safety_stock

)

days_of_inventory = (

    current_inventory /

    max(expected_daily_demand, 1)

)


# =========================================================
# REAL STOCKOUT RISK
# =========================================================

if current_inventory <= reorder_point:

    stockout_risk = "HIGH"

elif current_inventory <= reorder_point * 1.25:

    stockout_risk = "MEDIUM"

else:

    stockout_risk = "LOW"


# =========================================================
# BUSINESS OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-title">📊 Business Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Average Daily Demand",

        f"{average_daily_demand:,.0f}"

    )


with col2:

    st.metric(

        "Next Day ML Forecast",

        f"{latest_forecast:,.0f}"

    )


with col3:

    st.metric(

        "Recommended Inventory",

        f"{recommended_inventory:,.0f}"

    )


with col4:

    st.metric(

        "Stockout Risk",

        stockout_risk

    )


# =========================================================
# HISTORICAL FORECAST PERFORMANCE
# =========================================================

st.markdown(
    '<div class="section-title">📈 Demand Forecast Performance</div>',
    unsafe_allow_html=True
)


chart_data = forecast.copy()

fig = go.Figure()


fig.add_trace(go.Scatter(

    x=chart_data["date"],

    y=chart_data["actual_sales"],

    mode="lines",

    name="Actual Sales",

    line=dict(

        color="#38BDF8",

        width=2

    )

))


fig.add_trace(go.Scatter(

    x=chart_data["date"],

    y=chart_data["predicted_sales"],

    mode="lines",

    name="Predicted Sales",

    line=dict(

        color="#F97316",

        width=2,

        dash="dash"

    )

))


fig.update_layout(

    title="Actual vs Predicted Sales",

    xaxis_title="Date",

    yaxis_title="Sales",

    template="plotly_dark",

    height=480,

    hovermode="x unified",

    legend=dict(

        orientation="h",

        y=1.12,

        x=0

    ),

    margin=dict(

        l=20,

        r=20,

        t=80,

        b=20

    )

)


fig.update_xaxes(showgrid=False)

fig.update_yaxes(

    showgrid=True,

    gridcolor="#30363D"

)


st.plotly_chart(

    fig,

    width="stretch"

)


# =========================================================
# MODEL EVALUATION
# =========================================================

st.markdown(
    '<div class="section-title">🎯 Model Performance</div>',
    unsafe_allow_html=True
)


actual = forecast["actual_sales"]

predicted = forecast["predicted_sales"]


mae = np.mean(

    np.abs(actual - predicted)

)


rmse = np.sqrt(

    np.mean(

        (actual - predicted) ** 2

    )

)


mape = np.mean(

    np.abs(

        (actual - predicted)

        /

        np.maximum(

            np.abs(actual),

            1

        )

    )

) * 100


wape = (

    np.sum(np.abs(actual - predicted))

    /

    max(np.sum(np.abs(actual)), 1)

) * 100


c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric("MAE", f"{mae:,.0f}")


with c2:

    st.metric("RMSE", f"{rmse:,.0f}")


with c3:

    st.metric("MAPE", f"{mape:.2f}%")


with c4:

    st.metric("WAPE", f"{wape:.2f}%")


# =========================================================
# INVENTORY INTELLIGENCE
# =========================================================

st.markdown(
    '<div class="section-title">📦 Inventory Intelligence</div>',
    unsafe_allow_html=True
)


inventory_col1, inventory_col2 = st.columns(2)


with inventory_col1:

    st.info(

        f"""
        **Expected Daily Demand**

        {expected_daily_demand:,.0f} units/day

        Based on recent demand and future ML forecasts.
        """

    )


    st.warning(

        f"""
        **Safety Stock**

        {safety_stock:,.0f} units

        Calculated using demand uncertainty and
        {service_level}% target service level.
        """

    )


with inventory_col2:

    st.success(

        f"""
        **Reorder Point**

        {reorder_point:,.0f} units

        Reorder when inventory falls below this level.
        """

    )


    st.info(

        f"""
        **Recommended Inventory**

        {recommended_inventory:,.0f} units

        Covers 14 days of expected demand plus safety stock.
        """

    )


# =========================================================
# INVENTORY STATUS
# =========================================================

st.markdown(
    '<div class="section-title">📊 Current Inventory Status</div>',
    unsafe_allow_html=True
)


inv1, inv2, inv3 = st.columns(3)


with inv1:

    st.metric(

        "Available Inventory",

        f"{current_inventory:,.0f}"

    )


with inv2:

    st.metric(

        "Days of Inventory",

        f"{days_of_inventory:.1f} Days"

    )


with inv3:

    st.metric(

        "Supplier Lead Time",

        f"{lead_time} Days"

    )


if stockout_risk == "HIGH":

    st.error(

        "⚠️ Inventory is at or below the calculated reorder point. "
        "Immediate replenishment planning is recommended."

    )

elif stockout_risk == "MEDIUM":

    st.warning(

        "Inventory is approaching the reorder threshold. "
        "Monitor replenishment requirements."

    )

else:

    st.success(

        "Inventory is currently above the reorder threshold."

    )


# =========================================================
# AI BUSINESS RECOMMENDATION
# =========================================================

st.markdown(
    '<div class="section-title">💡 AI Business Recommendation</div>',
    unsafe_allow_html=True
)


if stockout_risk == "HIGH":

    st.error("""

    **HIGH STOCKOUT RISK**

    - Inventory is below the reorder threshold.
    - Initiate replenishment planning.
    - Review supplier lead time.
    - Prioritize high-demand products.

    """)


elif stockout_risk == "MEDIUM":

    st.warning("""

    **MODERATE STOCKOUT RISK**

    - Inventory is approaching the reorder threshold.
    - Monitor daily demand.
    - Maintain sufficient safety stock.
    - Prepare the next purchase order.

    """)


else:

    st.success("""

    **LOW STOCKOUT RISK**

    - Current inventory is above the reorder threshold.
    - Continue regular inventory monitoring.
    - Maintain the planned replenishment schedule.
    - Review demand forecasts periodically.

    """)


# =========================================================
# FUTURE DEMAND FORECAST
# =========================================================

st.markdown(
    '<div class="section-title">🔮 Future Demand Forecast</div>',
    unsafe_allow_html=True
)


future_total = future_forecast["predicted_sales"].sum()

future_average = future_forecast["predicted_sales"].mean()


f1, f2, f3 = st.columns(3)


with f1:

    st.metric(

        f"{forecast_days}-Day Expected Sales",

        f"{future_total:,.0f}"

    )


with f2:

    st.metric(

        "Expected Daily Sales",

        f"{future_average:,.0f}"

    )


with f3:

    st.metric(

        "Forecast Period",

        f"{forecast_days} Days"

    )


# =========================================================
# FUTURE FORECAST CHART
# =========================================================

future_fig = go.Figure()


# Lower confidence boundary

future_fig.add_trace(go.Scatter(

    x=future_forecast["date"],

    y=future_forecast["lower_bound"],

    mode="lines",

    line=dict(width=0),

    showlegend=False,

    name="Lower Bound"

))


# Upper confidence boundary

future_fig.add_trace(go.Scatter(

    x=future_forecast["date"],

    y=future_forecast["upper_bound"],

    mode="lines",

    line=dict(width=0),

    fill="tonexty",

    fillcolor="rgba(34,197,94,0.15)",

    name="Estimated Forecast Range"

))


# Predicted demand

future_fig.add_trace(go.Scatter(

    x=future_forecast["date"],

    y=future_forecast["predicted_sales"],

    mode="lines+markers",

    name="Predicted Demand",

    line=dict(

        color="#22C55E",

        width=3

    ),

    marker=dict(size=7)

))


future_fig.update_layout(

    title="Future Sales Forecast",

    xaxis_title="Future Date",

    yaxis_title="Predicted Sales",

    template="plotly_dark",

    height=450,

    hovermode="x unified"

)


st.plotly_chart(

    future_fig,

    width="stretch"

)


# =========================================================
# FUTURE FORECAST DATA
# =========================================================

with st.expander("📊 View Future Forecast Data"):

    display_future = future_forecast.copy()

    display_future["date"] = (
        display_future["date"].dt.strftime("%Y-%m-%d")
    )

    st.dataframe(

        display_future,

        width="stretch"

    )


# =========================================================
# DOWNLOAD FORECAST
# =========================================================

csv_data = future_forecast.to_csv(index=False)


st.download_button(

    label="⬇️ Download Future Forecast CSV",

    data=csv_data,

    file_name="demandiq_future_forecast.csv",

    mime="text/csv"

)


# =========================================================
# SALES ANOMALY DETECTION
# =========================================================

st.markdown(
    '<div class="section-title">🚨 Sales Anomaly Detection</div>',
    unsafe_allow_html=True
)


sales = df["total_sales"].astype(float)

median_sales = sales.median()

mad = np.median(

    np.abs(sales - median_sales)

)


if mad > 0:

    robust_z = (

        0.6745 * (sales - median_sales) / mad

    )

    df["anomaly"] = np.abs(robust_z) > 3.5

else:

    q1 = sales.quantile(0.25)

    q3 = sales.quantile(0.75)

    iqr = q3 - q1

    df["anomaly"] = (

        (sales < q1 - 1.5 * iqr)

        |

        (sales > q3 + 1.5 * iqr)

    )


anomalies = df[df["anomaly"]]


a1, a2 = st.columns(2)


with a1:

    st.metric(

        "Unusual Sales Observations",

        len(anomalies)

    )


with a2:

    st.metric(

        "Total Historical Records",

        len(df)

    )


if not anomalies.empty:

    with st.expander("View Detected Anomalies"):

        st.dataframe(

            anomalies[["date", "total_sales"]],

            width="stretch"

        )

else:

    st.success("No unusual sales observations detected.")


# =========================================================
# RECENT HISTORICAL FORECAST DATA
# =========================================================

st.markdown(
    '<div class="section-title">📋 Historical Forecast Records</div>',
    unsafe_allow_html=True
)


with st.expander("View Recent Forecast Data"):

    st.dataframe(

        forecast.tail(20),

        width="stretch"

    )


# =========================================================
# MODEL INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🤖 Model Information</div>',
    unsafe_allow_html=True
)


m1, m2, m3 = st.columns(3)


with m1:

    st.metric(

        "Best Performing Model",

        config["best_model"]

    )


with m2:

    st.metric(

        "Total Input Features",

        len(config["features"])

    )


with m3:

    st.metric(

        "Feature Schema Version",

        config["feature_schema_version"]

    )


with st.expander("View Model Configuration"):

    st.json(config)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(

    """
    <div style="text-align:center; color:#94a3b8; padding:20px;">

    <h3>📦 DemandIQ</h3>

    AI-Powered Sales Forecasting & Inventory Intelligence

    <br><br>

    Built with Python • Pandas • NumPy • XGBoost •
    Scikit-learn • Streamlit • Plotly

    <br><br>

    Demand Forecasting | Inventory Optimization |
    Business Intelligence

    </div>
    """,

    unsafe_allow_html=True

)