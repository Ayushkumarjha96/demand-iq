import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_demand_model.joblib"
CONFIG_PATH = MODEL_DIR / "model_config.json"


# ==========================================
# LOAD MODEL AND CONFIGURATION
# ==========================================

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

model = joblib.load(MODEL_PATH)

FEATURES = config["features"]
KNOWN_FEATURES = config["known_future_features"]


# ==========================================
# BASIC PREDICTION
# ==========================================

def predict_demand(input_data):

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    elif not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a dictionary or DataFrame")

    missing = [col for col in FEATURES if col not in input_data.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = input_data[FEATURES].copy()

    predictions = model.predict(X)

    results = input_data.copy()
    results["predicted_sales"] = np.maximum(predictions, 0)

    return results


# ==========================================
# FUTURE DEMAND FORECASTING
# ==========================================

def forecast_future(history, future_features):

    """
    Recursively forecast future sales.

    history:
        DataFrame containing date and total_sales.

    future_features:
        DataFrame containing date and all known
        future features.
    """

    required_history = ["date", "total_sales"]

    for col in required_history:
        if col not in history.columns:
            raise ValueError(f"History missing column: {col}")

    required_future = ["date"] + KNOWN_FEATURES

    missing = [
        col for col in required_future
        if col not in future_features.columns
    ]

    if missing:
        raise ValueError(f"Future features missing: {missing}")

    history = history[required_history].copy()

    history["date"] = pd.to_datetime(history["date"])

    history = history.sort_values("date").reset_index(drop=True)

    if len(history) < 28:
        raise ValueError("At least 28 days of history are required.")

    future = future_features.copy()

    future["date"] = pd.to_datetime(future["date"])

    future = future.sort_values("date").reset_index(drop=True)

    if future["date"].duplicated().any():
        raise ValueError("Future dates must be unique.")

    if not future["date"].is_monotonic_increasing:
        raise ValueError("Future dates must be sorted.")

    if not history["date"].is_monotonic_increasing:
        raise ValueError("History dates must be sorted.")

    if future.empty:
        return pd.DataFrame(
            columns=["date", "predicted_sales"]
        )

    if future["date"].iloc[0] <= history["date"].iloc[-1]:
        raise ValueError("Future dates must follow historical dates.")

    if future["date"].diff().dropna().dt.days.ne(1).any():
        raise ValueError("Future dates must be consecutive daily dates.")

    sales_history = history["total_sales"].astype(float).tolist()

    results = []

    # ======================================
    # RECURSIVE PREDICTION
    # ======================================

    for _, row in future.iterrows():

        date = row["date"]

        # Calendar features
        year = date.year
        month = date.month
        day = date.day

        day_of_week = date.dayofweek
        week_of_year = int(date.isocalendar().week)

        is_weekend = int(day_of_week >= 5)

        quarter = date.quarter
        day_of_year = date.dayofyear

        week_of_month = ((day - 1) // 7) + 1

        # Lag features
        sales_lag_1 = sales_history[-1]
        sales_lag_7 = sales_history[-7]
        sales_lag_14 = sales_history[-14]
        sales_lag_28 = sales_history[-28]

        # Rolling features
        sales_rolling_7 = np.mean(sales_history[-7:])
        sales_rolling_14 = np.mean(sales_history[-14:])
        sales_rolling_28 = np.mean(sales_history[-28:])

        # Promotion ratio
        prior_28_day_mean = sales_rolling_28

        promotion_ratio = (
            row["total_promotion"] /
            (prior_28_day_mean + 1)
        )

        # Construct model input
        input_row = {

            "total_promotion": row["total_promotion"],
            "active_stores": row["active_stores"],
            "product_families": row["product_families"],
            "oil_price": row["oil_price"],
            "is_holiday": row["is_holiday"],

            "year": year,
            "month": month,
            "day": day,
            "day_of_week": day_of_week,
            "week_of_year": week_of_year,
            "is_weekend": is_weekend,

            "sales_lag_1": sales_lag_1,
            "sales_lag_7": sales_lag_7,
            "sales_lag_14": sales_lag_14,
            "sales_lag_28": sales_lag_28,

            "sales_rolling_7": sales_rolling_7,
            "sales_rolling_14": sales_rolling_14,
            "sales_rolling_28": sales_rolling_28,

            "quarter": quarter,
            "day_of_year": day_of_year,
            "week_of_month": week_of_month,

            "promotion_ratio": promotion_ratio
        }

        # Predict next day
        prediction = predict_demand(input_row)

        predicted_sales = float(
            prediction["predicted_sales"].iloc[0]
        )

        # Save prediction
        results.append({

            "date": date,
            "predicted_sales": predicted_sales

        })

        # Add prediction to history
        sales_history.append(predicted_sales)

    return pd.DataFrame(results)


# ==========================================
# TEST MODULE
# ==========================================

if __name__ == "__main__":

    print("DemandIQ Prediction Module Loaded")
    print("Best Model:", config["best_model"])
    print("Total Features:", len(FEATURES))
    print("Future Forecasting: Enabled")