"""Shared feature schema for training and forward forecasting.

Training and prediction must use this column order. Known future inputs are
available on the forecast date. Lagged inputs are built only from earlier
sales, using previous predictions once the forecast moves past history.
"""

import numpy as np
import pandas as pd

SCHEMA_VERSION = 2
TARGET = "total_sales"
PROMO_BASELINE_WINDOW = 28
MIN_HISTORY = 28

FEATURE_COLUMNS = [
    "total_promotion",
    "active_stores",
    "product_families",
    "oil_price",
    "is_holiday",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_rolling_7",
    "sales_rolling_14",
    "sales_rolling_28",
    "quarter",
    "day_of_year",
    "week_of_month",
    "promotion_ratio",
]

KNOWN_FUTURE_FEATURES = [
    "total_promotion",
    "active_stores",
    "product_families",
    "oil_price",
    "is_holiday",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "quarter",
    "day_of_year",
    "week_of_month",
]

LAGGED_FEATURES = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_rolling_7",
    "sales_rolling_14",
    "sales_rolling_28",
]

MIXED_FEATURES = ["promotion_ratio"]


def calendar_features(dates) -> pd.DataFrame:
    """Calendar fields used by both feature engineering and forecasting."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    frame = pd.DataFrame({"date": dates})
    frame["year"] = dates.dt.year
    frame["month"] = dates.dt.month
    frame["day"] = dates.dt.day
    frame["day_of_week"] = dates.dt.dayofweek
    frame["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["quarter"] = dates.dt.quarter
    frame["day_of_year"] = dates.dt.dayofyear
    frame["week_of_month"] = ((dates.dt.day - 1) // 7 + 1).astype(int)
    return frame


def align_oil_prices(oil: pd.DataFrame, start, end) -> pd.DataFrame:
    """Put oil prices on a daily calendar, including weekends.

    The raw oil series is published on weekdays. Interpolating it before it is
    aligned to the sales calendar leaves every weekend empty, and a later
    dropna then deletes those rows. That made is_weekend permanently zero.
    """
    oil = oil.copy()
    oil["date"] = pd.to_datetime(oil["date"])
    if "oil_price" not in oil.columns:
        if "dcoilwtico" not in oil.columns:
            raise ValueError(
                "Oil data must contain 'oil_price' or 'dcoilwtico'."
            )
        oil = oil.rename(columns={"dcoilwtico": "oil_price"})

    oil = (
        oil[["date", "oil_price"]]
        .drop_duplicates("date")
        .sort_values("date")
    )
    if oil["oil_price"].notna().sum() == 0:
        raise ValueError("Oil data has no observed prices.")

    calendar = pd.DataFrame({
        "date": pd.date_range(pd.to_datetime(start), pd.to_datetime(end), freq="D")
    })
    aligned = calendar.merge(oil, on="date", how="left")
    aligned["oil_price"] = (
        aligned["oil_price"].interpolate(method="linear").ffill().bfill()
    )
    if aligned["oil_price"].isna().any():
        raise ValueError(
            "Oil prices are still missing after interpolation. "
            "Check data/raw/oil.csv."
        )

    last_observed = oil.loc[oil["oil_price"].notna(), "date"].max()
    aligned["oil_source"] = np.where(
        aligned["date"] <= last_observed,
        "observed_or_interpolated",
        "forward_filled",
    )
    return aligned


def holiday_flag(dates, holidays: pd.DataFrame) -> pd.Series:
    """Match the existing definition: 1 when the date has any holiday event."""
    if "date" not in holidays.columns:
        raise ValueError("Holiday data must contain a date column.")
    holiday_dates = set(pd.to_datetime(holidays["date"]).dt.normalize())
    normalized = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return normalized.map(lambda day: 1 if day in holiday_dates else 0).astype(int)


def promotion_ratio(total_promotion: pd.Series) -> pd.Series:
    """Promotion intensity versus the prior 28 days.

    Dividing by active_stores duplicated total_promotion because that count
    does not vary. The baseline is shifted by one day so today's promotion
    does not enter its own denominator.
    """
    baseline = (
        total_promotion
        .shift(1)
        .rolling(PROMO_BASELINE_WINDOW, min_periods=PROMO_BASELINE_WINDOW)
        .mean()
    )
    return total_promotion / (baseline + 1.0)


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the training features. Lag and rolling windows exclude the current row."""
    required = ["date", "total_sales", "total_promotion"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot build features. Missing columns: {missing}")

    frame = df.sort_values("date").reset_index(drop=True).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    calendar = calendar_features(frame["date"])
    for column in calendar.columns:
        if column == "date":
            continue
        frame[column] = calendar[column].to_numpy()

    sales = frame["total_sales"]
    frame["sales_lag_1"] = sales.shift(1)
    frame["sales_lag_7"] = sales.shift(7)
    frame["sales_lag_14"] = sales.shift(14)
    frame["sales_lag_28"] = sales.shift(28)
    frame["sales_rolling_7"] = sales.shift(1).rolling(7, min_periods=7).mean()
    frame["sales_rolling_14"] = sales.shift(1).rolling(14, min_periods=14).mean()
    frame["sales_rolling_28"] = sales.shift(1).rolling(28, min_periods=28).mean()
    frame["promotion_ratio"] = promotion_ratio(frame["total_promotion"])
    return frame


def lag_feature_values(sales_history, promo_history, promo_today: float) -> dict:
    """One-step lag features from history only. sales_history must not include today."""
    if len(sales_history) < MIN_HISTORY or len(promo_history) < MIN_HISTORY:
        raise ValueError(
            f"At least {MIN_HISTORY} historical observations are required "
            "to build lag and rolling features."
        )

    sales = list(sales_history)
    promotions = list(promo_history)
    baseline = float(np.mean(promotions[-PROMO_BASELINE_WINDOW:]))
    return {
        "sales_lag_1": float(sales[-1]),
        "sales_lag_7": float(sales[-7]),
        "sales_lag_14": float(sales[-14]),
        "sales_lag_28": float(sales[-28]),
        "sales_rolling_7": float(np.mean(sales[-7:])),
        "sales_rolling_14": float(np.mean(sales[-14:])),
        "sales_rolling_28": float(np.mean(sales[-28:])),
        "promotion_ratio": float(promo_today) / (baseline + 1.0),
    }


def validate_feature_matrix(frame: pd.DataFrame, feature_columns=None) -> pd.DataFrame:
    """Reject a feature row before it reaches the model."""
    expected = list(feature_columns or FEATURE_COLUMNS)
    if list(frame.columns) != expected:
        raise ValueError(
            "Feature order does not match the training schema.\n"
            f"Expected: {expected}\n"
            f"Received: {list(frame.columns)}"
        )
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"NaN values reached the model in columns: {bad}")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature values reached the model.")
    return frame


def assert_feature_quality(df: pd.DataFrame) -> None:
    """Stop the pipeline when the audited feature bugs are still present."""
    if "is_weekend" not in df.columns:
        raise ValueError("is_weekend is missing from the feature dataset.")
    if df["is_weekend"].nunique() < 2:
        raise ValueError(
            "is_weekend is constant, so weekend rows were dropped before training. "
            "Oil prices must be aligned onto the daily calendar before dropna."
        )
    if "promotion_ratio" not in df.columns or "total_promotion" not in df.columns:
        raise ValueError("promotion_ratio and total_promotion are both required.")
    correlation = df["promotion_ratio"].corr(df["total_promotion"])
    if pd.isna(correlation) or abs(correlation) > 0.999:
        raise ValueError(
            "promotion_ratio duplicates total_promotion "
            f"(correlation={correlation})."
        )
    for column in ("active_stores", "product_families"):
        if column not in df.columns:
            raise ValueError(f"Required column missing: {column}")
        if df[column].isna().any() or (df[column] <= 0).any():
            raise ValueError(
                f"{column} must be a positive value derived from the data."
            )
