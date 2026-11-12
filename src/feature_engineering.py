import pandas as pd
import os

from feature_schema import add_model_features, assert_feature_quality

# ==========================================
# DemandIQ - Feature Engineering
# ==========================================

INPUT_PATH = "data/processed/demand_daily.csv"
OUTPUT_PATH = "data/processed/demand_features.csv"

print("Loading processed data...")

df = pd.read_csv(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"])

# Sort chronologically
df = df.sort_values("date").reset_index(drop=True)

print("Creating lag, rolling, calendar, and promotion features...")

df = add_model_features(df)

# ==========================================
# Remove rows created by lagging
# ==========================================

df = df.dropna().reset_index(drop=True)

assert_feature_quality(df)

# ==========================================
# Save
# ==========================================

os.makedirs("data/processed", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("\n==========================================")
print("FEATURE ENGINEERING COMPLETE")
print("==========================================")

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Weekend rows: {(df['is_weekend'] == 1).sum():,}")
print(f"Weekday rows: {(df['is_weekend'] == 0).sum():,}")
print(
    "promotion_ratio correlation with total_promotion: "
    f"{df['promotion_ratio'].corr(df['total_promotion']):.4f}"
)

print("\nFeatures:")
print(df.columns.tolist())

print("\nSaved to:")
print(OUTPUT_PATH)

print("\nSample:")
print(df.head())
