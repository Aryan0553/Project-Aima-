import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# =====================================================
# 1. LOAD DATA
# =====================================================

df = pd.read_csv("data/sales.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("Data loaded successfully!")


# =====================================================
# 2. DAILY REVENUE
# =====================================================

daily = (
    df.groupby("Date")["Revenue"]
    .sum()
    .reset_index()
)

daily = daily.sort_values("Date")


# =====================================================
# 3. TIME FEATURES
# =====================================================

daily["day"] = daily["Date"].dt.day

daily["month"] = daily["Date"].dt.month

daily["dayofweek"] = (
    daily["Date"].dt.dayofweek
)

daily["dayofyear"] = (
    daily["Date"].dt.dayofyear
)


# =====================================================
# 4. LAG FEATURES
# =====================================================

daily["lag_1"] = (
    daily["Revenue"].shift(1)
)

daily["lag_7"] = (
    daily["Revenue"].shift(7)
)

daily["lag_14"] = (
    daily["Revenue"].shift(14)
)

daily["lag_30"] = (
    daily["Revenue"].shift(30)
)


# =====================================================
# 5. ROLLING FEATURES
# =====================================================

daily["rolling_7"] = (
    daily["Revenue"]
    .shift(1)
    .rolling(7)
    .mean()
)

daily["rolling_30"] = (
    daily["Revenue"]
    .shift(1)
    .rolling(30)
    .mean()
)


# =====================================================
# 6. CLEAN
# =====================================================

daily = daily.dropna()


# =====================================================
# 7. FEATURES
# =====================================================

features = [
    "day",
    "month",
    "dayofweek",
    "dayofyear",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_7",
    "rolling_30"
]

X = daily[features]

y = daily["Revenue"]


# =====================================================
# 8. TIME SPLIT
# =====================================================

split = int(len(daily) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# =====================================================
# 9. RANDOM FOREST
# =====================================================

print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train,
    y_train
)

rf_prediction = rf_model.predict(
    X_test
)


# =====================================================
# 10. XGBOOST
# =====================================================

print("Training XGBoost...")

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

xgb_model.fit(
    X_train,
    y_train
)

xgb_prediction = xgb_model.predict(
    X_test
)


# =====================================================
# 11. EVALUATION FUNCTION
# =====================================================

def evaluate_model(
    name,
    actual,
    prediction
):

    mae = mean_absolute_error(
        actual,
        prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            prediction
        )
    )

    r2 = r2_score(
        actual,
        prediction
    )

    print(
        f"\n{name}"
    )

    print(
        f"MAE  : ₹{mae:,.2f}"
    )

    print(
        f"RMSE : ₹{rmse:,.2f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# =====================================================
# 12. COMPARE
# =====================================================

rf_result = evaluate_model(
    "Random Forest",
    y_test,
    rf_prediction
)

xgb_result = evaluate_model(
    "XGBoost",
    y_test,
    xgb_prediction
)


results = pd.DataFrame([
    rf_result,
    xgb_result
])


print("\n================================")
print("MODEL COMPARISON")
print("================================")

print(results)


# =====================================================
# 13. SAVE MODELS
# =====================================================

joblib.dump(
    rf_model,
    "models/random_forest.pkl"
)

joblib.dump(
    xgb_model,
    "models/xgboost.pkl"
)

joblib.dump(
    features,
    "models/features.pkl"
)

results.to_csv(
    "models/model_comparison.csv",
    index=False
)


print("\n================================")
print("MODELS SAVED")
print("================================")

print("Random Forest → models/random_forest.pkl")
print("XGBoost       → models/xgboost.pkl")
print("Comparison    → models/model_comparison.csv")