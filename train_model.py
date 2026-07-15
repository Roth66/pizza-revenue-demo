"""
train_model.py
---------------
Reproduces the cleaning + feature engineering + modeling pipeline from
Final_Final.ipynb and saves everything Streamlit needs to serve predictions:

    model.pkl          -> the fitted regression model
    scaler.pkl          -> the fitted StandardScaler (used by Linear Regression)
    feature_list.pkl    -> ordered list of feature column names the model expects
    model_name.pkl      -> string name of the chosen model (for display in the app)
    history.csv         -> cleaned daily history (Date + Grand Total) used by the
                            app to compute lag / rolling features for new dates

Run this whenever the raw dataset changes:
    python train_model.py --data pizza_ml_datasetV1.csv
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# ── Feature set (DO NOT remove 'Total Transactions' — required per project spec) ──
FEATURES = [
    "Total Transactions",
    "lag_7", "lag_14", "roll_mean_7", "roll_mean_28", "roll_std_7",
    "Day_Encoded",
    "Is_Valentines", "Is_NYE", "Is_Christmas",
]
TARGET = "Grand Total"

DAY_MAP = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


def clean_currency(col: pd.Series) -> pd.Series:
    return (
        col.astype(str)
        .str.strip()
        .str.replace(r"[^\d.]", "", regex=True)
    )


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["Holiday Name"] = df["Holiday Name"].fillna("Non_Holiday")

    df["Sub Total"] = pd.to_numeric(clean_currency(df["Sub Total"]), errors="coerce").astype(float)
    df["VAT"] = pd.to_numeric(clean_currency(df["VAT"]), errors="coerce").astype(float)
    df["Grand Total"] = pd.to_numeric(clean_currency(df["Grand Total"]), errors="coerce").astype(float)

    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    df = df.sort_values("Date").reset_index(drop=True)

    df["Day_Num"] = df["Date"].dt.day
    df["Month_Num"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year

    df["Is_Valentines"] = ((df["Month_Num"] == 2) & (df["Day_Num"] == 14)).astype(int)
    df["Is_NYE"] = ((df["Month_Num"] == 12) & (df["Day_Num"] == 31)).astype(int)
    df["Is_Christmas"] = ((df["Month_Num"] == 12) & (df["Day_Num"] == 25)).astype(int)
    df["Day_Encoded"] = df["Day"].map(DAY_MAP)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Date").reset_index(drop=True)

    df["lag_7"] = df["Grand Total"].shift(7)
    df["lag_14"] = df["Grand Total"].shift(14)
    df["roll_mean_7"] = df["Grand Total"].shift(1).rolling(7).mean()
    df["roll_mean_28"] = df["Grand Total"].shift(1).rolling(28).mean()
    df["roll_std_7"] = df["Grand Total"].shift(1).rolling(7).std()

    df = df.dropna(subset=["lag_7", "lag_14", "roll_mean_7", "roll_mean_28", "roll_std_7"]).reset_index(drop=True)
    return df


def evaluate_with_cv(X: pd.DataFrame, y: pd.Series, n_splits=5, test_size=60):
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    folds = list(tscv.split(X))

    scores = {"Extra Trees": [], "Linear Regression": []}

    for train_idx, test_idx in folds:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Extra Trees (no scaling needed)
        et = ExtraTreesRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        et.fit(X_train, y_train)
        pred = et.predict(X_test)
        scores["Extra Trees"].append(r2_score(y_test, pred))

        # Linear Regression (scaled)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        lr = LinearRegression()
        lr.fit(X_train_s, y_train)
        pred = lr.predict(X_test_s)
        scores["Linear Regression"].append(r2_score(y_test, pred))

    avg_scores = {k: float(np.mean(v)) for k, v in scores.items()}
    print("Average CV R2:", avg_scores)
    return avg_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="pizza_ml_datasetV1.csv", help="Path to raw CSV dataset")
    args = parser.parse_args()

    print(f"Loading and cleaning: {args.data}")
    df = load_and_clean(args.data)
    df = engineer_features(df)

    X = df[FEATURES]
    y = df[TARGET]
    print(f"Training rows: {len(X)}  |  Features: {FEATURES}")

    # Pick the best model the same way the notebook did (time-series CV comparison)
    avg_scores = evaluate_with_cv(X, y)
    best_model_name = max(avg_scores, key=avg_scores.get)
    print(f"Best model by CV R2: {best_model_name}")

    # Fit the chosen model on ALL available data for deployment
    scaler = None
    if best_model_name == "Linear Regression":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LinearRegression()
        model.fit(X_scaled, y)
        final_pred = model.predict(X_scaled)
    else:
        model = ExtraTreesRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        model.fit(X, y)
        final_pred = model.predict(X)

    print(f"Final in-sample MAE: {mean_absolute_error(y, final_pred):.2f}")
    print(f"Final in-sample RMSE: {np.sqrt(mean_squared_error(y, final_pred)):.2f}")
    print(f"Final in-sample R2: {r2_score(y, final_pred):.4f}")

    # ── Save artifacts ──────────────────────────────────────────────
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)  # may be None (Extra Trees doesn't need one)

    with open("feature_list.pkl", "wb") as f:
        pickle.dump(FEATURES, f)

    with open("model_name.pkl", "wb") as f:
        pickle.dump(best_model_name, f)

    # History file: Date + Grand Total, needed by the app to compute lag/rolling
    # features for any date the user asks about.
    df[["Date", "Grand Total"]].to_csv("history.csv", index=False)

    print("\nSaved: model.pkl, scaler.pkl, feature_list.pkl, model_name.pkl, history.csv")


if __name__ == "__main__":
    main()
