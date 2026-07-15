"""
app.py — Streamlit deployment for the pizza revenue (Grand Total) predictor.

Expects these files in the same folder (produced by train_model.py):
    model.pkl, scaler.pkl, feature_list.pkl, model_name.pkl, history.csv

Run with:
    streamlit run app.py
"""

import pickle
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

# ── Page setup ──────────────────────────────────────────────────────
st.set_page_config(page_title="Pizza Revenue Predictor", page_icon="🍕", layout="centered")

DAY_MAP = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
           "Friday": 4, "Saturday": 5, "Sunday": 6}


# ── Load artifacts (cached so it only happens once per session) ─────
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)  # may be None
    with open("feature_list.pkl", "rb") as f:
        features = pickle.load(f)
    with open("model_name.pkl", "rb") as f:
        model_name = pickle.load(f)
    history = pd.read_csv("history.csv", parse_dates=["Date"])
    return model, scaler, features, model_name, history


try:
    model, scaler, FEATURES, MODEL_NAME, history = load_artifacts()
except FileNotFoundError as e:
    st.error(
        "Missing model artifact(s). Run `python train_model.py --data pizza_ml_datasetV1.csv` "
        f"first and make sure the output files sit next to app.py.\n\nDetails: {e}"
    )
    st.stop()


# ── Feature engineering helpers ──────────────────────────────────────
def get_history_value(history: pd.DataFrame, target_date: pd.Timestamp) -> float | None:
    row = history.loc[history["Date"] == target_date, "Grand Total"]
    return float(row.iloc[0]) if not row.empty else None


def compute_engineered_features(target_date: date, history: pd.DataFrame):
    """Derive lag_7, lag_14, roll_mean_7, roll_mean_28, roll_std_7 for target_date
    from the historical Grand Total series. Returns (values_dict, warnings_list)."""
    target_ts = pd.Timestamp(target_date)
    warnings = []
    values = {}

    # lag_7 / lag_14: Grand Total exactly 7 / 14 days before target_date
    for lag_name, days in [("lag_7", 7), ("lag_14", 14)]:
        lag_date = target_ts - timedelta(days=days)
        v = get_history_value(history, lag_date)
        if v is None:
            warnings.append(f"No history found for {lag_date.date()} ({lag_name}) — defaulted to overall average.")
            v = history["Grand Total"].mean()
        values[lag_name] = v

    # rolling stats: window ending the day BEFORE target_date
    window_end = target_ts - timedelta(days=1)
    hist_before = history[history["Date"] <= window_end].sort_values("Date")

    for roll_name, window in [("roll_mean_7", 7), ("roll_mean_28", 28)]:
        recent = hist_before.tail(window)["Grand Total"]
        if len(recent) < window:
            warnings.append(f"Only {len(recent)}/{window} days of history available for {roll_name}.")
        values[roll_name] = recent.mean() if len(recent) > 0 else history["Grand Total"].mean()

    recent_7 = hist_before.tail(7)["Grand Total"]
    values["roll_std_7"] = recent_7.std() if len(recent_7) > 1 else 0.0

    return values, warnings


def build_feature_row(target_date: date, total_transactions: float, history: pd.DataFrame, overrides: dict):
    engineered, warnings = compute_engineered_features(target_date, history)
    engineered.update({k: v for k, v in overrides.items() if v is not None})

    row = {
        "Total Transactions": total_transactions,
        "lag_7": engineered["lag_7"],
        "lag_14": engineered["lag_14"],
        "roll_mean_7": engineered["roll_mean_7"],
        "roll_mean_28": engineered["roll_mean_28"],
        "roll_std_7": engineered["roll_std_7"],
        "Day_Encoded": target_date.weekday(),  # Mon=0 ... Sun=6, matches training
        "Is_Valentines": int(target_date.month == 2 and target_date.day == 14),
        "Is_NYE": int(target_date.month == 12 and target_date.day == 31),
        "Is_Christmas": int(target_date.month == 12 and target_date.day == 25),
    }
    return row, warnings


def predict(row: dict):
    X = pd.DataFrame([row])[FEATURES]  # enforce the exact training column order
    if scaler is not None:
        X = scaler.transform(X)
    pred = model.predict(X)[0]
    return float(pred)


# ── UI ────────────────────────────────────────────────────────────
st.title("🍕 Pizza Revenue Predictor")
st.caption(f"Model in use: **{MODEL_NAME}**  |  Predicting **Grand Total** revenue for a given day.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        target_date = st.date_input("Date to predict", value=date.today())
    with col2:
        total_transactions = st.number_input(
            "Expected Total Transactions",
            min_value=0, value=100, step=1,
            help="Required feature — enter the expected/actual number of transactions for this day.",
        )

    with st.expander("Advanced: override engineered features (optional)"):
        st.caption("Leave blank to auto-calculate from history.csv.")
        c1, c2, c3 = st.columns(3)
        lag_7_override = c1.number_input("lag_7 override", value=0.0, step=1.0, format="%.2f") or None
        lag_14_override = c2.number_input("lag_14 override", value=0.0, step=1.0, format="%.2f") or None
        roll_std_7_override = c3.number_input("roll_std_7 override", value=0.0, step=1.0, format="%.2f") or None
        c4, c5 = st.columns(2)
        roll_mean_7_override = c4.number_input("roll_mean_7 override", value=0.0, step=1.0, format="%.2f") or None
        roll_mean_28_override = c5.number_input("roll_mean_28 override", value=0.0, step=1.0, format="%.2f") or None

    submitted = st.form_submit_button("Predict Revenue")

if submitted:
    overrides = {
        "lag_7": lag_7_override,
        "lag_14": lag_14_override,
        "roll_mean_7": roll_mean_7_override,
        "roll_mean_28": roll_mean_28_override,
        "roll_std_7": roll_std_7_override,
    }
    row, warnings = build_feature_row(target_date, total_transactions, history, overrides)
    prediction = predict(row)

    st.success(f"### Predicted Grand Total: ${prediction:,.2f}")

    for w in warnings:
        st.warning(w)

    with st.expander("Show feature values used for this prediction"):
        st.dataframe(pd.DataFrame([row])[FEATURES].T.rename(columns={0: "value"}))

st.divider()
st.caption(
    f"History loaded: {history['Date'].min().date()} → {history['Date'].max().date()} "
    f"({len(history)} days). Dates far beyond this range will fall back to average lag/rolling "
    "values unless you override them above."
)
