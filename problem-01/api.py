"""WattCurve — FastAPI backend.

Serves the live console (static/index.html) and a real inference API on
top of the trained XGBoost hourly energy consumption model.
"""
import logging
import os
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.evaluation.metrics import mae, mape, rmse

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("wattcurve")

MODEL_PATH = os.environ.get("MODEL_PATH", "models/xgboost_model.pkl")
DATA_PATH = os.environ.get("DATA_PATH", "data/raw/energy_consumption_dataset.csv")
LAG_HOURS = int(os.environ.get("LAG_HOURS", "24"))

app = FastAPI(title="WattCurve API")

_model = None
_data: pd.DataFrame | None = None
_started_at = datetime.utcnow()


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at '{MODEL_PATH}'")
    logger.info("Loading model from %s", MODEL_PATH)
    return joblib.load(MODEL_PATH)


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found at '{DATA_PATH}'")
    logger.info("Loading dataset from %s", DATA_PATH)
    df = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
    required = {"datetime", "temperature", "energy_consumption"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df.set_index("datetime", inplace=True)
    return df


@app.on_event("startup")
def startup():
    global _model, _data
    _model = load_model()
    _data = load_data()
    logger.info("App ready: %d rows loaded, range %s to %s", len(_data), _data.index.min(), _data.index.max())


def _build_lags(dt: pd.Timestamp, lag_hours: int) -> dict:
    lags = {}
    for lag in range(1, lag_hours + 1):
        lag_time = dt - pd.Timedelta(hours=lag)
        lags[f"lag_{lag}"] = float(_data.loc[lag_time, "energy_consumption"]) if lag_time in _data.index else None
    return lags


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model/info")
def model_info():
    if _model is None or _data is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "model_type": type(_model).__name__,
        "features": _model.get_booster().feature_names,
        "data_range": {"start": str(_data.index.min()), "end": str(_data.index.max())},
        "rows": len(_data),
        "uptime_seconds": (datetime.utcnow() - _started_at).total_seconds(),
    }


@app.get("/metrics/holdout")
def holdout_metrics():
    """Evaluate the model on the most recent N hours (holdout window)."""
    df = _data.copy()
    holdout_size = min(24 * 30, len(df) // 5)
    if holdout_size < 10:
        return {}

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    for lag in range(1, LAG_HOURS + 1):
        df[f"lag_{lag}"] = df["energy_consumption"].shift(lag)
    df = df.dropna()

    holdout = df.tail(holdout_size)
    expected_cols = _model.get_booster().feature_names
    X_holdout = holdout[expected_cols]
    y_holdout = holdout["energy_consumption"]
    preds = _model.predict(X_holdout)

    return {
        "rmse": float(rmse(y_holdout, preds)),
        "mae": float(mae(y_holdout, preds)),
        "mape": float(mape(y_holdout, preds)),
        "n_samples": int(holdout_size),
    }


@app.get("/metrics/recent-accuracy")
def recent_accuracy(hours: int = Query(48, ge=6, le=24 * 14)):
    """Real predicted-vs-actual comparison for the most recent N hours.

    Every predicted value here is produced by the live model against real
    lag/temperature features for that timestamp — not a static example.
    """
    df = _data.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    for lag in range(1, LAG_HOURS + 1):
        df[f"lag_{lag}"] = df["energy_consumption"].shift(lag)
    df = df.dropna()

    window = df.tail(hours)
    expected_cols = _model.get_booster().feature_names
    preds = _model.predict(window[expected_cols])

    return {
        "points": [
            {"t": str(idx), "actual": float(row["energy_consumption"]), "predicted": float(pred)}
            for (idx, row), pred in zip(window.iterrows(), preds)
        ]
    }


@app.get("/historical")
def historical(
    start: str = Query(...),
    end: str = Query(...),
    max_points: int = Query(2000, le=20000),
):
    try:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
    except ValueError:
        raise HTTPException(422, "Invalid start/end date")

    if start_ts > end_ts:
        raise HTTPException(422, "start must be <= end")

    subset = _data.loc[start_ts.strftime("%Y-%m-%d"): end_ts.strftime("%Y-%m-%d")]
    if subset.empty:
        return {"points": []}

    step = max(1, len(subset) // max_points)
    sampled = subset.iloc[::step]
    return {
        "points": [
            {"t": str(idx), "value": float(row["energy_consumption"])}
            for idx, row in sampled.iterrows()
        ]
    }


@app.get("/aggregate")
def aggregate(by: str = Query(..., pattern="^(hour|dayofweek)$")):
    if by == "hour":
        series = _data.groupby(_data.index.hour)["energy_consumption"].mean()
        labels = [str(h) for h in series.index]
    else:
        series = _data.groupby(_data.index.dayofweek)["energy_consumption"].mean()
        dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        series.index = dow_labels
        labels = list(series.index)
    return {"labels": labels, "values": [float(v) for v in series.values]}


@app.get("/predict")
def predict(date: str = Query(...), hour: int = Query(..., ge=0, le=23)):
    try:
        forecast_dt = pd.Timestamp(date) + pd.Timedelta(hours=hour)
    except ValueError:
        raise HTTPException(422, "Invalid date")

    lags = _build_lags(forecast_dt, LAG_HOURS)
    missing_lags = any(v is None for v in lags.values())

    temperature = float(_data.loc[forecast_dt, "temperature"]) if forecast_dt in _data.index else None

    if missing_lags or temperature is None:
        return {
            "ok": False,
            "reason": "missing_features",
            "message": "Not enough historical data to build lag/temperature features for this timestamp.",
        }

    input_row = pd.DataFrame([{
        "temperature": temperature,
        "month": forecast_dt.month,
        "dayofweek": forecast_dt.dayofweek,
        "hour": forecast_dt.hour,
        **lags,
    }])
    expected_cols = _model.get_booster().feature_names
    input_row = input_row[expected_cols]

    prediction = float(_model.predict(input_row)[0])

    lag_values = [v for k, v in lags.items() if v is not None]
    recent_avg = float(np.mean(lag_values[:3]))
    overall_avg = float(np.mean(lag_values))

    insights = []
    if temperature < 10:
        insights.append(f"Temperature is low ({temperature:.1f}°C), which usually corresponds to higher energy consumption for heating.")
    elif temperature > 25:
        insights.append(f"Temperature is high ({temperature:.1f}°C), which may indicate increased energy use for cooling.")
    else:
        insights.append(f"Temperature is moderate ({temperature:.1f}°C), energy consumption might be closer to average.")

    if 6 <= hour <= 9:
        insights.append(f"Forecast is during morning peak hours (hour {hour}), energy demand is typically higher.")
    elif 17 <= hour <= 20:
        insights.append(f"Forecast is during evening peak hours (hour {hour}), expect higher energy use.")
    else:
        insights.append(f"Forecast is during off-peak hours (hour {hour}), energy demand might be lower.")

    if recent_avg > overall_avg:
        insights.append(f"Recent energy consumption (last 3 hours avg: {recent_avg:.2f}) is higher than average ({overall_avg:.2f}), possibly indicating increasing demand.")
    else:
        insights.append(f"Recent energy consumption (last 3 hours avg: {recent_avg:.2f}) is lower than average ({overall_avg:.2f}), possibly indicating decreasing demand.")

    return {
        "ok": True,
        "datetime": str(forecast_dt),
        "prediction": prediction,
        "temperature": temperature,
        "input_features": {k: v for k, v in input_row.iloc[0].to_dict().items()},
        "insights": insights,
    }


@app.post("/retrain")
def retrain():
    """Retrain the XGBoost model on the current dataset and hot-swap it in-process."""
    global _model
    from xgboost import XGBRegressor

    df = _data.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    for lag in range(1, LAG_HOURS + 1):
        df[f"lag_{lag}"] = df["energy_consumption"].shift(lag)
    df = df.dropna()

    feature_cols = ["temperature", "month", "dayofweek", "hour"] + [f"lag_{i}" for i in range(1, LAG_HOURS + 1)]
    X = df[feature_cols]
    y = df["energy_consumption"]

    split = int(len(df) * 0.8)
    X_train, y_train = X.iloc[:split], y.iloc[:split]

    new_model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42)
    new_model.fit(X_train, y_train)

    joblib.dump(new_model, MODEL_PATH)
    _model = new_model
    logger.info("Model retrained and reloaded (%d training rows)", split)

    return {"ok": True, "trained_rows": split, "message": "Model retrained and hot-swapped."}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root():
    return FileResponse("static/index.html")
