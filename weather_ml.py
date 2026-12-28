"""Weather data ingestion, feature engineering, and ML forecasting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API = "https://api.open-meteo.com/v1/forecast"
GEOCODING_API = "https://geocoding-api.open-meteo.com/v1/search"
DAILY_COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "weather_code",
]
FEATURE_COLUMNS = [
    "day_sin",
    "day_cos",
    "year",
    "temp_max_lag_1",
    "temp_max_lag_2",
    "temp_max_lag_3",
    "temp_max_lag_7",
    "temp_min_lag_1",
    "temp_min_lag_2",
    "temp_min_lag_3",
    "temp_min_lag_7",
    "rain_lag_1",
    "rain_lag_2",
    "rain_lag_3",
    "rain_lag_7",
    "code_lag_1",
    "code_lag_2",
    "code_lag_3",
    "code_lag_7",
    "temp_max_roll_7",
    "temp_min_roll_7",
    "rain_roll_7",
]


@dataclass
class WeatherForecast:
    predictions: list[dict[str, Any]]
    training_rows: int
    source_start: str
    source_end: str


def fetch_historical_weather(
    latitude: float,
    longitude: float,
    days: int = 1825,
) -> pd.DataFrame:
    """Fetch daily historical observations from Open-Meteo."""
    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=days)
    response = requests.get(
        ARCHIVE_API,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": ",".join(DAILY_COLUMNS),
            "timezone": "auto",
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload:
        raise RuntimeError("Weather API returned no daily data")

    frame = pd.DataFrame(payload["daily"])
    frame["date"] = pd.to_datetime(frame["time"]).dt.normalize()
    frame = frame.drop(columns=["time"]).set_index("date").sort_index()
    frame = frame.dropna(subset=DAILY_COLUMNS)
    if len(frame) < 400:
        raise RuntimeError("Not enough historical weather data to train the model")
    return frame


def build_feature_row(history: pd.DataFrame, target_date: pd.Timestamp) -> np.ndarray:
    """Build model features from historical and previously predicted values."""
    day_of_year = target_date.day_of_year
    values = {
        "day_sin": np.sin(2 * np.pi * day_of_year / 366),
        "day_cos": np.cos(2 * np.pi * day_of_year / 366),
        "year": target_date.year,
    }

    for column, prefix in [
        ("temperature_2m_max", "temp_max"),
        ("temperature_2m_min", "temp_min"),
        ("precipitation_sum", "rain"),
        ("weather_code", "code"),
    ]:
        for lag in (1, 2, 3, 7):
            values[f"{prefix}_lag_{lag}"] = history[column].iloc[-lag]

    values["temp_max_roll_7"] = history["temperature_2m_max"].tail(7).mean()
    values["temp_min_roll_7"] = history["temperature_2m_min"].tail(7).mean()
    values["rain_roll_7"] = history["precipitation_sum"].tail(7).mean()
    return np.asarray([values[column] for column in FEATURE_COLUMNS], dtype=float)


def prepare_training_data(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Create lagged features and next-day targets."""
    if len(frame) < 400:
        raise ValueError("At least 400 historical records are required")

    features: list[np.ndarray] = []
    targets = {column: [] for column in DAILY_COLUMNS}
    for position in range(7, len(frame)):
        history = frame.iloc[:position]
        target_date = frame.index[position]
        features.append(build_feature_row(history, target_date))
        for column in DAILY_COLUMNS:
            targets[column].append(frame[column].iloc[position])

    return np.asarray(features), {
        column: np.asarray(values) for column, values in targets.items()
    }


def train_models(frame: pd.DataFrame) -> tuple[dict[str, Any], int]:
    """Train a random forest for each daily weather target."""
    features, targets = prepare_training_data(frame)
    models: dict[str, Any] = {}
    for column in DAILY_COLUMNS:
        if column == "weather_code":
            model = RandomForestClassifier(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=42,
            )
        else:
            model = RandomForestRegressor(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=42,
            )
        model.fit(features, targets[column])
        models[column] = model
    return models, len(features)


def predict_future(
    models: dict[str, Any],
    history: pd.DataFrame,
    horizon: int = 7,
) -> list[dict[str, Any]]:
    """Recursively predict future weather using the latest predictions as lags."""
    working = history.copy()
    predictions: list[dict[str, Any]] = []
    for offset in range(1, horizon + 1):
        target_date = working.index[-1] + timedelta(days=1)
        features = build_feature_row(working, target_date).reshape(1, -1)
        prediction = {
            "date": target_date.strftime("%Y-%m-%d"),
            "temperature_2m_max": round(
                float(models["temperature_2m_max"].predict(features)[0]), 1
            ),
            "temperature_2m_min": round(
                float(models["temperature_2m_min"].predict(features)[0]), 1
            ),
            "precipitation_sum": round(
                max(0.0, float(models["precipitation_sum"].predict(features)[0])), 1
            ),
            "weather_code": int(models["weather_code"].predict(features)[0]),
        }
        predictions.append(prediction)
        working.loc[target_date] = [
            prediction["temperature_2m_max"],
            prediction["temperature_2m_min"],
            prediction["precipitation_sum"],
            prediction["weather_code"],
        ]
    return predictions


def get_weather_forecast(latitude: float, longitude: float) -> WeatherForecast:
    """Fetch, train, and produce a complete 7-day ML forecast."""
    history = fetch_historical_weather(latitude, longitude)
    models, training_rows = train_models(history)
    predictions = predict_future(models, history)
    return WeatherForecast(
        predictions=predictions,
        training_rows=training_rows,
        source_start=history.index.min().strftime("%Y-%m-%d"),
        source_end=history.index.max().strftime("%Y-%m-%d"),
    )


def fetch_current_weather(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch current conditions and a short official API forecast."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
        "weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,"
        "precipitation_sum,weather_code",
        "forecast_days": 7,
        "timezone": "auto",
    }
    for attempt in range(3):
        response = requests.get(FORECAST_API, params=params, timeout=20)
        if response.status_code == 429:
            if attempt == 2:
                return {
                    "current": None,
                    "timezone": None,
                    "current_available": False,
                }
            retry_after = response.headers.get("Retry-After")
            try:
                delay = min(float(retry_after), 5.0)
            except (TypeError, ValueError):
                delay = 2**attempt
            time.sleep(delay)
            continue

        response.raise_for_status()
        payload = response.json()
        if "current" not in payload:
            raise RuntimeError("Forecast API returned no current weather")
        payload["current_available"] = True
        return payload

    raise RuntimeError("Forecast API request did not complete")


def search_locations(query: str, count: int = 5) -> list[dict[str, Any]]:
    """Search for place names using Open-Meteo geocoding."""
    response = requests.get(
        GEOCODING_API,
        params={"name": query, "count": count, "language": "en", "format": "json"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json().get("results", [])
