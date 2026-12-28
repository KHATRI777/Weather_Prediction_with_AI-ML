import numpy as np
import pandas as pd
import requests

import weather_ml
from weather_ml import build_feature_row, prepare_training_data


def make_history(rows=500):
    dates = pd.date_range("2020-01-01", periods=rows)
    values = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "temperature_2m_max": 20 + values * 0.01 + np.sin(values / 10),
            "temperature_2m_min": 10 + values * 0.01 + np.sin(values / 10),
            "precipitation_sum": np.where(values % 5 == 0, 2.0, 0.0),
            "weather_code": np.where(values % 5 == 0, 61, 0),
        },
        index=dates,
    )


def test_prepare_training_data_creates_next_day_targets():
    history = make_history()
    features, targets = prepare_training_data(history)

    assert features.shape == (493, 22)
    assert targets["temperature_2m_max"].shape == (493,)
    assert targets["weather_code"].shape == (493,)


def test_feature_row_uses_lagged_values():
    history = make_history(30)
    row = build_feature_row(history.iloc[:20], pd.Timestamp("2020-01-21"))

    assert row[3] == history["temperature_2m_max"].iloc[19]
    assert row[6] == history["temperature_2m_max"].iloc[13]
    assert row[-1] == history["precipitation_sum"].iloc[:20].tail(7).mean()


def test_current_weather_retries_rate_limit(monkeypatch):
    rate_limited = requests.Response()
    rate_limited.status_code = 429
    rate_limited.headers["Retry-After"] = "0"
    successful = requests.Response()
    successful.status_code = 200
    successful._content = (
        b'{"current":{"temperature_2m":12},"timezone":"Asia/Kathmandu"}'
    )
    responses = iter([rate_limited, successful])
    monkeypatch.setattr(
        weather_ml.requests,
        "get",
        lambda *args, **kwargs: next(responses),
    )
    monkeypatch.setattr(weather_ml.time, "sleep", lambda _delay: None)

    result = weather_ml.fetch_current_weather(27.70169, 85.3206)

    assert result["current_available"] is True
    assert result["current"]["temperature_2m"] == 12


def test_current_weather_returns_unavailable_after_rate_limit(monkeypatch):
    rate_limited = requests.Response()
    rate_limited.status_code = 429
    rate_limited.headers["Retry-After"] = "0"
    monkeypatch.setattr(
        weather_ml.requests,
        "get",
        lambda *args, **kwargs: rate_limited,
    )
    monkeypatch.setattr(weather_ml.time, "sleep", lambda _delay: None)

    result = weather_ml.fetch_current_weather(27.70169, 85.3206)

    assert result == {
        "current": None,
        "timezone": None,
        "current_available": False,
    }
