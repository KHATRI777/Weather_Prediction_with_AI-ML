import numpy as np
import pandas as pd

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
