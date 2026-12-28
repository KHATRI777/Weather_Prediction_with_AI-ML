import requests

import app


def test_prediction_survives_current_weather_failure(monkeypatch):
    monkeypatch.setattr(
        app,
        "cached_forecast",
        lambda _latitude, _longitude: {
            "predictions": [],
            "training_rows": 100,
            "source_start": "2020-01-01",
            "source_end": "2025-01-01",
        },
    )

    def fail_current_weather(_latitude, _longitude):
        raise requests.HTTPError("429 Client Error")

    monkeypatch.setattr(app, "fetch_current_weather", fail_current_weather)

    response = app.app.test_client().get(
        "/api/predict?lat=27.70169&lon=85.3206&name=Kathmandu"
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["current"] is None
    assert payload["current_available"] is False
    assert payload["current_notice"]
