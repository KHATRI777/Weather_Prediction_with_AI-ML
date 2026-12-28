"""Flask server for the AI weather prediction dashboard."""

from __future__ import annotations

from functools import lru_cache

import requests
from flask import Flask, jsonify, render_template, request

from weather_ml import (
    fetch_current_weather,
    get_weather_forecast,
    search_locations,
)


app = Flask(__name__)


def validate_coordinates(latitude: str | None, longitude: str | None) -> tuple[float, float]:
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be numbers") from exc
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Coordinates are outside their valid ranges")
    return lat, lon


@lru_cache(maxsize=32)
def cached_forecast(latitude: float, longitude: float) -> dict:
    forecast = get_weather_forecast(latitude, longitude)
    return {
        "predictions": forecast.predictions,
        "training_rows": forecast.training_rows,
        "source_start": forecast.source_start,
        "source_end": forecast.source_end,
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/geocode")
def geocode():
    query = request.args.get("q", "").strip()
    if len(query) < 2:
        return jsonify({"error": "Enter at least two characters"}), 400
    try:
        results = search_locations(query)
    except (requests.RequestException, RuntimeError) as exc:
        return jsonify({"error": f"Geocoding failed: {exc}"}), 502
    return jsonify({"results": results})


@app.get("/api/predict")
def predict():
    try:
        latitude, longitude = validate_coordinates(
            request.args.get("lat"), request.args.get("lon")
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        forecast = cached_forecast(round(latitude, 3), round(longitude, 3))
    except (requests.RequestException, RuntimeError, ValueError) as exc:
        app.logger.exception("Weather prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 502

    try:
        current = fetch_current_weather(latitude, longitude)
    except (requests.RequestException, RuntimeError, ValueError) as exc:
        app.logger.warning("Live current weather unavailable: %s", exc)
        current = {
            "current": None,
            "timezone": None,
            "current_available": False,
        }

    return jsonify(
        {
            "location": {
                "latitude": latitude,
                "longitude": longitude,
                "name": request.args.get("name", "Selected location"),
            },
            "current": current.get("current"),
            "timezone": current.get("timezone"),
            "current_available": current.get("current_available", False),
            "current_notice": (
                "Live current conditions are temporarily unavailable."
                if not current.get("current_available", False)
                else None
            ),
            "model": {
                "name": "Random Forest",
                "type": "AI/ML regression and classification",
                "training_rows": forecast["training_rows"],
                "source_start": forecast["source_start"],
                "source_end": forecast["source_end"],
            },
            "predictions": forecast["predictions"],
        }
    )


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    app.run(debug=True)
