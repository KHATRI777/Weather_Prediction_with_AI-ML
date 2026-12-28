# WeatherAI

A complete AI/ML weather prediction dashboard built with Flask and scikit-learn.

## Features

- Searches locations through Open-Meteo geocoding.
- Downloads five years of historical daily weather from Open-Meteo.
- Trains four Random Forest models for maximum temperature, minimum temperature,
  precipitation, and weather category.
- Produces a recursive seven-day forecast.
- Displays current conditions, model details, a temperature chart, and daily cards.
- Caches trained forecasts per location for fast repeated requests.
- Keeps ML predictions available when the live current-weather API is rate-limited.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
flask --app app run --debug
```

Open `http://127.0.0.1:5000`.

## Free deployment on Render

1. Push this project to a GitHub repository.
2. In Render, choose **New > Blueprint**.
3. Connect the repository and select the included `render.yaml`.
4. Deploy the free `weatherai` web service.

The free service sleeps after inactivity and may take a few seconds to wake up.
The first prediction for a location can also take longer because the server
downloads historical data and trains the Random Forest models.

## Test

```bash
python -m pytest
```

The app uses Open-Meteo's free API and does not require an API key.
