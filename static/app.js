const form = document.querySelector("#location-form");
const input = document.querySelector("#location-search");
const resultsBox = document.querySelector("#location-results");
const loading = document.querySelector("#loading");
const errorBox = document.querySelector("#error");
const dashboard = document.querySelector("#dashboard");

function weatherDescription(code) {
  if (code === 0) return "Clear sky";
  if (code <= 3) return "Partly cloudy";
  if (code <= 48) return "Foggy";
  if (code <= 67) return "Rain";
  if (code <= 77) return "Snow";
  if (code <= 82) return "Rain showers";
  if (code <= 86) return "Snow showers";
  return "Thunderstorm";
}

function weatherIcon(code) {
  if (code === 0) return "☀";
  if (code <= 3) return "⛅";
  if (code <= 48) return "🌫";
  if (code <= 67) return "🌧";
  if (code <= 77) return "❄";
  if (code <= 82) return "🌦";
  return "⛈";
}

async function geocode(query) {
  const response = await fetch(`/api/geocode?q=${encodeURIComponent(query)}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Location search failed");
  return data.results;
}

async function loadForecast(location) {
  loading.hidden = false;
  errorBox.hidden = true;
  dashboard.hidden = true;
  resultsBox.hidden = true;
  try {
    const params = new URLSearchParams({
      lat: location.latitude,
      lon: location.longitude,
      name: location.name,
    });
    const response = await fetch(`/api/predict?${params}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed");
    renderForecast(data);
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    loading.hidden = true;
  }
}

function renderForecast(data) {
  document.querySelector("#location-name").textContent = data.location.name;
  const timezone = data.timezone ? ` · ${data.timezone}` : "";
  document.querySelector("#coordinates").textContent =
    `${data.location.latitude.toFixed(3)}, ${data.location.longitude.toFixed(3)}${timezone}`;
  if (data.current_available) {
    document.querySelector("#current-temp").textContent =
      Math.round(data.current.temperature_2m);
    document.querySelector("#current-description").textContent =
      weatherDescription(data.current.weather_code);
    document.querySelector("#feels-like").textContent =
      `${Math.round(data.current.apparent_temperature)}°C`;
    document.querySelector("#humidity").textContent =
      `${data.current.relative_humidity_2m}%`;
    document.querySelector("#wind").textContent =
      `${Math.round(data.current.wind_speed_10m)} km/h`;
  } else {
    document.querySelector("#current-temp").textContent = "--";
    document.querySelector("#current-description").textContent =
      data.current_notice || "Live current conditions unavailable";
    document.querySelector("#feels-like").textContent = "--°C";
    document.querySelector("#humidity").textContent = "--%";
    document.querySelector("#wind").textContent = "-- km/h";
  }
  document.querySelector("#training-rows").textContent =
    data.model.training_rows.toLocaleString();
  document.querySelector("#data-period").textContent =
    `${data.model.source_start} – ${data.model.source_end}`;
  document.querySelector("#updated-at").textContent =
    `Updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;

  renderChart(data.predictions);
  renderCards(data.predictions);
  dashboard.hidden = false;
  dashboard.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderCards(predictions) {
  const grid = document.querySelector("#forecast-grid");
  grid.innerHTML = predictions.map((item) => {
    const date = new Date(`${item.date}T12:00:00`);
    return `<article class="forecast-card">
      <div class="day">${date.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" })}</div>
      <div class="icon">${weatherIcon(item.weather_code)}</div>
      <div class="temps">${Math.round(item.temperature_2m_max)}° / ${Math.round(item.temperature_2m_min)}°</div>
      <div class="rain">${item.precipitation_sum.toFixed(1)} mm rain</div>
    </article>`;
  }).join("");
}

function renderChart(predictions) {
  const canvas = document.querySelector("#temperature-chart");
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);

  const maxes = predictions.map((item) => item.temperature_2m_max);
  const mins = predictions.map((item) => item.temperature_2m_min);
  const low = Math.floor(Math.min(...mins) - 3);
  const high = Math.ceil(Math.max(...maxes) + 3);
  const range = high - low || 1;
  const left = 38;
  const right = 20;
  const top = 20;
  const bottom = 46;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const x = (index) => left + index * plotWidth / (predictions.length - 1);
  const y = (value) => top + (high - value) * plotHeight / range;

  context.font = "12px system-ui";
  context.fillStyle = "#66756d";
  context.strokeStyle = "#dde4df";
  context.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const value = high - i * range / 4;
    const py = top + i * plotHeight / 4;
    context.beginPath();
    context.moveTo(left, py);
    context.lineTo(width - right, py);
    context.stroke();
    context.fillText(`${Math.round(value)}°`, 2, py + 4);
  }

  function draw(values, color) {
    context.beginPath();
    values.forEach((value, index) => {
      const px = x(index);
      const py = y(value);
      if (index === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    });
    context.strokeStyle = color;
    context.lineWidth = 4;
    context.lineJoin = "round";
    context.stroke();
    values.forEach((value, index) => {
      context.beginPath();
      context.arc(x(index), y(value), 5, 0, Math.PI * 2);
      context.fillStyle = color;
      context.fill();
    });
  }

  draw(mins, "#9ad8c7");
  draw(maxes, "#0a8f66");
  predictions.forEach((item, index) => {
    const date = new Date(`${item.date}T12:00:00`);
    context.fillStyle = "#66756d";
    context.textAlign = "center";
    context.fillText(date.toLocaleDateString([], { weekday: "short" }), x(index), height - 16);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const locations = await geocode(input.value);
    resultsBox.innerHTML = "";
    if (!locations.length) {
      resultsBox.innerHTML = `<div class="result">No matching location found.</div>`;
    } else {
      locations.forEach((location) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "result";
        const details = [location.admin1, location.country].filter(Boolean).join(", ");
        button.innerHTML = `<strong>${location.name}</strong><small>${details}</small>`;
        button.addEventListener("click", () => {
          input.value = location.name;
          loadForecast({
            name: location.name,
            latitude: location.latitude,
            longitude: location.longitude,
          });
        });
        resultsBox.appendChild(button);
      });
    }
    resultsBox.hidden = false;
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  }
});
