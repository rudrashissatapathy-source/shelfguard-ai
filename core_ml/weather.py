from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_LIVE_CACHE_TTL_SEC = 900.0
_FALLBACK_CACHE_TTL_SEC = 60.0

# Representative Indian city ambient conditions: (temperature_c, relative_humidity_pct)
OFFLINE_CITY_WEATHER: Dict[str, Tuple[float, float]] = {
    "bhubaneswar": (33.5, 76.0),
    "cuttack": (34.0, 75.0),
    "rourkela": (35.5, 62.0),
    "puri": (31.0, 84.0),
    "balasore": (32.5, 80.0),
    "sambalpur": (36.5, 58.0),
    "berhampur": (32.0, 79.0),
    "nashik": (31.5, 60.0),
    "kolkata": (33.0, 78.0),
    "visakhapatnam": (32.5, 77.0),
    "raipur": (37.0, 52.0),
    "delhi": (34.0, 50.0),
    "mumbai": (31.5, 81.0),
    "bengaluru": (27.5, 66.0),
    "chennai": (33.5, 76.0),
    "hyderabad": (33.0, 58.0),
    "pune": (30.5, 61.0),
}
_DEFAULT_OFFLINE_WEATHER: Tuple[float, float] = (33.0, 74.0)


@dataclass(frozen=True)
class CityWeather:
    city: str
    temp_c: float
    humidity_pct: float
    source: str  # "open-meteo" or "offline-fallback"


@dataclass(frozen=True)
class RouteWeather:
    origin_city: str
    destination_city: str
    origin_temp_c: float
    origin_humidity_pct: float
    destination_temp_c: float
    destination_humidity_pct: float
    route_avg_temp_c: float
    route_avg_humidity_pct: float
    source: str
    is_live: bool


# Cache maps normalized city key -> (expires_at_monotonic, CityWeather)
_CITY_CACHE: Dict[str, Tuple[float, CityWeather]] = {}
_LAST_WEATHER_SOURCE: str = "Open-Meteo Live API (with Offline Fallback)"


def _fallback_city_weather(city: str) -> CityWeather:
    key = city.strip().lower()
    temp_c, humidity_pct = OFFLINE_CITY_WEATHER.get(key, _DEFAULT_OFFLINE_WEATHER)
    return CityWeather(
        city=city.strip() or "Unknown",
        temp_c=round(float(temp_c), 1),
        humidity_pct=round(float(humidity_pct), 1),
        source="offline-fallback",
    )


def _fetch_open_meteo_city(city: str, timeout_sec: float = 3.0) -> Optional[CityWeather]:
    query = city.strip()
    if not query:
        return None

    geo_resp = requests.get(
        GEOCODING_URL,
        params={"name": query, "count": 5, "language": "en", "format": "json"},
        timeout=timeout_sec,
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    results = geo_data.get("results") or []
    if not results:
        return None

    # Prefer Indian cities when multiple matches share a name
    in_matches = [item for item in results if item.get("country_code") == "IN"]
    chosen = in_matches[0] if in_matches else results[0]

    lat = chosen.get("latitude")
    lon = chosen.get("longitude")
    if lat is None or lon is None:
        return None

    forecast_resp = requests.get(
        FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m",
            "timezone": "auto",
        },
        timeout=timeout_sec,
    )
    forecast_resp.raise_for_status()
    current = forecast_resp.json().get("current") or {}

    temp_val = current.get("temperature_2m")
    humidity_val = current.get("relative_humidity_2m")
    if temp_val is None or humidity_val is None:
        return None

    return CityWeather(
        city=query,
        temp_c=round(float(temp_val), 1),
        humidity_pct=round(float(max(0.0, min(100.0, float(humidity_val)))), 1),
        source="open-meteo",
    )


def get_city_weather(
    city: str,
    use_live: bool = True,
    timeout_sec: float = 3.0,
) -> CityWeather:
    """Fetch current city temperature and humidity via Open-Meteo with offline fallback."""
    key = city.strip().lower()
    now = time.monotonic()

    cached = _CITY_CACHE.get(key)
    if cached is not None and cached[0] > now:
        if use_live or cached[1].source == "offline-fallback":
            return cached[1]

    if use_live:
        try:
            live = _fetch_open_meteo_city(city, timeout_sec=timeout_sec)
            if live is not None:
                _CITY_CACHE[key] = (now + _LIVE_CACHE_TTL_SEC, live)
                return live
        except (requests.RequestException, ValueError, TypeError, KeyError):
            pass

    fallback = _fallback_city_weather(city)
    _CITY_CACHE[key] = (now + _FALLBACK_CACHE_TTL_SEC, fallback)
    return fallback


def get_route_weather(
    origin_city: str,
    destination_city: str,
    use_live: bool = True,
    timeout_sec: float = 3.0,
) -> RouteWeather:
    """Compute average ambient temperature and humidity along an origin-destination route."""
    global _LAST_WEATHER_SOURCE

    origin = get_city_weather(origin_city, use_live=use_live, timeout_sec=timeout_sec)
    if origin_city.strip().lower() == destination_city.strip().lower():
        dest = origin
    else:
        dest = get_city_weather(destination_city, use_live=use_live, timeout_sec=timeout_sec)

    avg_temp = round((origin.temp_c + dest.temp_c) / 2.0, 1)
    avg_humidity = round((origin.humidity_pct + dest.humidity_pct) / 2.0, 1)

    if origin.source == "open-meteo" and dest.source == "open-meteo":
        source_label = "Open-Meteo Live API"
        is_live = True
    elif origin.source == "open-meteo" or dest.source == "open-meteo":
        source_label = "Open-Meteo Live API (Partial Offline Fallback)"
        is_live = True
    else:
        source_label = "Offline City Weather Lookup (Open-Meteo Fallback)"
        is_live = False

    _LAST_WEATHER_SOURCE = source_label

    return RouteWeather(
        origin_city=origin.city,
        destination_city=dest.city,
        origin_temp_c=origin.temp_c,
        origin_humidity_pct=origin.humidity_pct,
        destination_temp_c=dest.temp_c,
        destination_humidity_pct=dest.humidity_pct,
        route_avg_temp_c=avg_temp,
        route_avg_humidity_pct=avg_humidity,
        source=source_label,
        is_live=is_live,
    )


def get_weather_status() -> str:
    """Return human-readable weather backend status for UI diagnostics."""
    return _LAST_WEATHER_SOURCE
