from __future__ import annotations

from unittest.mock import MagicMock, patch

import requests

import core_ml
from core_ml import get_engine_status, predict_transit_spoilage
from core_ml.transit_model import is_transit_model_available
from core_ml.weather import _CITY_CACHE, get_city_weather, get_route_weather
from schemas import ProductType, TransitInput


def test_weather_open_meteo_live_and_fallback() -> None:
    _CITY_CACHE.clear()

    def _mock_get(url: str, params: dict, timeout: float):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "geocoding-api" in url:
            resp.json.return_value = {
                "results": [{"latitude": 20.2961, "longitude": 85.8245, "country_code": "IN"}]
            }
        else:
            resp.json.return_value = {
                "current": {"temperature_2m": 31.4, "relative_humidity_2m": 74.0}
            }
        return resp

    with patch("core_ml.weather.requests.get", side_effect=_mock_get):
        live = get_city_weather("Bhubaneswar", use_live=True)
        assert live.source == "open-meteo"
        assert live.temp_c == 31.4
        assert live.humidity_pct == 74.0

    _CITY_CACHE.clear()
    with patch("core_ml.weather.requests.get", side_effect=requests.RequestException("offline")):
        route = get_route_weather("Cuttack", "Rourkela", use_live=True)
        assert route.is_live is False
        assert "Fallback" in route.source
        assert route.route_avg_temp_c == 34.8
        assert route.route_avg_humidity_pct == 68.5


def test_real_transit_model_all_product_categories_and_shap() -> None:
    assert is_transit_model_available() is True

    categories: list[ProductType] = ["milk", "tomatoes", "leafy_greens", "bananas", "poultry"]
    for product in categories:
        payload = TransitInput(
            product_type=product,
            batch_weight_kg=250.0,
            origin_city="Bhubaneswar",
            destination_city="Cuttack",
            transit_hours=10.0,
            storage_temp_c=8.0,
            humidity_pct=80.0,
            ac_failure_hours=2.5,
        )
        out = predict_transit_spoilage(payload)
        assert 0.0 <= out.remaining_shelf_life_hours <= out.static_printed_hours
        assert len(out.top_risk_factors) >= 1
        assert any("SHAP:" in factor for factor in out.top_risk_factors)


def test_missing_model_falls_back_to_mock_engine() -> None:
    status_live = get_engine_status()
    assert "XGBoost" in status_live["transit_model"]

    payload = TransitInput(
        product_type="milk",
        batch_weight_kg=100.0,
        origin_city="Cuttack",
        destination_city="Puri",
        transit_hours=6.0,
        storage_temp_c=4.0,
        humidity_pct=70.0,
        ac_failure_hours=0.0,
    )

    with patch("core_ml.is_transit_model_available", return_value=False):
        status_fallback = get_engine_status()
        assert "Mock" in status_fallback["transit_model"]
        out = predict_transit_spoilage(payload)
        assert out.remaining_shelf_life_hours > 0.0
        assert out.decision.risk_tier == "GREEN_STANDARD"


def test_streamlit_entrypoint_imports_cleanly() -> None:
    import app.streamlit_app
    import streamlit_app

    assert callable(app.streamlit_app.main)
    assert callable(streamlit_app.main)
    assert core_ml.predict_transit_spoilage is predict_transit_spoilage
