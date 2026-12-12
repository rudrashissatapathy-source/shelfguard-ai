from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import numpy as np
import requests
from PIL import Image

import core_ml
from app.presets import ASSETS_SAMPLES_DIR, CITY_OPTIONS
from core_ml import get_engine_status, predict_produce_image, predict_transit_spoilage
from core_ml.transit_model import is_transit_model_available
from core_ml.vision_model import (
    _center_square_crop,
    _map_freshness_and_hours,
    _preprocess_ensemble_crops,
    _preprocess_image,
    is_vision_model_available,
)
from core_ml.weather import (
    OFFLINE_CITY_WEATHER,
    _CITY_CACHE,
    get_city_weather,
    get_route_weather,
)
from schemas import ProductType, TransitInput, VisionOutput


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
    assert core_ml.predict_produce_image is predict_produce_image


def test_all_city_options_have_offline_weather_fallback() -> None:
    for city in CITY_OPTIONS:
        assert city.strip().lower() in OFFLINE_CITY_WEATHER


def test_vision_preprocessing_handles_modes_and_normalizes() -> None:
    img = Image.new("RGBA", (80, 120), (255, 128, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    tensor = _preprocess_image(buf.getvalue(), img_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_onnx_vision_inference_on_sample_images() -> None:
    assert is_vision_model_available() is True
    assert "ONNX" in get_engine_status()["vision_model"]

    fresh_apple = (ASSETS_SAMPLES_DIR / "fresh_apple.png").read_bytes()
    out_apple = predict_produce_image(
        fresh_apple,
        product_hint="apple",
        storage_temp_c=4.0,
        batch_weight_kg=120.0,
    )
    assert isinstance(out_apple, VisionOutput)
    assert out_apple.detected_item == "Apple"
    assert out_apple.freshness_label == "Fresh"
    assert out_apple.confidence_pct >= 90.0
    assert out_apple.freshness_score_pct >= 90.0
    assert out_apple.decision.risk_tier == "GREEN_STANDARD"

    rotten_tomato = (ASSETS_SAMPLES_DIR / "rotten_tomato.png").read_bytes()
    out_tomato = predict_produce_image(
        rotten_tomato,
        product_hint="tomato",
        storage_temp_c=29.0,
        batch_weight_kg=95.0,
    )
    assert isinstance(out_tomato, VisionOutput)
    assert out_tomato.detected_item == "Tomato"
    assert out_tomato.freshness_label == "Spoiled / Rotten"
    assert out_tomato.confidence_pct >= 90.0
    assert out_tomato.estimated_remaining_hours < out_apple.estimated_remaining_hours
    assert out_tomato.decision.risk_tier == "SPOILED_DISPOSE"


def test_missing_vision_model_falls_back_to_mock_engine() -> None:
    sample_bytes = (ASSETS_SAMPLES_DIR / "fresh_apple.png").read_bytes()
    with patch("core_ml.is_vision_model_available", return_value=False):
        status = get_engine_status()
        assert "Stub" in status["vision_model"]
        out = predict_produce_image(
            sample_bytes,
            product_hint="apple",
            storage_temp_c=4.0,
            batch_weight_kg=100.0,
        )
        assert isinstance(out, VisionOutput)
        assert out.detected_item == "Apple"


def test_vision_center_square_and_inner_crop_ensemble() -> None:
    # Rectangular image with bright red center (apple-like) and dark outer border
    img = Image.new("RGB", (200, 100), (25, 25, 25))
    for x in range(60, 140):
        for y in range(15, 85):
            img.putpixel((x, y), (220, 40, 40))

    full_sq = _center_square_crop(img, crop_fraction=1.0)
    inner_sq = _center_square_crop(img, crop_fraction=0.65)
    assert full_sq.size == (100, 100)
    assert inner_sq.size == (65, 65)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    batch = _preprocess_ensemble_crops(buf.getvalue(), img_size=224)
    assert batch.shape == (2, 3, 224, 224)
    assert batch.dtype == np.float32
    assert np.isfinite(batch).all()


def test_vision_constrained_produce_type_vs_auto_detect() -> None:
    fresh_apple = (ASSETS_SAMPLES_DIR / "fresh_apple.png").read_bytes()

    auto_out = predict_produce_image(fresh_apple, product_hint="Auto-Detect", storage_temp_c=4.0)
    assert auto_out.detected_item == "Apple"

    constrained_out = predict_produce_image(fresh_apple, product_hint="tomato", storage_temp_c=4.0)
    assert constrained_out.detected_item == "Tomato"
    assert "Locked to Tomato" in constrained_out.visual_cues[0]


def test_vision_stale_probability_thresholds() -> None:
    lbl_fresh, hrs_fresh = _map_freshness_and_hours("tomato", stale_prob=0.44, storage_temp_c=12.0)
    assert lbl_fresh == "Fresh"

    lbl_aging, hrs_aging = _map_freshness_and_hours("tomato", stale_prob=0.58, storage_temp_c=12.0)
    assert lbl_aging == "Stale / Ripe"

    lbl_stale, hrs_stale = _map_freshness_and_hours("tomato", stale_prob=0.70, storage_temp_c=12.0)
    assert lbl_stale == "Spoiled / Rotten"
    assert hrs_fresh > hrs_aging > hrs_stale


def test_streamlit_tab2_auto_detect_default_and_stale_metric_label() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    entrypoint = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(entrypoint, default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert at.session_state["scan_product_hint"] == "Auto-Detect"

    at.button(key="sample_rotten_tomato.png").click().run()
    assert len(at.exception) == 0
    metric_values = [m.value for m in at.metric]
    assert "Stale" in metric_values
    assert "Spoiled / Rotten" not in metric_values

