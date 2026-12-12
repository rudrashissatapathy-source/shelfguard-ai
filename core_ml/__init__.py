"""ML, physics decay, weather enrichment, and vision inference package.

Teammate 1 owns this folder (`feat/ml-engine`).
Teammate 2 imports ONLY `predict_transit_spoilage`, `predict_produce_image`,
and `get_engine_status` from this package (`feat/product-ui`).
"""

from __future__ import annotations

from typing import Dict, Optional, Union

from core_ml.mock_engine import (
    get_engine_status as _mock_get_engine_status,
    mock_predict_transit,
    mock_scan_image,
)
from core_ml.transit_model import (
    get_transit_model_status,
    is_transit_model_available,
    predict_transit_spoilage as _ml_predict_transit_spoilage,
)
from core_ml.vision_model import (
    get_vision_model_status,
    is_vision_model_available,
    predict_produce_image as _onnx_predict_produce_image,
)
from core_ml.weather import get_weather_status
from schemas import TransitInput, TransitOutput, VisionOutput


def predict_transit_spoilage(
    payload: Union[TransitInput, dict],
    unit_price_override: Optional[float] = None,
) -> TransitOutput:
    """Predict transit spoilage using the trained XGBoost + SHAP model when present.

    Falls back to `mock_engine.mock_predict_transit` only if `models/spoilage_model.joblib`
    is missing on disk.
    """
    if is_transit_model_available():
        return _ml_predict_transit_spoilage(payload, unit_price_override=unit_price_override)
    return mock_predict_transit(payload, unit_price_override=unit_price_override)


def predict_produce_image(
    image_bytes: bytes,
    product_hint: Optional[str] = None,
    storage_temp_c: float = 24.0,
    batch_weight_kg: float = 100.0,
    unit_price_override: Optional[float] = None,
) -> VisionOutput:
    """Inspect produce freshness using ONNX Runtime MobileNet when present.

    Falls back to `mock_engine.mock_scan_image` only if `models/produce_vision.onnx`
    is missing on disk.
    """
    if is_vision_model_available():
        return _onnx_predict_produce_image(
            image_bytes=image_bytes,
            product_hint=product_hint,
            storage_temp_c=storage_temp_c,
            batch_weight_kg=batch_weight_kg,
            unit_price_override=unit_price_override,
        )
    effective_hint = None if (product_hint or "").strip().lower() in {"", "auto-detect", "auto_detect", "auto"} else product_hint
    return mock_scan_image(
        image_bytes=image_bytes,
        product_hint=effective_hint,
        storage_temp_c=storage_temp_c,
        batch_weight_kg=batch_weight_kg,
        unit_price_override=unit_price_override,
    )


def get_engine_status() -> Dict[str, str]:
    """Report active inference backend mode for UI diagnostics."""
    mock_status = _mock_get_engine_status()
    transit_ready = is_transit_model_available()
    vision_ready = is_vision_model_available()
    return {
        "transit_model": get_transit_model_status() if transit_ready else mock_status["transit_model"],
        "vision_model": get_vision_model_status() if vision_ready else mock_status["vision_model"],
        "weather_source": get_weather_status() if transit_ready else mock_status["weather_source"],
    }


__all__ = [
    "predict_transit_spoilage",
    "predict_produce_image",
    "get_engine_status",
]
