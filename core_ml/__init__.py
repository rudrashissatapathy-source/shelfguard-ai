"""ML, physics decay, weather enrichment, and vision inference package.

Teammate 1 owns this folder (`feat/ml-engine`).
Teammate 2 imports ONLY `predict_transit_spoilage`, `predict_produce_image`,
and `get_engine_status` from this package (`feat/product-ui`).
"""

from __future__ import annotations

from typing import Dict, Union

from core_ml.mock_engine import (
    get_engine_status as _mock_get_engine_status,
    mock_predict_transit,
    predict_produce_image,
)
from core_ml.transit_model import (
    get_transit_model_status,
    is_transit_model_available,
    predict_transit_spoilage as _ml_predict_transit_spoilage,
)
from core_ml.weather import get_weather_status
from schemas import TransitInput, TransitOutput


def predict_transit_spoilage(payload: Union[TransitInput, dict]) -> TransitOutput:
    """Predict transit spoilage using the trained XGBoost + SHAP model when present.

    Falls back to `mock_engine.mock_predict_transit` only if `models/spoilage_model.joblib`
    is missing on disk.
    """
    if is_transit_model_available():
        return _ml_predict_transit_spoilage(payload)
    return mock_predict_transit(payload)


def get_engine_status() -> Dict[str, str]:
    """Report active inference backend mode for UI diagnostics."""
    mock_status = _mock_get_engine_status()
    if is_transit_model_available():
        return {
            "transit_model": get_transit_model_status(),
            "vision_model": mock_status["vision_model"],
            "weather_source": get_weather_status(),
        }
    return mock_status


__all__ = [
    "predict_transit_spoilage",
    "predict_produce_image",
    "get_engine_status",
]
