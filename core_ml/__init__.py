"""ML, physics decay, weather enrichment, and vision inference package.

Teammate 1 owns this folder (`feat/ml-engine`).
Teammate 2 imports ONLY `predict_transit_spoilage`, `predict_produce_image`,
and `get_engine_status` from this package (`feat/product-ui`).
"""

from core_ml.mock_engine import (
    get_engine_status,
    predict_produce_image,
    predict_transit_spoilage,
)

__all__ = [
    "predict_transit_spoilage",
    "predict_produce_image",
    "get_engine_status",
]
