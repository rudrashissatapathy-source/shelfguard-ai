from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from app.router import PRODUCT_CATALOG, compute_routing_decision
from schemas import FreshnessLabel, TransitInput, TransitOutput, VisionOutput


# Representative Indian city ambient temperatures (°C) used until Open-Meteo is wired in Phase 2
_CITY_AMBIENT_TEMP_C: Dict[str, float] = {
    "bhubaneswar": 33.5,
    "cuttack": 34.0,
    "rourkela": 35.5,
    "puri": 31.0,
    "balasore": 32.5,
    "sambalpur": 36.5,
    "berhampur": 32.0,
    "nashik": 31.5,
    "kolkata": 33.0,
    "visakhapatnam": 32.5,
    "raipur": 37.0,
}


def get_engine_status() -> Dict[str, str]:
    """Report current inference backend mode for UI diagnostics."""
    return {
        "transit_model": "Physics-Calibrated Mock (Q10 Stub)",
        "vision_model": "Heuristic Color/Texture Stub (Awaiting MobileNetV3 .pth)",
        "weather_source": "City Ambient Lookup Stub (Awaiting Open-Meteo)",
    }


def _estimate_route_ambient_temp(origin_city: str, destination_city: str) -> float:
    t1 = _CITY_AMBIENT_TEMP_C.get(origin_city.strip().lower(), 33.0)
    t2 = _CITY_AMBIENT_TEMP_C.get(destination_city.strip().lower(), 33.0)
    return round((t1 + t2) / 2.0, 1)


def mock_predict_transit(
    payload: Union[TransitInput, dict],
    unit_price_override: Optional[float] = None,
) -> TransitOutput:
    """Phase 1 Q10 thermal-decay stub matching the frozen TransitOutput schema.

    Teammate 1 will swap this in Phase 2 with `spoilage_model.joblib` + SHAP + Open-Meteo.
    """
    data = payload if isinstance(payload, TransitInput) else TransitInput.model_validate(payload)
    spec = PRODUCT_CATALOG[data.product_type]

    route_avg_temp = _estimate_route_ambient_temp(data.origin_city, data.destination_city)
    effective_ac_fail = min(data.ac_failure_hours, data.transit_hours)
    normal_transit_hours = max(data.transit_hours - effective_ac_fail, 0.0)

    # During AC failure, cargo chamber warms partway toward ambient route temperature
    failure_temp_c = max(data.storage_temp_c, min(route_avg_temp - 2.0, data.storage_temp_c + 16.5))

    # Q10 ~ 2.2 biological spoilage acceleration per 10°C above ideal storage temp
    q10 = 2.2
    normal_rate = q10 ** ((data.storage_temp_c - spec.ideal_temp_c) / 10.0)
    failure_rate = q10 ** ((failure_temp_c - spec.ideal_temp_c) / 10.0)
    humidity_penalty = 1.0 + max(0.0, (data.humidity_pct - 80.0)) * 0.008

    equivalent_hours_consumed = (
        normal_transit_hours * normal_rate + effective_ac_fail * failure_rate
    ) * humidity_penalty

    remaining_hours = max(0.0, round(spec.static_shelf_life_hours - equivalent_hours_consumed, 1))
    hours_lost_to_conditions = max(
        0.0, round(equivalent_hours_consumed - data.transit_hours, 1)
    )

    risk_factors: List[str] = []
    if effective_ac_fail > 0:
        risk_factors.append(
            f"AC breakdown ({effective_ac_fail:.1f}h near {failure_temp_c:.1f}°C) accelerated decay by {failure_rate:.1f}x"
        )
    if data.storage_temp_c > spec.ideal_temp_c + 2.0:
        risk_factors.append(
            f"Storage temp ({data.storage_temp_c:.1f}°C) exceeded ideal {spec.ideal_temp_c:.1f}°C target"
        )
    if route_avg_temp >= 33.0:
        risk_factors.append(
            f"High route ambient heat ({route_avg_temp:.1f}°C on {data.origin_city} → {data.destination_city})"
        )
    if data.humidity_pct >= 80.0:
        risk_factors.append(
            f"Elevated chamber humidity ({data.humidity_pct:.0f}%) increased microbial risk"
        )
    if not risk_factors:
        risk_factors.append("Cold chain maintained near optimal setpoint throughout transit")
    risk_factors = risk_factors[:3]

    decision = compute_routing_decision(
        product_type=data.product_type,
        batch_weight_kg=data.batch_weight_kg,
        remaining_shelf_life_hours=remaining_hours,
        unit_price_override=unit_price_override if unit_price_override is not None else data.unit_price_override,
    )

    return TransitOutput(
        remaining_shelf_life_hours=remaining_hours,
        static_printed_hours=spec.static_shelf_life_hours,
        hours_lost_to_conditions=hours_lost_to_conditions,
        route_avg_temp_c=route_avg_temp,
        top_risk_factors=risk_factors,
        decision=decision,
    )


def _analyze_image_heuristics(image_bytes: bytes) -> Tuple[float, List[str]]:
    """Estimate surface freshness from RGB color/dark-spot ratio for responsive Phase 1 demo."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((128, 128))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = (r + g + b) / 3.0
    saturation = np.max(arr, axis=2) - np.min(arr, axis=2)

    dark_spot_ratio = float(np.mean(brightness < 0.28))
    vivid_color_ratio = float(np.mean((saturation > 0.35) & (brightness > 0.30)))
    brownish_ratio = float(np.mean((r > g) & (g > b) & (brightness < 0.48) & (saturation < 0.45)))

    score = 86.0 + vivid_color_ratio * 18.0 - dark_spot_ratio * 120.0 - brownish_ratio * 55.0
    score = float(np.clip(score, 8.0, 97.0))

    cues: List[str] = []
    if dark_spot_ratio > 0.14:
        cues.append(f"Dark surface lesions / bruising detected ({dark_spot_ratio * 100:.0f}% area)")
    if brownish_ratio > 0.18:
        cues.append("Enzymatic browning & dull skin discoloration visible")
    if vivid_color_ratio > 0.40 and dark_spot_ratio < 0.08:
        cues.append("High pigment vibrancy with uniform skin firmness")
    if not cues:
        cues.append("Moderate surface texture variation consistent with mid-shelf maturity")
    return round(score, 1), cues[:3]


def mock_scan_image(
    image_bytes: bytes,
    product_hint: Optional[str] = None,
    storage_temp_c: float = 24.0,
    batch_weight_kg: float = 100.0,
    unit_price_override: Optional[float] = None,
) -> VisionOutput:
    """Phase 1 vision stub matching the frozen VisionOutput schema.

    Teammate 1 will replace internals with MobileNetV3 (`produce_vision.pth`) in Phase 2.
    """
    score_pct, visual_cues = _analyze_image_heuristics(image_bytes)

    # Adjust remaining hours by ambient/storage temperature
    temp_factor = max(0.45, 1.0 - max(0.0, storage_temp_c - 8.0) * 0.022)
    detected_item = (product_hint or "Tomato").strip().title()

    if score_pct >= 72.0:
        freshness_label: FreshnessLabel = "Fresh"
        base_hours = 78.0
        confidence = 91.5
    elif score_pct >= 42.0:
        freshness_label = "Stale / Ripe"
        base_hours = 28.0
        confidence = 86.2
    else:
        freshness_label = "Spoiled / Rotten"
        base_hours = 3.5
        confidence = 93.4

    remaining_hours = round(base_hours * temp_factor, 1)
    if storage_temp_c >= 25.0:
        visual_cues = (visual_cues + [f"Warm ambient storage ({storage_temp_c:.0f}°C) shortens window"])[:3]

    decision = compute_routing_decision(
        product_type=detected_item.lower(),
        batch_weight_kg=batch_weight_kg,
        remaining_shelf_life_hours=remaining_hours,
        unit_price_override=unit_price_override,
    )

    return VisionOutput(
        detected_item=detected_item,
        freshness_label=freshness_label,
        freshness_score_pct=score_pct,
        confidence_pct=confidence,
        estimated_remaining_hours=remaining_hours,
        visual_cues=visual_cues,
        decision=decision,
    )


# Frozen public signatures agreed between Teammate 1 and Teammate 2
predict_transit_spoilage = mock_predict_transit
predict_produce_image = mock_scan_image
