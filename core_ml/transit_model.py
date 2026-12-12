from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import shap

from app.router import PRODUCT_CATALOG, compute_routing_decision
from core_ml.weather import RouteWeather, get_route_weather
from schemas import TransitInput, TransitOutput

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "spoilage_model.joblib"

PRODUCT_CATEGORIES: List[str] = ["milk", "tomatoes", "leafy_greens", "bananas", "poultry"]

DEFAULT_FEATURE_COLUMNS: List[str] = [
    "transit_hours",
    "storage_temp_c",
    "humidity_pct",
    "ac_failure_hours",
    "route_avg_temp_c",
    "route_avg_humidity_pct",
    "ideal_temp_c",
    "static_shelf_life_hours",
    "product_milk",
    "product_tomatoes",
    "product_leafy_greens",
    "product_bananas",
    "product_poultry",
]

_CONDITION_FEATURES = (
    "ac_failure_hours",
    "storage_temp_c",
    "transit_hours",
    "route_avg_temp_c",
    "humidity_pct",
    "route_avg_humidity_pct",
)


def is_transit_model_available(model_path: Path = DEFAULT_MODEL_PATH) -> bool:
    """Return True if the trained XGBoost spoilage artifact exists on disk."""
    return model_path.is_file()


@lru_cache(maxsize=2)
def _load_bundle(model_path_str: str) -> Dict[str, Any]:
    """Load and cache the trained XGBoost artifact and its SHAP TreeExplainer."""
    artifact = joblib.load(model_path_str)
    model = artifact["model"]
    explainer = shap.TreeExplainer(model)
    return {
        "model": model,
        "feature_columns": artifact.get("feature_columns", DEFAULT_FEATURE_COLUMNS),
        "metrics": artifact.get("metrics", {}),
        "model_version": artifact.get("model_version", "1.0.0"),
        "explainer": explainer,
    }


def get_transit_model_status(model_path: Path = DEFAULT_MODEL_PATH) -> str:
    """Return human-readable status string for sidebar diagnostics."""
    if not is_transit_model_available(model_path):
        return "Physics-Calibrated Mock Fallback (Missing models/spoilage_model.joblib)"
    bundle = _load_bundle(str(model_path.resolve()))
    r2 = bundle.get("metrics", {}).get("r2")
    if isinstance(r2, (int, float)):
        return f"XGBoost Q10 + SHAP TreeExplainer (R²={r2:.3f})"
    return "XGBoost Q10 + SHAP TreeExplainer"


def _build_feature_row(
    data: TransitInput,
    route_weather: RouteWeather,
    feature_columns: List[str],
    *,
    ideal_reference: bool = False,
) -> pd.DataFrame:
    """Build single-row feature DataFrame matching the trained XGBoost schema."""
    spec = PRODUCT_CATALOG[data.product_type]
    if ideal_reference:
        row: Dict[str, float] = {
            "transit_hours": float(data.transit_hours),
            "storage_temp_c": float(spec.ideal_temp_c),
            "humidity_pct": 70.0,
            "ac_failure_hours": 0.0,
            "route_avg_temp_c": 24.0,
            "route_avg_humidity_pct": 65.0,
            "ideal_temp_c": float(spec.ideal_temp_c),
            "static_shelf_life_hours": float(spec.static_shelf_life_hours),
        }
    else:
        effective_ac_fail = min(float(data.ac_failure_hours), float(data.transit_hours))
        row = {
            "transit_hours": float(data.transit_hours),
            "storage_temp_c": float(data.storage_temp_c),
            "humidity_pct": float(data.humidity_pct),
            "ac_failure_hours": effective_ac_fail,
            "route_avg_temp_c": float(route_weather.route_avg_temp_c),
            "route_avg_humidity_pct": float(route_weather.route_avg_humidity_pct),
            "ideal_temp_c": float(spec.ideal_temp_c),
            "static_shelf_life_hours": float(spec.static_shelf_life_hours),
        }

    for cat in PRODUCT_CATEGORIES:
        row[f"product_{cat}"] = 1.0 if cat == data.product_type else 0.0

    return pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)


def _compute_shap_vector(explainer: shap.TreeExplainer, df: pd.DataFrame) -> np.ndarray:
    """Extract 1D SHAP value array for a single feature row."""
    raw = explainer.shap_values(df)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        return arr[0]
    return arr.ravel()


def _format_negative_driver(
    feature: str,
    shap_delta: float,
    data: TransitInput,
    route_weather: RouteWeather,
) -> Optional[str]:
    spec = PRODUCT_CATALOG[data.product_type]
    loss_h = abs(shap_delta)
    effective_ac_fail = min(data.ac_failure_hours, data.transit_hours)

    if feature == "ac_failure_hours" and effective_ac_fail > 0:
        return (
            f"AC breakdown ({effective_ac_fail:.1f}h without cooling) reduced shelf life "
            f"by ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    if feature == "storage_temp_c":
        return (
            f"Storage temp ({data.storage_temp_c:.1f}°C vs {spec.ideal_temp_c:.1f}°C ideal) "
            f"accelerated decay by ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    if feature == "route_avg_temp_c":
        return (
            f"Hot route ambient weather ({route_weather.route_avg_temp_c:.1f}°C on "
            f"{data.origin_city} → {data.destination_city}) cost ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    if feature == "humidity_pct":
        return (
            f"Elevated chamber humidity ({data.humidity_pct:.0f}%) increased microbial risk "
            f"by ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    if feature == "route_avg_humidity_pct":
        return (
            f"Humid route air ({route_weather.route_avg_humidity_pct:.0f}% RH) added moisture stress "
            f"of ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    if feature == "transit_hours":
        return (
            f"Extended transit duration ({data.transit_hours:.1f}h) reduced remaining life "
            f"by ~{loss_h:.1f}h (SHAP: {shap_delta:+.1f}h)"
        )
    return None


def _format_positive_driver(
    feature: str,
    shap_val: float,
    data: TransitInput,
    route_weather: RouteWeather,
) -> Optional[str]:
    spec = PRODUCT_CATALOG[data.product_type]
    if feature == "ac_failure_hours" and data.ac_failure_hours == 0:
        return f"Uninterrupted AC cooling (0.0h failure) preserved shelf life (SHAP: {shap_val:+.1f}h)"
    if feature == "storage_temp_c" and data.storage_temp_c <= spec.ideal_temp_c + 1.5:
        return (
            f"Cold setpoint ({data.storage_temp_c:.1f}°C near {spec.ideal_temp_c:.1f}°C ideal) "
            f"slowed decay (SHAP: {shap_val:+.1f}h)"
        )
    if feature == "transit_hours":
        return f"Short transit window ({data.transit_hours:.1f}h) limited aging (SHAP: {shap_val:+.1f}h)"
    if feature == "route_avg_temp_c":
        return (
            f"Moderate route ambient temp ({route_weather.route_avg_temp_c:.1f}°C) limited heat load "
            f"(SHAP: {shap_val:+.1f}h)"
        )
    if feature == "humidity_pct":
        return f"Controlled chamber humidity ({data.humidity_pct:.0f}%) kept mold risk low (SHAP: {shap_val:+.1f}h)"
    return None


def explain_shap_attributions(
    explainer: shap.TreeExplainer,
    X_row: pd.DataFrame,
    X_ideal: pd.DataFrame,
    feature_columns: List[str],
    data: TransitInput,
    route_weather: RouteWeather,
    max_factors: int = 3,
) -> List[str]:
    """Convert TreeSHAP feature attributions into plain-English shelf-life explanations."""
    shap_actual = _compute_shap_vector(explainer, X_row)
    shap_ideal = _compute_shap_vector(explainer, X_ideal)

    actual_map = dict(zip(feature_columns, shap_actual))
    delta_map = dict(zip(feature_columns, shap_actual - shap_ideal))

    # Prioritize condition drivers that reduced shelf life relative to an ideal cold-chain trip
    negative_drivers: List[Tuple[float, str]] = []
    for feat in _CONDITION_FEATURES:
        if feat not in delta_map:
            continue
        # For transit_hours, compare against global baseline since X_ideal shares transit_hours
        val = actual_map[feat] if feat == "transit_hours" else delta_map[feat]
        if val <= -0.4:
            msg = _format_negative_driver(feat, val, data, route_weather)
            if msg:
                negative_drivers.append((val, msg))

    negative_drivers.sort(key=lambda item: item[0])
    explanations = [msg for _, msg in negative_drivers[:max_factors]]

    # Fill remaining slots with positive preservation drivers when cold chain is well-maintained
    if len(explanations) < max_factors:
        positive_drivers: List[Tuple[float, str]] = []
        for feat in _CONDITION_FEATURES:
            if feat not in actual_map:
                continue
            val = actual_map[feat]
            if val >= 0.4:
                msg = _format_positive_driver(feat, val, data, route_weather)
                if msg and msg not in explanations:
                    positive_drivers.append((val, msg))
        positive_drivers.sort(key=lambda item: item[0], reverse=True)
        for _, msg in positive_drivers:
            if len(explanations) >= max_factors:
                break
            explanations.append(msg)

    if not explanations:
        explanations.append("Cold chain maintained near optimal setpoint throughout transit (SHAP balanced)")

    return explanations[:max_factors]


def predict_transit_spoilage(
    payload: Union[TransitInput, dict],
    model_path: Path = DEFAULT_MODEL_PATH,
    unit_price_override: Optional[float] = None,
) -> TransitOutput:
    """Predict remaining shelf life with XGBoost + Open-Meteo weather + SHAP explanations."""
    data = payload if isinstance(payload, TransitInput) else TransitInput.model_validate(payload)
    spec = PRODUCT_CATALOG[data.product_type]

    bundle = _load_bundle(str(model_path.resolve()))
    model = bundle["model"]
    feature_columns: List[str] = bundle["feature_columns"]
    explainer: shap.TreeExplainer = bundle["explainer"]

    route_weather = get_route_weather(data.origin_city, data.destination_city)
    X_row = _build_feature_row(data, route_weather, feature_columns, ideal_reference=False)
    X_ideal = _build_feature_row(data, route_weather, feature_columns, ideal_reference=True)

    raw_pred = float(model.predict(X_row)[0])
    remaining_hours = round(float(np.clip(raw_pred, 0.0, spec.static_shelf_life_hours)), 1)

    equivalent_hours_consumed = max(0.0, spec.static_shelf_life_hours - remaining_hours)
    hours_lost_to_conditions = max(
        0.0, round(equivalent_hours_consumed - data.transit_hours, 1)
    )

    top_risk_factors = explain_shap_attributions(
        explainer=explainer,
        X_row=X_row,
        X_ideal=X_ideal,
        feature_columns=feature_columns,
        data=data,
        route_weather=route_weather,
        max_factors=3,
    )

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
        route_avg_temp_c=route_weather.route_avg_temp_c,
        top_risk_factors=top_risk_factors,
        decision=decision,
    )
