from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from schemas import RiskTier, RoutingDecision


@dataclass(frozen=True)
class ProductSpec:
    key: str
    display_name: str
    unit_label: str
    wholesale_price_inr_per_kg: float
    ideal_temp_c: float
    static_shelf_life_hours: float
    co2_kg_per_kg: float
    safety_cutoff_hours: float


PRODUCT_CATALOG: Dict[str, ProductSpec] = {
    "milk": ProductSpec(
        key="milk",
        display_name="Pasteurized Milk",
        unit_label="L",
        wholesale_price_inr_per_kg=64.0,
        ideal_temp_c=4.0,
        static_shelf_life_hours=96.0,
        co2_kg_per_kg=3.2,
        safety_cutoff_hours=6.0,
    ),
    "tomatoes": ProductSpec(
        key="tomatoes",
        display_name="Fresh Tomatoes",
        unit_label="kg",
        wholesale_price_inr_per_kg=42.0,
        ideal_temp_c=12.0,
        static_shelf_life_hours=144.0,
        co2_kg_per_kg=1.4,
        safety_cutoff_hours=4.0,
    ),
    "leafy_greens": ProductSpec(
        key="leafy_greens",
        display_name="Leafy Greens",
        unit_label="kg",
        wholesale_price_inr_per_kg=75.0,
        ideal_temp_c=3.0,
        static_shelf_life_hours=72.0,
        co2_kg_per_kg=1.8,
        safety_cutoff_hours=4.0,
    ),
    "bananas": ProductSpec(
        key="bananas",
        display_name="Robusta Bananas",
        unit_label="kg",
        wholesale_price_inr_per_kg=48.0,
        ideal_temp_c=13.5,
        static_shelf_life_hours=168.0,
        co2_kg_per_kg=0.9,
        safety_cutoff_hours=4.0,
    ),
    "poultry": ProductSpec(
        key="poultry",
        display_name="Chilled Poultry",
        unit_label="kg",
        wholesale_price_inr_per_kg=230.0,
        ideal_temp_c=2.0,
        static_shelf_life_hours=72.0,
        co2_kg_per_kg=6.9,
        safety_cutoff_hours=6.0,
    ),
}

# Fallback economics for vision-only produce names (e.g., apples from Kaggle dataset)
VISION_ECONOMICS: Dict[str, tuple[float, float, float]] = {
    "apple": (110.0, 1.1, 4.0),
    "banana": (48.0, 0.9, 4.0),
    "bananas": (48.0, 0.9, 4.0),
    "bitter_gourd": (52.0, 1.0, 4.0),
    "capsicum": (78.0, 1.2, 4.0),
    "orange": (70.0, 1.0, 4.0),
    "tomato": (42.0, 1.4, 4.0),
    "tomatoes": (42.0, 1.4, 4.0),
    "leafy_greens": (75.0, 1.8, 4.0),
    "milk": (64.0, 3.2, 6.0),
    "poultry": (230.0, 6.9, 6.0),
}

TIER_META: Dict[RiskTier, Dict[str, str]] = {
    "GREEN_STANDARD": {
        "badge": "GREEN · Standard Retail",
        "color": "#15803D",
        "bg": "#DCFCE7",
        "border": "#86EFAC",
        "headline": "Clear for Standard Retail Dispatch",
    },
    "AMBER_MARKDOWN": {
        "badge": "AMBER · FEFO + Dynamic Markdown",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "headline": "Prioritize FEFO Dark-Store Clearance",
    },
    "RED_RESCUE": {
        "badge": "RED · NGO / Cloud-Kitchen Rescue",
        "color": "#B91C1C",
        "bg": "#FEE2E2",
        "border": "#FCA5A5",
        "headline": "Trigger Same-Day Surplus Rescue",
    },
    "SPOILED_DISPOSE": {
        "badge": "BLOCKED · Bio-Compost / Dispose",
        "color": "#475569",
        "bg": "#E2E8F0",
        "border": "#94A3B8",
        "headline": "Food Safety Hold — Do Not Sell",
    },
}


def get_product_economics(product_key: str) -> tuple[float, float, float]:
    """Return (price_inr_per_kg, co2_kg_per_kg, safety_cutoff_hours)."""
    normalized = product_key.strip().lower().replace(" ", "_")
    if normalized in PRODUCT_CATALOG:
        spec = PRODUCT_CATALOG[normalized]
        return (
            spec.wholesale_price_inr_per_kg,
            spec.co2_kg_per_kg,
            spec.safety_cutoff_hours,
        )
    return VISION_ECONOMICS.get(normalized, (60.0, 1.5, 4.0))


def compute_routing_decision(
    product_type: str,
    batch_weight_kg: float,
    remaining_shelf_life_hours: float,
    unit_price_override: float | None = None,
) -> RoutingDecision:
    """Map remaining shelf life and batch economics into a concrete routing action."""
    default_price_inr, _, safety_cutoff = get_product_economics(product_type)
    price_inr = (
        float(unit_price_override)
        if unit_price_override is not None and unit_price_override > 0
        else default_price_inr
    )
    gross_value_inr = max(batch_weight_kg, 0.0) * price_inr

    if remaining_shelf_life_hours < safety_cutoff:
        return RoutingDecision(
            risk_tier="SPOILED_DISPOSE",
            recommended_discount_pct=0,
            routing_action=(
                "Safety Hold: Remaining shelf life is below the food-safety threshold. "
                "Block retail sale and divert batch to biogas / composting recovery."
            ),
            estimated_value_saved_inr=0.0,
        )

    if remaining_shelf_life_hours < 20.0:
        # Scale rescue discount between 50% (near 20h) and 70% (near safety cutoff)
        span = max(20.0 - safety_cutoff, 1.0)
        urgency = max(0.0, min(1.0, (20.0 - remaining_shelf_life_hours) / span))
        discount_pct = int(round(50 + urgency * 20))
        # Assume 85% absorption through NGO/cloud-kitchen rescue channels
        saved_inr = round(gross_value_inr * (1.0 - discount_pct / 100.0) * 0.85, 2)
        return RoutingDecision(
            risk_tier="RED_RESCUE",
            recommended_discount_pct=discount_pct,
            routing_action=(
                f"Immediate Rescue Dispatch: Offer {discount_pct}% bulk flash rescue to nearby "
                "cloud kitchens or alert local food-rescue NGOs (Feeding India / Robin Hood Army) "
                "for same-evening pickup."
            ),
            estimated_value_saved_inr=saved_inr,
        )

    if remaining_shelf_life_hours < 48.0:
        # Scale FEFO markdown between 15% (near 48h) and 40% (near 20h)
        urgency = max(0.0, min(1.0, (48.0 - remaining_shelf_life_hours) / 28.0))
        discount_pct = int(round(15 + urgency * 25))
        # Assume 92% sell-through at FEFO dark stores
        saved_inr = round(gross_value_inr * (1.0 - discount_pct / 100.0) * 0.92, 2)
        return RoutingDecision(
            risk_tier="AMBER_MARKDOWN",
            recommended_discount_pct=discount_pct,
            routing_action=(
                f"FEFO Priority Dispatch: Route to nearest urban dark store with an automated "
                f"{discount_pct}% dynamic markdown banner instead of long-haul warehousing."
            ),
            estimated_value_saved_inr=saved_inr,
        )

    return RoutingDecision(
        risk_tier="GREEN_STANDARD",
        recommended_discount_pct=0,
        routing_action=(
            "Standard Retail Clearance: Cold chain intact. Proceed with normal regional "
            "distribution and full-margin shelf placement."
        ),
        estimated_value_saved_inr=round(gross_value_inr, 2),
    )


def estimate_avoided_co2_kg(
    product_type: str,
    batch_weight_kg: float,
    risk_tier: RiskTier,
) -> tuple[float, float]:
    """Return (food_saved_kg, co2_avoided_kg) for the impact ledger."""
    _, co2_factor, _ = get_product_economics(product_type)
    if risk_tier == "SPOILED_DISPOSE":
        return 0.0, 0.0
    absorption_rate = {
        "GREEN_STANDARD": 1.0,
        "AMBER_MARKDOWN": 0.92,
        "RED_RESCUE": 0.85,
    }[risk_tier]
    food_saved = round(batch_weight_kg * absorption_rate, 2)
    co2_avoided = round(food_saved * co2_factor, 2)
    return food_saved, co2_avoided
