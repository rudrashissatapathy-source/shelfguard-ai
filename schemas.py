from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


ProductType = Literal["milk", "tomatoes", "leafy_greens", "bananas", "poultry"]
RiskTier = Literal["GREEN_STANDARD", "AMBER_MARKDOWN", "RED_RESCUE", "SPOILED_DISPOSE"]
FreshnessLabel = Literal["Fresh", "Stale / Ripe", "Spoiled / Rotten"]


class TransitInput(BaseModel):
    product_type: ProductType
    batch_weight_kg: float = Field(..., gt=0)
    origin_city: str = Field(..., min_length=1)
    destination_city: str = Field(..., min_length=1)
    transit_hours: float = Field(..., gt=0)
    storage_temp_c: float
    humidity_pct: float = Field(..., ge=0, le=100)
    ac_failure_hours: float = Field(0.0, ge=0)
    unit_price_override: Optional[float] = Field(default=None, gt=0)


class RoutingDecision(BaseModel):
    risk_tier: RiskTier
    recommended_discount_pct: int = Field(..., ge=0, le=100)
    routing_action: str
    estimated_value_saved_inr: float = Field(..., ge=0)


class TransitOutput(BaseModel):
    remaining_shelf_life_hours: float = Field(..., ge=0)
    static_printed_hours: float = Field(..., gt=0)
    hours_lost_to_conditions: float = Field(..., ge=0)
    route_avg_temp_c: float
    top_risk_factors: List[str]
    decision: RoutingDecision


class VisionOutput(BaseModel):
    detected_item: str
    freshness_label: FreshnessLabel
    freshness_score_pct: float = Field(..., ge=0, le=100)
    confidence_pct: float = Field(..., ge=0, le=100)
    estimated_remaining_hours: float = Field(..., ge=0)
    visual_cues: List[str]
    decision: RoutingDecision


class ImpactEntry(BaseModel):
    batch_id: str
    source_mode: Literal["Transit Simulator", "Produce Quick-Scan"]
    product_type: str
    route_or_label: str
    batch_weight_kg: float = Field(..., gt=0)
    remaining_shelf_life_hours: float = Field(..., ge=0)
    risk_tier: RiskTier
    recommended_discount_pct: int = Field(..., ge=0, le=100)
    food_saved_kg: float = Field(..., ge=0)
    revenue_recovered_inr: float = Field(..., ge=0)
    co2_avoided_kg: float = Field(..., ge=0)
    routing_action: str
    timestamp_ist: Optional[str] = None
