from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List

import pandas as pd

from app.router import estimate_avoided_co2_kg
from schemas import ImpactEntry, RoutingDecision


IST = timezone(timedelta(hours=5, minutes=30))


def build_impact_entry(
    batch_id: str,
    source_mode: str,
    product_type: str,
    route_or_label: str,
    batch_weight_kg: float,
    remaining_shelf_life_hours: float,
    decision: RoutingDecision,
) -> ImpactEntry:
    """Create a validated ledger entry from a simulator or vision audit result."""
    food_saved_kg, co2_avoided_kg = estimate_avoided_co2_kg(
        product_type=product_type,
        batch_weight_kg=batch_weight_kg,
        risk_tier=decision.risk_tier,
    )
    return ImpactEntry(
        batch_id=batch_id,
        source_mode=source_mode,  # type: ignore[arg-type]
        product_type=product_type,
        route_or_label=route_or_label,
        batch_weight_kg=round(batch_weight_kg, 2),
        remaining_shelf_life_hours=round(remaining_shelf_life_hours, 1),
        risk_tier=decision.risk_tier,
        recommended_discount_pct=decision.recommended_discount_pct,
        food_saved_kg=food_saved_kg,
        revenue_recovered_inr=round(decision.estimated_value_saved_inr, 2),
        co2_avoided_kg=co2_avoided_kg,
        routing_action=decision.routing_action,
        timestamp_ist=datetime.now(IST).strftime("%d %b, %I:%M %p IST"),
    )


def seed_initial_ledger() -> List[ImpactEntry]:
    """Provide 3 realistic baseline entries so the Impact Ledger looks rich on first load."""
    return [
        ImpactEntry(
            batch_id="SG-101",
            source_mode="Transit Simulator",
            product_type="milk",
            route_or_label="Cuttack → Rourkela",
            batch_weight_kg=500.0,
            remaining_shelf_life_hours=31.4,
            risk_tier="AMBER_MARKDOWN",
            recommended_discount_pct=30,
            food_saved_kg=460.0,
            revenue_recovered_inr=20608.0,
            co2_avoided_kg=1472.0,
            routing_action="FEFO Priority Dispatch with 30% dynamic markdown.",
            timestamp_ist="12 Dec, 08:15 AM IST",
        ),
        ImpactEntry(
            batch_id="SG-102",
            source_mode="Transit Simulator",
            product_type="tomatoes",
            route_or_label="Nashik → Bhubaneswar",
            batch_weight_kg=200.0,
            remaining_shelf_life_hours=15.8,
            risk_tier="RED_RESCUE",
            recommended_discount_pct=55,
            food_saved_kg=170.0,
            revenue_recovered_inr=3213.0,
            co2_avoided_kg=238.0,
            routing_action="Immediate Rescue Dispatch to local cloud kitchens & NGOs.",
            timestamp_ist="12 Dec, 09:40 AM IST",
        ),
        ImpactEntry(
            batch_id="SG-103",
            source_mode="Produce Quick-Scan",
            product_type="bananas",
            route_or_label="Spotted Banana (Ripe Surplus)",
            batch_weight_kg=180.0,
            remaining_shelf_life_hours=26.0,
            risk_tier="AMBER_MARKDOWN",
            recommended_discount_pct=35,
            food_saved_kg=165.6,
            revenue_recovered_inr=5166.72,
            co2_avoided_kg=149.04,
            routing_action="FEFO Priority Dispatch to nearby quick-commerce dark stores.",
            timestamp_ist="12 Dec, 10:05 AM IST",
        ),
    ]


def summarize_ledger(entries: List[ImpactEntry]) -> Dict[str, float]:
    """Aggregate cumulative KPI totals across all logged batches."""
    if not entries:
        return {
            "total_batches": 0,
            "total_food_saved_kg": 0.0,
            "total_revenue_inr": 0.0,
            "total_co2_kg": 0.0,
            "rescued_batches": 0,
        }
    return {
        "total_batches": len(entries),
        "total_food_saved_kg": round(sum(e.food_saved_kg for e in entries), 1),
        "total_revenue_inr": round(sum(e.revenue_recovered_inr for e in entries), 0),
        "total_co2_kg": round(sum(e.co2_avoided_kg for e in entries), 1),
        "rescued_batches": sum(
            1 for e in entries if e.risk_tier in ("AMBER_MARKDOWN", "RED_RESCUE")
        ),
    }


def ledger_to_dataframe(entries: List[ImpactEntry]) -> pd.DataFrame:
    """Convert ledger entries to a display-friendly DataFrame."""
    if not entries:
        return pd.DataFrame()
    df = pd.DataFrame([e.model_dump() for e in entries])
    return df.rename(
        columns={
            "batch_id": "Batch ID",
            "source_mode": "Source",
            "product_type": "Product",
            "route_or_label": "Route / Batch",
            "batch_weight_kg": "Weight (kg/L)",
            "remaining_shelf_life_hours": "Rem. Life (h)",
            "risk_tier": "Risk Tier",
            "recommended_discount_pct": "Discount (%)",
            "food_saved_kg": "Food Saved (kg)",
            "revenue_recovered_inr": "Value Saved (₹)",
            "co2_avoided_kg": "CO₂ Avoided (kg)",
            "timestamp_ist": "Logged At",
        }
    )
