from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from schemas import TransitInput


ASSETS_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"


@dataclass(frozen=True)
class TransitPreset:
    preset_id: str
    title: str
    subtitle: str
    payload: TransitInput


TRANSIT_PRESETS: List[TransitPreset] = [
    TransitPreset(
        preset_id="cuttack_milk_ac_fail",
        title="500L Milk: Cuttack → Rourkela (AC Breakdown)",
        subtitle="Mid-route reefer compressor trip during Odisha afternoon heat.",
        payload=TransitInput(
            product_type="milk",
            batch_weight_kg=500.0,
            origin_city="Cuttack",
            destination_city="Rourkela",
            transit_hours=7.5,
            storage_temp_c=6.5,
            humidity_pct=78.0,
            ac_failure_hours=3.5,
        ),
    ),
    TransitPreset(
        preset_id="nashik_tomatoes_haul",
        title="200kg Tomatoes: Nashik → Bhubaneswar",
        subtitle="Interstate highway haul with 4h cooling dip at Raipur checkpoint.",
        payload=TransitInput(
            product_type="tomatoes",
            batch_weight_kg=200.0,
            origin_city="Nashik",
            destination_city="Bhubaneswar",
            transit_hours=28.0,
            storage_temp_c=17.5,
            humidity_pct=74.0,
            ac_failure_hours=4.5,
        ),
    ),
    TransitPreset(
        preset_id="puri_greens_clean",
        title="150kg Leafy Greens: Puri → Bhubaneswar",
        subtitle="Short morning farm-to-dark-store run with intact cold chain.",
        payload=TransitInput(
            product_type="leafy_greens",
            batch_weight_kg=150.0,
            origin_city="Puri",
            destination_city="Bhubaneswar",
            transit_hours=2.5,
            storage_temp_c=3.5,
            humidity_pct=82.0,
            ac_failure_hours=0.0,
        ),
    ),
    TransitPreset(
        preset_id="balasore_poultry_critical",
        title="300kg Poultry: Balasore → Cuttack (Severe Failure)",
        subtitle="Extended cooling outage on high-risk protein cargo.",
        payload=TransitInput(
            product_type="poultry",
            batch_weight_kg=300.0,
            origin_city="Balasore",
            destination_city="Cuttack",
            transit_hours=6.5,
            storage_temp_c=9.5,
            humidity_pct=84.0,
            ac_failure_hours=4.5,
        ),
    ),
]

CITY_OPTIONS: List[str] = [
    "Bhubaneswar",
    "Cuttack",
    "Rourkela",
    "Puri",
    "Balasore",
    "Sambalpur",
    "Berhampur",
    "Nashik",
    "Kolkata",
    "Visakhapatnam",
    "Raipur",
    "Delhi",
    "Mumbai",
    "Bengaluru",
    "Chennai",
    "Hyderabad",
    "Pune",
]

SAMPLE_PRODUCE_SPECS: Dict[str, Dict[str, str]] = {
    "fresh_apple.png": {
        "label": "Fresh Apple (Crisp Grade-A)",
        "product_hint": "apple",
        "batch_weight_kg": "120",
        "storage_temp_c": "4.0",
    },
    "ripe_banana.png": {
        "label": "Spotted Banana (Ripe Surplus)",
        "product_hint": "banana",
        "batch_weight_kg": "180",
        "storage_temp_c": "18.0",
    },
    "rotten_tomato.png": {
        "label": "Damaged Tomato (Mold/Bruising)",
        "product_hint": "tomato",
        "batch_weight_kg": "95",
        "storage_temp_c": "29.0",
    },
}
