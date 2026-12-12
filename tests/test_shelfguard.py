from __future__ import annotations

import io
from PIL import Image

from app.ledger import build_impact_entry, seed_initial_ledger, summarize_ledger
from app.presets import TRANSIT_PRESETS
from app.router import compute_routing_decision
from core_ml import predict_produce_image, predict_transit_spoilage
from schemas import TransitInput


def test_routing_tiers_and_discounts() -> None:
    green = compute_routing_decision("tomatoes", 100.0, 72.0)
    assert green.risk_tier == "GREEN_STANDARD"
    assert green.recommended_discount_pct == 0

    amber = compute_routing_decision("milk", 500.0, 32.0)
    assert amber.risk_tier == "AMBER_MARKDOWN"
    assert 15 <= amber.recommended_discount_pct <= 40

    red = compute_routing_decision("tomatoes", 200.0, 12.0)
    assert red.risk_tier == "RED_RESCUE"
    assert 50 <= red.recommended_discount_pct <= 70

    spoiled = compute_routing_decision("poultry", 150.0, 3.0)
    assert spoiled.risk_tier == "SPOILED_DISPOSE"
    assert spoiled.estimated_value_saved_inr == 0.0


def test_ac_failure_reduces_remaining_shelf_life() -> None:
    base = TransitInput(
        product_type="milk",
        batch_weight_kg=500.0,
        origin_city="Cuttack",
        destination_city="Rourkela",
        transit_hours=8.0,
        storage_temp_c=4.0,
        humidity_pct=75.0,
        ac_failure_hours=0.0,
    )
    failed = base.model_copy(update={"ac_failure_hours": 5.0})

    out_base = predict_transit_spoilage(base)
    out_failed = predict_transit_spoilage(failed)

    assert out_failed.remaining_shelf_life_hours < out_base.remaining_shelf_life_hours
    assert out_failed.hours_lost_to_conditions > out_base.hours_lost_to_conditions
    assert len(out_failed.top_risk_factors) >= 1


def test_all_demo_presets_validate_and_predict() -> None:
    for preset in TRANSIT_PRESETS:
        out = predict_transit_spoilage(preset.payload)
        assert out.remaining_shelf_life_hours >= 0.0
        assert out.static_printed_hours > 0.0
        assert out.decision.risk_tier in {
            "GREEN_STANDARD",
            "AMBER_MARKDOWN",
            "RED_RESCUE",
            "SPOILED_DISPOSE",
        }


def test_vision_stub_distinguishes_bright_vs_dark_produce() -> None:
    fresh_img = Image.new("RGB", (64, 64), (220, 40, 40))
    buf_fresh = io.BytesIO()
    fresh_img.save(buf_fresh, format="PNG")

    rotten_img = Image.new("RGB", (64, 64), (35, 25, 20))
    buf_rotten = io.BytesIO()
    rotten_img.save(buf_rotten, format="PNG")

    res_fresh = predict_produce_image(buf_fresh.getvalue(), product_hint="apple", storage_temp_c=6.0)
    res_rotten = predict_produce_image(buf_rotten.getvalue(), product_hint="tomato", storage_temp_c=28.0)

    assert res_fresh.freshness_score_pct > res_rotten.freshness_score_pct
    assert res_fresh.estimated_remaining_hours > res_rotten.estimated_remaining_hours


def test_impact_ledger_summary() -> None:
    entries = seed_initial_ledger()
    out = predict_transit_spoilage(TRANSIT_PRESETS[0].payload)
    new_entry = build_impact_entry(
        batch_id="SG-999",
        source_mode="Transit Simulator",
        product_type="milk",
        route_or_label="Cuttack → Rourkela",
        batch_weight_kg=500.0,
        remaining_shelf_life_hours=out.remaining_shelf_life_hours,
        decision=out.decision,
    )
    entries.append(new_entry)
    summary = summarize_ledger(entries)
    assert summary["total_batches"] == 4
    assert summary["total_food_saved_kg"] > 0
    assert summary["total_revenue_inr"] > 0
    assert summary["total_co2_kg"] > 0


def test_streamlit_ui_end_to_end() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    entrypoint = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(entrypoint, default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 3

    # Click a second demo preset and commit a batch to the Impact Ledger
    at.button(key="preset_nashik_tomatoes_haul").click().run()
    assert len(at.exception) == 0
    assert at.session_state["transit_product_type"] == "tomatoes"

    initial_count = len(at.session_state["ledger_entries"])
    at.button(key="log_transit_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == initial_count + 1

    # Click a sample produce scan button and commit scan to the Impact Ledger
    at.button(key="sample_fresh_apple.png").click().run()
    assert len(at.exception) == 0
    assert at.session_state["scan_product_hint"] == "apple"

    at.button(key="log_scan_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == initial_count + 2

