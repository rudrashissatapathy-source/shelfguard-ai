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


def test_unit_price_override_across_routing_tiers() -> None:
    # GREEN_STANDARD: discount 0%, absorption 1.0
    green_default = compute_routing_decision("tomatoes", 100.0, 72.0, unit_price_override=None)
    assert green_default.risk_tier == "GREEN_STANDARD"
    assert green_default.estimated_value_saved_inr == 4200.0

    green_override = compute_routing_decision("tomatoes", 100.0, 72.0, unit_price_override=80.0)
    assert green_override.risk_tier == "GREEN_STANDARD"
    assert green_override.estimated_value_saved_inr == 8000.0

    # AMBER_MARKDOWN: discount scales between 15-40%, absorption 0.92
    amber = compute_routing_decision("milk", 100.0, 32.0, unit_price_override=100.0)
    assert amber.risk_tier == "AMBER_MARKDOWN"
    expected_amber = round(100.0 * 100.0 * (1.0 - amber.recommended_discount_pct / 100.0) * 0.92, 2)
    assert amber.estimated_value_saved_inr == expected_amber

    # RED_RESCUE: discount scales between 50-70%, absorption 0.85
    red = compute_routing_decision("tomatoes", 100.0, 12.0, unit_price_override=120.0)
    assert red.risk_tier == "RED_RESCUE"
    expected_red = round(100.0 * 120.0 * (1.0 - red.recommended_discount_pct / 100.0) * 0.85, 2)
    assert red.estimated_value_saved_inr == expected_red

    # SPOILED_DISPOSE: always 0 regardless of unit price override
    spoiled = compute_routing_decision("poultry", 150.0, 3.0, unit_price_override=500.0)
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
    empty_summary = summarize_ledger([])
    assert empty_summary["total_batches"] == 0
    assert empty_summary["total_food_saved_kg"] == 0.0
    assert empty_summary["total_revenue_inr"] == 0.0
    assert empty_summary["total_co2_kg"] == 0.0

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
    session_summary = summarize_ledger([new_entry])
    assert session_summary["total_batches"] == 1
    assert session_summary["total_food_saved_kg"] > 0
    assert session_summary["total_revenue_inr"] > 0
    assert session_summary["total_co2_kg"] > 0

    seeded = seed_initial_ledger() + [new_entry]
    seeded_summary = summarize_ledger(seeded)
    assert seeded_summary["total_batches"] == 4


def test_streamlit_ui_end_to_end() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    entrypoint = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(entrypoint, default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 3

    # Fresh session starts with an empty ledger and zeroed Live Session Impact metrics
    assert len(at.session_state["ledger_entries"]) == 0
    metric_values = [m.value for m in at.metric]
    assert "0.0 kg" in metric_values
    assert "₹0" in metric_values

    # Click a second demo preset and commit a batch to the Impact Ledger
    at.button(key="preset_nashik_tomatoes_haul").click().run()
    assert len(at.exception) == 0
    assert at.session_state["transit_product_type"] == "tomatoes"

    at.button(key="log_transit_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == 1

    # Sidebar Live Session Impact updated immediately on the same click (not lagged at 0.0 kg)
    sidebar_food_metric = next(m for m in at.sidebar.metric if m.label == "Food Saved")
    assert sidebar_food_metric.value != "0.0 kg"

    # Unchanged simulation disables Commit button as "Committed to Ledger"
    transit_btn = at.button(key="log_transit_btn")
    assert transit_btn.disabled is True
    assert transit_btn.label == "Committed to Ledger"

    # Changing a parameter (including unit price) re-enables Commit
    at.button(key="preset_puri_greens_clean").click().run()
    assert at.button(key="log_transit_btn").disabled is False
    assert at.session_state["transit_unit_price"] == 75.0

    at.number_input(key="transit_unit_price").set_value(100.0).run()
    assert len(at.exception) == 0
    assert at.session_state["transit_unit_price"] == 100.0

    # Click a sample produce scan button and commit scan to the Impact Ledger
    at.button(key="sample_fresh_apple.png").click().run()
    assert len(at.exception) == 0
    assert at.session_state["scan_product_hint"] == "apple"
    assert at.session_state["scan_unit_price"] == 110.0

    at.button(key="log_scan_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == 2
    assert at.button(key="log_scan_btn").disabled is True
    assert at.button(key="log_scan_btn").label == "Committed to Ledger"

    # Editing scan unit price re-enables scan commit
    at.number_input(key="scan_unit_price").set_value(145.0).run()
    assert len(at.exception) == 0
    assert at.button(key="log_scan_btn").disabled is False

    # Reset back to zero, then verify commit button re-enables and Load Sample History populates preset entries
    at.button(key="reset_ledger_zero_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == 0
    assert at.button(key="log_scan_btn").disabled is False

    at.button(key="load_sample_history_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["ledger_entries"]) == 3
    # Underlying ledger keeps raw RiskTier codes while display dataframe formats human-readable labels
    assert at.session_state["ledger_entries"][0].risk_tier == "AMBER_MARKDOWN"
    rendered_tiers = set(at.dataframe[0].value["Risk Tier"].tolist())
    assert "Markdown / Surplus" in rendered_tiers
    assert "AMBER_MARKDOWN" not in rendered_tiers

