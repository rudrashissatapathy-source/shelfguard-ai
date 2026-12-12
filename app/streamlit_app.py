from __future__ import annotations

import hashlib
import sys
from pathlib import Path

# Ensure repo root is importable regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import streamlit.components.v1 as components

from app.charts import build_decay_timeline_figure, build_ledger_breakdown_figure
from app.ledger import (
    build_impact_entry,
    ledger_to_dataframe,
    seed_initial_ledger,
    summarize_ledger,
)
from app.presets import (
    ASSETS_SAMPLES_DIR,
    CITY_OPTIONS,
    SAMPLE_PRODUCE_SPECS,
    TRANSIT_PRESETS,
)
from app.router import (
    PRODUCT_CATALOG,
    TIER_META,
    compute_routing_decision,
    get_product_economics,
)
from core_ml import (
    get_engine_status,
    predict_produce_image,
    predict_transit_spoilage,
)
from schemas import RoutingDecision, TransitInput

_RISK_TIER_DISPLAY: dict[str, str] = {
    "GREEN_STANDARD": "Standard Retail",
    "AMBER_MARKDOWN": "Markdown / Surplus",
    "RED_RESCUE": "NGO / Flash Rescue",
    "SPOILED_DISPOSE": "Spoiled / Dispose",
}


def _inject_custom_css() -> None:
    """Tighten top whitespace and style sidebar Live Session Impact metric cards."""
    st.markdown(
        """
        <style>
        .block-container,
        [data-testid="stAppViewBlockContainer"],
        .stMainBlockContainer {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 1.25rem;
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 8px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            color: #475569;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            font-size: 1.35rem;
            color: #0F172A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_preset(preset_payload: TransitInput) -> None:
    st.session_state["transit_product_type"] = preset_payload.product_type
    st.session_state["transit_batch_weight_kg"] = float(preset_payload.batch_weight_kg)
    default_price, _, _ = get_product_economics(preset_payload.product_type)
    st.session_state["transit_unit_price"] = float(default_price)
    st.session_state["transit_price_source_product"] = preset_payload.product_type
    st.session_state["transit_origin_city"] = preset_payload.origin_city
    st.session_state["transit_destination_city"] = preset_payload.destination_city
    st.session_state["transit_hours"] = float(preset_payload.transit_hours)
    st.session_state["transit_storage_temp_c"] = float(preset_payload.storage_temp_c)
    st.session_state["transit_humidity_pct"] = float(preset_payload.humidity_pct)
    st.session_state["transit_ac_failure_hours"] = float(preset_payload.ac_failure_hours)


def _apply_sample_produce(filename: str) -> None:
    meta = SAMPLE_PRODUCE_SPECS[filename]
    st.session_state["selected_sample_image"] = filename
    st.session_state["scan_product_hint"] = meta["product_hint"]
    st.session_state["scan_weight_kg"] = float(meta["batch_weight_kg"])
    st.session_state["scan_temp_c"] = float(meta["storage_temp_c"])
    sample_price, _, _ = get_product_economics(meta["product_hint"])
    st.session_state["scan_unit_price"] = float(sample_price)
    st.session_state["scan_price_source_item"] = meta["product_hint"]


def _init_session_state() -> None:
    if "ledger_entries" not in st.session_state:
        st.session_state["ledger_entries"] = []
    if "batch_counter" not in st.session_state:
        st.session_state["batch_counter"] = 101
    if "last_committed_transit_sig" not in st.session_state:
        st.session_state["last_committed_transit_sig"] = None
    if "last_committed_scan_sig" not in st.session_state:
        st.session_state["last_committed_scan_sig"] = None
    if "pending_toast" not in st.session_state:
        st.session_state["pending_toast"] = None
    if "transit_product_type" not in st.session_state:
        _apply_preset(TRANSIT_PRESETS[0].payload)
    if "selected_sample_image" not in st.session_state:
        _apply_sample_produce("ripe_banana.png")
        st.session_state["scan_product_hint"] = "Auto-Detect"


def _render_routing_card(decision: RoutingDecision) -> None:
    meta = TIER_META[decision.risk_tier]
    st.markdown(
        f"""
        <div style="
            background:{meta['bg']};
            border:1.5px solid {meta['border']};
            border-radius:12px;
            padding:16px 18px;
            margin-bottom:12px;
        ">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <span style="font-weight:700;color:{meta['color']};font-size:0.95rem;">
                    {meta['badge']}
                </span>
                <span style="font-weight:700;color:{meta['color']};font-size:0.95rem;">
                    Recommended Discount: {decision.recommended_discount_pct}%
                </span>
            </div>
            <div style="font-size:1.15rem;font-weight:700;color:#0F172A;margin-top:6px;">
                {meta['headline']}
            </div>
            <div style="color:#1E293B;margin-top:6px;font-size:0.95rem;line-height:1.45;">
                {decision.routing_action}
            </div>
            <div style="margin-top:10px;font-weight:700;color:{meta['color']};font-size:1rem;">
                Estimated Batch Value Protected: ₹{decision.estimated_value_saved_inr:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🛡️ ShelfGuard AI")
        st.caption("Dynamic Cold-Chain Shelf Life & Surplus Router")
        st.divider()

        summary = summarize_ledger(st.session_state["ledger_entries"])
        st.markdown("### Live Session Impact")
        st.metric("Food Saved", f"{summary['total_food_saved_kg']:,.1f} kg")
        st.metric("Revenue Recovered", f"₹{summary['total_revenue_inr']:,.0f}")
        st.metric("CO₂e Avoided", f"{summary['total_co2_kg']:,.1f} kg")

        st.divider()
        st.markdown("### Inference Engine Status")
        status = get_engine_status()
        status_labels = {
            "transit_model": "Transit Model",
            "vision_model": "Vision Engine",
            "weather_source": "Weather Source",
        }
        for key, label in status.items():
            title = status_labels.get(key, key.replace("_", " ").title())
            st.caption(f"**{title}:** {label}")

        st.divider()
        st.info(
            "**Zero-Hardware Fallback:** Works with Bluetooth/CSV logger inputs "
            "or falls back automatically to route ambient weather + transit hours "
            "for uninstrumented local trucks."
        )


def _render_transit_tab() -> None:
    st.header("🚚 Cold-Chain Transit Simulator")
    st.caption(
        "Simulate real-time remaining shelf life vs. static printed expiry dates. "
        "Pick a one-click scenario or drag the **AC Failure** slider."
    )

    with st.container(border=True):
        st.markdown("**Quick Demo Presets (Zero Typing)**")
        preset_cols = st.columns(len(TRANSIT_PRESETS))
        for col, preset in zip(preset_cols, TRANSIT_PRESETS):
            with col:
                if st.button(preset.title, key=f"preset_{preset.preset_id}", width="stretch"):
                    _apply_preset(preset.payload)
                    st.rerun()

    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Shipment & Storage Parameters")
            product_keys = list(PRODUCT_CATALOG.keys())
            product_type = st.selectbox(
                "Perishable Category",
                options=product_keys,
                key="transit_product_type",
                format_func=lambda k: f"{PRODUCT_CATALOG[k].display_name} ({PRODUCT_CATALOG[k].unit_label})",
            )
            unit = PRODUCT_CATALOG[product_type].unit_label
            if (
                "transit_unit_price" not in st.session_state
                or st.session_state.get("transit_price_source_product") != product_type
            ):
                baseline_price, _, _ = get_product_economics(product_type)
                st.session_state["transit_unit_price"] = float(baseline_price)
                st.session_state["transit_price_source_product"] = product_type

            qty_col, price_col = st.columns(2)
            with qty_col:
                batch_weight_kg = st.number_input(
                    f"Batch Quantity ({unit})",
                    min_value=10.0,
                    max_value=10000.0,
                    step=25.0,
                    key="transit_batch_weight_kg",
                )
            with price_col:
                transit_unit_price = st.number_input(
                    f"Unit Price (₹/{unit})",
                    min_value=1.0,
                    step=1.0,
                    format="%.2f",
                    key="transit_unit_price",
                )

            city_col1, city_col2 = st.columns(2)
            with city_col1:
                origin_city = st.selectbox("Origin City", options=CITY_OPTIONS, key="transit_origin_city")
            with city_col2:
                destination_city = st.selectbox("Destination City", options=CITY_OPTIONS, key="transit_destination_city")

            transit_hours = st.slider(
                "Planned Transit Duration (hours)",
                min_value=1.0,
                max_value=48.0,
                step=0.5,
                key="transit_hours",
            )
            storage_temp_c = st.slider(
                "Reefer / Storage Temperature (°C)",
                min_value=0.0,
                max_value=35.0,
                step=0.5,
                key="transit_storage_temp_c",
            )
            humidity_pct = st.slider(
                "Chamber Relative Humidity (%)",
                min_value=30.0,
                max_value=100.0,
                step=1.0,
                key="transit_humidity_pct",
            )
            # Keep AC failure duration within planned transit hours when user shortens transit
            if st.session_state["transit_ac_failure_hours"] > float(transit_hours):
                st.session_state["transit_ac_failure_hours"] = float(transit_hours)
            ac_failure_hours = st.slider(
                "🔥 Truck AC / Cooling Failure Duration (hours)",
                min_value=0.0,
                max_value=float(transit_hours),
                step=0.5,
                key="transit_ac_failure_hours",
                help="Drag this slider to simulate mid-route cooling compressor breakdown.",
            )

            current_input = TransitInput(
                product_type=product_type,
                batch_weight_kg=batch_weight_kg,
                origin_city=origin_city,
                destination_city=destination_city,
                transit_hours=transit_hours,
                storage_temp_c=storage_temp_c,
                humidity_pct=humidity_pct,
                ac_failure_hours=ac_failure_hours,
                unit_price_override=transit_unit_price,
            )

    output = predict_transit_spoilage(current_input, unit_price_override=transit_unit_price)
    engine_diag = get_engine_status()
    is_real_ml = "XGBoost" in engine_diag["transit_model"]

    with right_col:
        with st.container(border=True):
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric(
                "Dynamic Shelf Life",
                f"{output.remaining_shelf_life_hours:.1f} h",
                delta=f"-{output.hours_lost_to_conditions:.1f} h lost",
                delta_color="inverse",
            )
            kpi2.metric("Static Printed Date", f"{output.static_printed_hours:.0f} h")
            kpi3.metric("Route Ambient Avg", f"{output.route_avg_temp_c:.1f} °C")
            kpi4.metric("Markdown Trigger", f"{output.decision.recommended_discount_pct}%")

            _render_routing_card(output.decision)
            st.plotly_chart(
                build_decay_timeline_figure(current_input, output),
                width="stretch",
            )

            st.markdown("#### Top Risk Drivers (SHAP Attribution)" if is_real_ml else "#### Top Risk Drivers")
            for factor in output.top_risk_factors:
                st.markdown(f"- {factor}")
            st.caption(
                f"Transit Engine: {engine_diag['transit_model']} · Weather: {engine_diag['weather_source']}"
            )

            transit_sig = (
                current_input.product_type,
                float(current_input.batch_weight_kg),
                float(transit_unit_price),
                current_input.origin_city,
                current_input.destination_city,
                float(current_input.transit_hours),
                float(current_input.storage_temp_c),
                float(current_input.humidity_pct),
                float(current_input.ac_failure_hours),
            )
            transit_committed = st.session_state.get("last_committed_transit_sig") == transit_sig
            transit_btn_label = "Committed to Ledger" if transit_committed else "➕ Commit Batch to Impact Ledger"

            if st.button(
                transit_btn_label,
                type="primary",
                key="log_transit_btn",
                disabled=transit_committed,
                use_container_width=True,
            ):
                batch_num = st.session_state["batch_counter"]
                st.session_state["batch_counter"] += 1
                entry = build_impact_entry(
                    batch_id=f"SG-{batch_num}",
                    source_mode="Transit Simulator",
                    product_type=current_input.product_type,
                    route_or_label=f"{current_input.origin_city} → {current_input.destination_city}",
                    batch_weight_kg=current_input.batch_weight_kg,
                    remaining_shelf_life_hours=output.remaining_shelf_life_hours,
                    decision=output.decision,
                )
                st.session_state["ledger_entries"].insert(0, entry)
                st.session_state["last_committed_transit_sig"] = transit_sig
                st.session_state["pending_toast"] = f"Logged {entry.batch_id} ({entry.risk_tier}) to Impact Ledger!"
                st.rerun()


def _render_vision_tab() -> None:
    st.header("📸 Produce Photo Quick-Scan")
    st.caption(
        "Combine visual surface-spoilage inspection with storage temperature to route retail or kirana batches."
    )

    with st.container(border=True):
        st.markdown("**Sample Produce & Scan Controls**")
        sample_cols = st.columns(len(SAMPLE_PRODUCE_SPECS))
        for col, (filename, meta) in zip(sample_cols, SAMPLE_PRODUCE_SPECS.items()):
            with col:
                if st.button(f"Sample: {meta['label']}", key=f"sample_{filename}", width="stretch"):
                    _apply_sample_produce(filename)
                    st.rerun()

        st.caption(
            "📷 Tip: Center the produce item alone on a plain, well-lit surface for best accuracy."
        )
        uploaded = st.file_uploader(
            "Or upload a produce photo (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            key="produce_uploader",
        )

        sample_name = st.session_state["selected_sample_image"]
        sample_meta = SAMPLE_PRODUCE_SPECS[sample_name]

        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
        with ctrl_col1:
            hint_options = [
                "Auto-Detect",
                "apple",
                "banana",
                "bitter_gourd",
                "capsicum",
                "orange",
                "tomato",
                "leafy_greens",
            ]
            product_hint = st.selectbox(
                "Produce Type",
                options=hint_options,
                key="scan_product_hint",
            )
        with ctrl_col2:
            scan_weight_kg = st.number_input(
                "Lot Weight (kg)",
                min_value=5.0,
                max_value=5000.0,
                step=10.0,
                key="scan_weight_kg",
            )
        with ctrl_col3:
            scan_temp_c = st.slider(
                "Display / Storage Temp (°C)",
                min_value=2.0,
                max_value=38.0,
                step=1.0,
                key="scan_temp_c",
            )

    image_bytes: bytes | None = None
    image_label = sample_meta["label"]
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_label = uploaded.name
    else:
        sample_path = ASSETS_SAMPLES_DIR / sample_name
        if sample_path.exists():
            image_bytes = sample_path.read_bytes()

    if image_bytes is None:
        st.warning("No sample image found on disk. Upload a JPG or PNG image above to scan.")
        return

    try:
        from core_ml.vision_model import is_vision_model_available
        from core_ml.vision_model import predict_produce_image as _onnx_predict_vision
    except ImportError:
        is_vision_model_available = None
        _onnx_predict_vision = None

    if is_vision_model_available is not None and is_vision_model_available() and _onnx_predict_vision is not None:
        vision_out = _onnx_predict_vision(
            image_bytes=image_bytes,
            product_hint=product_hint,
            storage_temp_c=scan_temp_c,
            batch_weight_kg=scan_weight_kg,
        )
    else:
        vision_out = predict_produce_image(
            image_bytes=image_bytes,
            product_hint=product_hint,
            storage_temp_c=scan_temp_c,
            batch_weight_kg=scan_weight_kg,
        )

    active_scan_sku = vision_out.detected_item.lower().replace(" ", "_")
    if (
        "scan_unit_price" not in st.session_state
        or st.session_state.get("scan_price_source_item") != active_scan_sku
    ):
        baseline_scan_price, _, _ = get_product_economics(active_scan_sku)
        st.session_state["scan_unit_price"] = float(baseline_scan_price)
        st.session_state["scan_price_source_item"] = active_scan_sku

    with ctrl_col4:
        scan_unit_price = st.number_input(
            "Unit Price (₹/kg)",
            min_value=1.0,
            step=1.0,
            format="%.2f",
            key="scan_unit_price",
        )

    active_scan_decision = compute_routing_decision(
        product_type=active_scan_sku,
        batch_weight_kg=scan_weight_kg,
        remaining_shelf_life_hours=vision_out.estimated_remaining_hours,
        unit_price_override=scan_unit_price,
    )
    vision_out = vision_out.model_copy(update={"decision": active_scan_decision})

    img_col, res_col = st.columns([1.0, 1.5], gap="large")
    with img_col:
        with st.container(border=True):
            st.image(image_bytes, caption=image_label, width="stretch")
            st.progress(int(vision_out.freshness_score_pct), text=f"Visual Freshness Index: {vision_out.freshness_score_pct:.1f}/100")

    with res_col:
        with st.container(border=True):
            display_classification = {
                "Fresh": "Fresh",
                "Stale / Ripe": "Aging/Markdown",
                "Spoiled / Rotten": "Stale",
            }.get(vision_out.freshness_label, vision_out.freshness_label)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Item", vision_out.detected_item)
            m2.metric("Classification", display_classification)
            m3.metric("Confidence", f"{vision_out.confidence_pct:.1f}%")
            m4.metric("Est. Remaining Life", f"{vision_out.estimated_remaining_hours:.1f} h")

            _render_routing_card(vision_out.decision)

            st.markdown("#### Visual & Thermal Audit Cues")
            for cue in vision_out.visual_cues:
                st.markdown(f"- {cue}")

            image_digest = hashlib.sha256(image_bytes).hexdigest()
            scan_sig = (
                image_digest,
                image_label,
                product_hint,
                float(scan_weight_kg),
                float(scan_temp_c),
                float(scan_unit_price),
            )
            scan_committed = st.session_state.get("last_committed_scan_sig") == scan_sig
            scan_btn_label = "Committed to Ledger" if scan_committed else "➕ Commit Scan to Impact Ledger"

            if st.button(
                scan_btn_label,
                type="primary",
                key="log_scan_btn",
                disabled=scan_committed,
                use_container_width=True,
            ):
                batch_num = st.session_state["batch_counter"]
                st.session_state["batch_counter"] += 1
                entry = build_impact_entry(
                    batch_id=f"SG-{batch_num}",
                    source_mode="Produce Quick-Scan",
                    product_type=vision_out.detected_item.lower().replace(" ", "_"),
                    route_or_label=image_label,
                    batch_weight_kg=scan_weight_kg,
                    remaining_shelf_life_hours=vision_out.estimated_remaining_hours,
                    decision=vision_out.decision,
                )
                st.session_state["ledger_entries"].insert(0, entry)
                st.session_state["last_committed_scan_sig"] = scan_sig
                st.session_state["pending_toast"] = f"Logged {entry.batch_id} ({entry.risk_tier}) to Impact Ledger!"
                st.rerun()


def _render_ledger_tab() -> None:
    st.header("📊 Surplus & Sustainability Impact Ledger")
    st.caption(
        "Cumulative food waste prevented, merchant value recovered (₹), and CO₂e emissions avoided across audited batches."
    )

    entries = st.session_state["ledger_entries"]
    summary = summarize_ledger(entries)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Food Saved", f"{summary['total_food_saved_kg']:,.1f} kg")
    c2.metric("Merchant Value Recovered", f"₹{summary['total_revenue_inr']:,.0f}")
    c3.metric("CO₂e Emissions Avoided", f"{summary['total_co2_kg']:,.1f} kg")
    c4.metric("Active Rescues / Markdowns", f"{int(summary['rescued_batches'])} / {int(summary['total_batches'])}")

    if entries:
        st.plotly_chart(build_ledger_breakdown_figure(entries), width="stretch")
        df = ledger_to_dataframe(entries)
        display_df = df.copy()
        if "Risk Tier" in display_df.columns:
            display_df["Risk Tier"] = display_df["Risk Tier"].map(
                lambda tier: _RISK_TIER_DISPLAY.get(tier, tier)
            )
        st.dataframe(display_df, width="stretch", hide_index=True)

        action_col1, action_col2, action_col3, _ = st.columns([1.2, 1.3, 1.1, 2.4])
        with action_col1:
            st.download_button(
                "⬇️ Export Ledger CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="shelfguard_impact_ledger.csv",
                mime="text/csv",
                width="stretch",
            )
        with action_col2:
            if st.button("📋 Load Sample History", key="load_sample_history_btn", width="stretch"):
                st.session_state["ledger_entries"] = seed_initial_ledger()
                st.session_state["batch_counter"] = 104
                st.session_state["last_committed_transit_sig"] = None
                st.session_state["last_committed_scan_sig"] = None
                st.rerun()
        with action_col3:
            if st.button("🗑️ Reset to Zero", key="reset_ledger_zero_btn", width="stretch"):
                st.session_state["ledger_entries"] = []
                st.session_state["batch_counter"] = 101
                st.session_state["last_committed_transit_sig"] = None
                st.session_state["last_committed_scan_sig"] = None
                st.rerun()
    else:
        st.info(
            "No scans or transit batches committed yet. Run a simulation or scan and click Commit to track live impact, or load sample history."
        )
        btn_col1, btn_col2, _ = st.columns([1.3, 1.1, 3.6])
        with btn_col1:
            if st.button("📋 Load Sample History", key="load_sample_history_btn", width="stretch"):
                st.session_state["ledger_entries"] = seed_initial_ledger()
                st.session_state["batch_counter"] = 104
                st.session_state["last_committed_transit_sig"] = None
                st.session_state["last_committed_scan_sig"] = None
                st.rerun()
        with btn_col2:
            if st.button(
                "🗑️ Reset to Zero",
                key="reset_ledger_zero_btn",
                width="stretch",
                disabled=True,
            ):
                st.session_state["ledger_entries"] = []
                st.session_state["batch_counter"] = 101
                st.session_state["last_committed_transit_sig"] = None
                st.session_state["last_committed_scan_sig"] = None
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="ShelfGuard AI | Dynamic Cold-Chain & Surplus Router",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()
    if st.session_state.get("pending_toast"):
        st.toast(st.session_state["pending_toast"])
        st.session_state["pending_toast"] = None
    _render_sidebar()

    st.title("🛡️ ShelfGuard AI")
    st.markdown(
        "**Dynamic Shelf-Life Prediction & Save-Before-Spoil Routing** for Indian cold chains, dark stores, and kirana supply."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🚚 Transit Simulator",
            "📸 Produce Photo Quick-Scan",
            "📊 Impact Ledger",
        ]
    )
    with tab1:
        _render_transit_tab()
    with tab2:
        _render_vision_tab()
    with tab3:
        _render_ledger_tab()


if __name__ == "__main__":
    main()
    components.html(
        """
        <script>
        const doc = window.parent.document;
        doc.querySelectorAll('[data-baseweb="tab-list"], [data-testid="stDataFrame"]').forEach(el => {
        if (!el.hasAttribute('tabindex')) {
            el.setAttribute('tabindex', '0');
            el.setAttribute('role', 'region');
            el.setAttribute('aria-label', 'Interactive section');
        }
        });
        </script>
        """,
        height=0,
    )