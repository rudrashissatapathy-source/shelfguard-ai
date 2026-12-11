from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.router import TIER_META
from schemas import ImpactEntry, TransitInput, TransitOutput


def build_decay_timeline_figure(
    transit_input: TransitInput,
    transit_output: TransitOutput,
) -> go.Figure:
    """Plot static vs dynamic remaining shelf life across the transit timeline."""
    total_h = max(transit_input.transit_hours, 1.0)
    ac_fail_h = min(transit_input.ac_failure_hours, total_h)
    normal_h = max(total_h - ac_fail_h, 0.0)

    static_start = transit_output.static_printed_hours
    dynamic_end = transit_output.remaining_shelf_life_hours
    total_loss = max(0.0, static_start - dynamic_end)

    # Build piecewise timeline: normal cold-chain phase -> AC failure phase
    hours = np.linspace(0.0, total_h, 40)
    static_curve = np.maximum(0.0, static_start - hours)

    if ac_fail_h > 0 and total_h > 0:
        # Allocate steeper decay slope during AC failure (middle-to-end segment)
        fail_start = normal_h * 0.6
        fail_end = fail_start + ac_fail_h

        normal_weight = normal_h
        fail_weight = ac_fail_h * 2.8
        denom = max(normal_weight + fail_weight, 1e-6)
        normal_loss_rate = (total_loss * (normal_weight / denom)) / max(normal_h, 1e-6) if normal_h > 0 else 0.0
        fail_loss_rate = (total_loss * (fail_weight / denom)) / ac_fail_h

        dynamic_curve = []
        for t in hours:
            if t <= fail_start:
                lost = t * normal_loss_rate
            elif t <= fail_end:
                lost = fail_start * normal_loss_rate + (t - fail_start) * fail_loss_rate
            else:
                lost = (
                    fail_start * normal_loss_rate
                    + ac_fail_h * fail_loss_rate
                    + (t - fail_end) * normal_loss_rate
                )
            dynamic_curve.append(max(0.0, static_start - lost))
        dynamic_arr = np.array(dynamic_curve)
    else:
        fail_start, fail_end = 0.0, 0.0
        dynamic_arr = np.linspace(static_start, dynamic_end, len(hours))

    tier_color = TIER_META[transit_output.decision.risk_tier]["color"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=static_curve,
            mode="lines",
            name="Static Printed Label (Ideal Assumption)",
            line=dict(color="#64748B", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=dynamic_arr,
            mode="lines",
            name="ShelfGuard Dynamic Shelf Life",
            line=dict(color=tier_color, width=3.5),
            fill="tonexty",
            fillcolor="rgba(239, 68, 68, 0.10)" if total_loss > total_h else "rgba(15, 118, 110, 0.08)",
        )
    )

    if ac_fail_h > 0:
        fig.add_vrect(
            x0=fail_start,
            x1=fail_end,
            fillcolor="rgba(220, 38, 38, 0.12)",
            layer="below",
            line_width=0,
            annotation_text=f"AC Failure ({ac_fail_h:.1f}h)",
            annotation_position="top left",
            annotation_font_size=11,
            annotation_font_color="#B91C1C",
        )

    # Rescue threshold reference lines
    fig.add_hline(
        y=48.0,
        line_dash="dot",
        line_color="#D97706",
        annotation_text="FEFO Markdown Threshold (48h)",
        annotation_position="bottom right",
        annotation_font_size=10,
    )
    fig.add_hline(
        y=20.0,
        line_dash="dot",
        line_color="#DC2626",
        annotation_text="NGO Rescue Threshold (20h)",
        annotation_position="bottom right",
        annotation_font_size=10,
    )

    fig.update_layout(
        title="Shelf-Life Decay Trajectory Across Transit",
        xaxis_title="Elapsed Transit Time (hours)",
        yaxis_title="Remaining Shelf Life (hours)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_ledger_breakdown_figure(entries: List[ImpactEntry]) -> go.Figure:
    """Plot cumulative revenue recovered and CO2 avoided by product category."""
    df = pd.DataFrame([e.model_dump() for e in entries])
    grouped = (
        df.groupby("product_type", as_index=False)[["food_saved_kg", "revenue_recovered_inr", "co2_avoided_kg"]]
        .sum()
        .sort_values("revenue_recovered_inr", ascending=False)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grouped["product_type"].str.replace("_", " ").str.title(),
            y=grouped["food_saved_kg"],
            name="Food Saved (kg / L)",
            marker_color="#0F766E",
        )
    )
    fig.add_trace(
        go.Bar(
            x=grouped["product_type"].str.replace("_", " ").str.title(),
            y=grouped["co2_avoided_kg"],
            name="CO₂e Avoided (kg)",
            marker_color="#0284C7",
        )
    )
    fig.update_layout(
        title="Food Saved & Carbon Avoided by Category",
        barmode="group",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig
