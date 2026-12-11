"""
Streamlit Web Dashboard for Smart Grid Power Demand Forecasting.

Interactive, responsive interface demonstrating:
- Project overview & methodology
- Historical grid telemetry & seasonality
- Interactive 24-hour ahead demand forecasting simulation
- Multi-model evaluation benchmark comparison
- Peak demand operational analysis
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import json
import html
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from src.config import (
    PROCESSED_DATA_CSV,
    RESULTS_DIR,
    FIGURES_DIR,
    PROJECT_INFO,
    COL_TIMESTAMP,
    COL_DEMAND,
    COL_WIND,
    COL_SOLAR,
    COL_TOTAL_GEN,
)
from dashboard.technical_analysis import render_technical_model_analysis_tab

# Page Configuration
st.set_page_config(
    page_title="Smart Grid Power Demand Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Bespoke Design System: "GridPulse Telemetry Studio"
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --grid-navy: #0B1120;
    --grid-slate-dark: #111827;
    --grid-canvas: #F3F6FB;
    --grid-surface: #FFFFFF;
    --grid-border: #E2E8F0;
    --grid-ink: #0F172A;
    --grid-muted: #475569;
    --grid-cyan: #0284C7;
    --grid-cyan-bright: #38BDF8;
    --grid-emerald: #059669;
    --grid-violet: #7C3AED;
    --grid-amber: #D97706;
    --grid-rose: #E11D48;
}

/* Base typography & architectural dot-grid canvas */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: var(--grid-canvas);
    background-image: radial-gradient(#CBD5E1 1px, transparent 1px);
    background-size: 24px 24px;
    color: var(--grid-ink);
}

.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1380px !important;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--grid-ink);
}

/* Dark Command Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070C18 0%, #0B1325 60%, #0F1A33 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.16) !important;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.18) !important;
    margin: 1rem 0 !important;
}

/* Sidebar Navigation Pills */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #64748B !important;
    margin-bottom: 0.5rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.42rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(148, 163, 184, 0.12) !important;
    border-radius: 10px !important;
    padding: 0.62rem 0.85rem !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background: rgba(56, 189, 248, 0.10) !important;
    border-color: rgba(56, 189, 248, 0.38) !important;
    transform: translateX(2px);
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(2, 132, 199, 0.30) 0%, rgba(56, 189, 248, 0.12) 100%) !important;
    border-color: #38BDF8 !important;
    box-shadow: 0 4px 16px rgba(2, 132, 199, 0.22) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Sidebar Brand & Badges */
.sidebar-brand-card {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 14px;
    padding: 1rem 1rem 0.9rem 1rem;
    margin-bottom: 0.5rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

.sidebar-brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: #F8FAFC !important;
    margin-top: 0.55rem;
    line-height: 1.25;
}

.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #94A3B8 !important;
    margin-top: 0.2rem;
}

.sidebar-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-top: 0.65rem;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    color: #34D399 !important;
    letter-spacing: 0.04em;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 8px #10B981;
    display: inline-block;
}

.team-badge {
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 0.80rem;
    font-weight: 600;
    color: #7DD3FC !important;
    display: inline-block;
    margin: 4px 0;
    line-height: 1.35;
}

/* Hero & Section Header Banners */
.hero-banner {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #070D1A 0%, #112244 55%, #0C4A6E 100%);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.4rem;
    border: 1px solid rgba(56, 189, 248, 0.24);
    box-shadow: 0 14px 36px rgba(11, 17, 32, 0.14);
}

.hero-banner::after {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.07) 1px, transparent 1px);
    background-size: 32px 32px;
    pointer-events: none;
}

.hero-eyebrow {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.30);
    padding: 4px 11px;
    border-radius: 999px;
    margin-bottom: 0.75rem;
    position: relative;
    z-index: 1;
}

.main-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.15rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.35rem;
    line-height: 1.18;
    position: relative;
    z-index: 1;
}

.sub-title {
    font-size: 1.02rem;
    color: #CBD5E1;
    margin-bottom: 0;
    max-width: 780px;
    line-height: 1.5;
    position: relative;
    z-index: 1;
}

.section-banner {
    background: linear-gradient(135deg, #0B1325 0%, #162B52 70%, #0E4A6F 100%);
    border-radius: 16px;
    padding: 1.3rem 1.75rem;
    margin-bottom: 1.25rem;
    border: 1px solid rgba(56, 189, 248, 0.22);
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
}

.section-banner-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.2rem 0 0.25rem 0;
}

.section-banner-desc {
    font-size: 0.94rem;
    color: #CBD5E1;
    margin: 0;
}

/* Telemetry KPI Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
    border-top: 4px solid var(--kpi-accent, #0284C7);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    height: 100%;
}

.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.45rem;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    margin-bottom: 0.55rem;
}

.kpi-delta {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--kpi-pill-bg, #E0F2FE);
    color: var(--kpi-pill-fg, #0369A1);
}

/* Elevated Surface Cards */
.surface-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}

.surface-card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Styled Native Streamlit Containers & Widgets */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 1.1rem 1.25rem !important;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04) !important;
}

/* Segmented Tabs Polish */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: #E2E8F0;
    padding: 5px;
    border-radius: 12px;
    border-bottom: none !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 0.5rem 1.1rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: #475569 !important;
    background: transparent !important;
    border: none !important;
}

.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #0284C7 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Multiselect Chips */
span[data-baseweb="tag"] {
    background-color: #E0F2FE !important;
    border: 1px solid #7DD3FC !important;
    border-radius: 8px !important;
    color: #0369A1 !important;
    font-weight: 600 !important;
}

span[data-baseweb="tag"] span {
    color: #0369A1 !important;
}

/* Origin & Window Pill Badges */
.telemetry-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    align-items: center;
    justify-content: space-between;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.7rem 1rem;
    margin-bottom: 0.85rem;
}

.telemetry-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.80rem;
    color: #0F172A;
}

.telemetry-chip strong {
    color: #0284C7;
}

/* Alerts & Callouts */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-width: 1px !important;
}

/* DataFrames & Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #E2E8F0 !important;
}

/* Image captions */
[data-testid="stImage"] img {
    border-radius: 10px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, delta: str, accent: str, pill_bg: str, pill_fg: str) -> str:
    """Returns clean HTML for a styled telemetry KPI card."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_delta = html.escape(str(delta))
    return (
        f'<div class="kpi-card" style="--kpi-accent:{accent}; --kpi-pill-bg:{pill_bg}; --kpi-pill-fg:{pill_fg};">'
        f'<div class="kpi-label">{safe_label}</div>'
        f'<div class="kpi-value">{safe_value}</div>'
        f'<span class="kpi-delta">{safe_delta}</span>'
        f"</div>"
    )


def render_section_banner(eyebrow: str, title: str, description: str) -> None:
    """Renders a cohesive deep-navy telemetry header banner for inner tabs."""
    st.markdown(
        f'<div class="section-banner">'
        f'<div class="hero-eyebrow" style="margin-bottom:0.45rem;">{html.escape(eyebrow)}</div>'
        f'<div class="section-banner-title">{html.escape(title)}</div>'
        f'<div class="section-banner-desc">{html.escape(description)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def build_forecast_altair_chart(
    y_true_sample: np.ndarray,
    active_models_for_table: list,
    selected_time: str,
    future_hours,
) -> alt.Chart:
    """Builds an interactive multi-layered Altair 24-hour forecast chart."""
    hours = np.arange(1, 25)
    if future_hours is not None:
        hour_labels = [ts.strftime("%b %d %H:%M") for ts in future_hours]
    else:
        hour_labels = [f"t + {h}h" for h in hours]

    records = []
    for idx, h in enumerate(hours):
        records.append({
            "Hour": int(h),
            "HorizonLabel": f"h+{int(h)}",
            "TimestampLabel": hour_labels[idx],
            "Series": "Actual Ground Truth",
            "Demand_GW": float(y_true_sample[idx] / 1000.0),
            "Demand_MW": float(y_true_sample[idx]),
            "DashType": "solid",
        })

    wide_df = pd.DataFrame({
        "Hour": hours,
        "Horizon": [f"h+{int(h)}" for h in hours],
        "Window Time": hour_labels,
        "Actual Ground Truth": y_true_sample / 1000.0,
    })

    tooltip_cols = ["Actual Ground Truth"]
    for m_name, pred_sample in active_models_for_table:
        display_name = m_name.replace("_", " ")
        tooltip_cols.append(display_name)
        wide_df[display_name] = pred_sample / 1000.0
        dash_style = "dashed" if m_name == "Seasonal_Naive_24h" else "solid"
        for idx, h in enumerate(hours):
            records.append({
                "Hour": int(h),
                "HorizonLabel": f"h+{int(h)}",
                "TimestampLabel": hour_labels[idx],
                "Series": display_name,
                "Demand_GW": float(pred_sample[idx] / 1000.0),
                "Demand_MW": float(pred_sample[idx]),
                "DashType": dash_style,
            })

    plot_df = pd.DataFrame(records)

    palette_map = {
        "Actual Ground Truth": "#0F172A",
        "XGBoost": "#E11D48",
        "LSTM": "#7C3AED",
        "Ridge Linear Regression": "#059669",
        "Random Forest": "#D97706",
        "Seasonal Naive 24h": "#64748B",
    }
    ordered_series = ["Actual Ground Truth"] + [
        m_name.replace("_", " ") for m_name, _ in active_models_for_table
    ]
    domain_colors = [palette_map.get(s, "#0284C7") for s in ordered_series]

    y_min = float(plot_df["Demand_GW"].min())
    y_max = float(plot_df["Demand_GW"].max())
    y_pad = max(1.5, (y_max - y_min) * 0.14)
    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad], nice=False)

    # Layer 1: Gradient area fill beneath Actual Ground Truth
    truth_df = plot_df[plot_df["Series"] == "Actual Ground Truth"]
    area_layer = (
        alt.Chart(truth_df)
        .mark_area(
            line=False,
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(2, 132, 199, 0.22)", offset=0),
                    alt.GradientStop(color="rgba(2, 132, 199, 0.01)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("Hour:Q"),
            y=alt.Y("Demand_GW:Q", scale=y_scale),
            y2=alt.datum(y_min - y_pad),
        )
    )

    # Layer 2: Model prediction lines (excluding Ground Truth so Truth stays on top)
    model_df = plot_df[plot_df["Series"] != "Actual Ground Truth"]
    layers = [area_layer]

    if not model_df.empty:
        model_lines = (
            alt.Chart(model_df)
            .mark_line(strokeWidth=2.3, interpolate="monotone")
            .encode(
                x=alt.X("Hour:Q"),
                y=alt.Y("Demand_GW:Q", scale=y_scale),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=ordered_series, range=domain_colors),
                    legend=alt.Legend(
                        title=None,
                        orient="top",
                        direction="horizontal",
                        labelFontSize=12,
                        labelFont="Plus Jakarta Sans",
                        symbolStrokeWidth=3,
                        symbolSize=120,
                        padding=6,
                    ),
                ),
                strokeDash=alt.StrokeDash(
                    "DashType:N",
                    scale=alt.Scale(domain=["solid", "dashed"], range=[[1, 0], [6, 4]]),
                    legend=None,
                ),
            )
        )
        model_points = (
            alt.Chart(model_df)
            .mark_point(size=42, filled=True, opacity=0.85)
            .encode(
                x=alt.X("Hour:Q"),
                y=alt.Y("Demand_GW:Q", scale=y_scale),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=ordered_series, range=domain_colors),
                    legend=None,
                ),
            )
        )
        layers.extend([model_lines, model_points])

    # Layer 3: Actual Ground Truth curve & markers on top
    truth_line = (
        alt.Chart(truth_df)
        .mark_line(strokeWidth=3.4, interpolate="monotone")
        .encode(
            x=alt.X(
                "Hour:Q",
                axis=alt.Axis(
                    title="Forecast Horizon Hour (t + 1 through t + 24)",
                    values=list(range(1, 25)),
                    format="d",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    tickColor="#CBD5E1",
                    domainColor="#CBD5E1",
                    labelColor="#475569",
                    titleColor="#0F172A",
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontSize=12,
                    titleFontWeight="bold",
                    titlePadding=10,
                ),
            ),
            y=alt.Y(
                "Demand_GW:Q",
                scale=y_scale,
                axis=alt.Axis(
                    title="Demand (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    tickColor="#CBD5E1",
                    domainColor="#CBD5E1",
                    labelColor="#475569",
                    titleColor="#0F172A",
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontSize=12,
                    titleFontWeight="bold",
                    titlePadding=10,
                    format=".1f",
                ),
            ),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=ordered_series, range=domain_colors),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    direction="horizontal",
                    labelFontSize=12,
                    labelFont="Plus Jakarta Sans",
                    symbolStrokeWidth=3,
                    symbolSize=120,
                    padding=6,
                ),
            ),
        )
    )
    truth_points = (
        alt.Chart(truth_df)
        .mark_circle(size=56, color="#0F172A", stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("Hour:Q"),
            y=alt.Y("Demand_GW:Q", scale=y_scale),
        )
    )
    layers.extend([truth_line, truth_points])

    # Layer 4: Actual Peak Highlight Marker + Label
    peak_idx = int(np.argmax(y_true_sample))
    peak_row = pd.DataFrame([{
        "Hour": int(peak_idx + 1),
        "Demand_GW": float(y_true_sample[peak_idx] / 1000.0),
        "PeakText": f"Peak {y_true_sample[peak_idx] / 1000.0:.2f} GW (h+{peak_idx + 1})",
    }])
    peak_marker = (
        alt.Chart(peak_row)
        .mark_point(shape="diamond", size=200, filled=True, fill="#F59E0B", stroke="#0F172A", strokeWidth=1.8)
        .encode(
            x=alt.X("Hour:Q"),
            y=alt.Y("Demand_GW:Q", scale=y_scale),
        )
    )
    peak_align = "right" if peak_idx >= 18 else ("left" if peak_idx <= 4 else "center")
    peak_dx = -8 if peak_idx >= 18 else (8 if peak_idx <= 4 else 0)
    peak_label = (
        alt.Chart(peak_row)
        .mark_text(
            dy=-14,
            dx=peak_dx,
            align=peak_align,
            font="JetBrains Mono",
            fontSize=11,
            fontWeight="bold",
            color="#B45309",
        )
        .encode(
            x=alt.X("Hour:Q"),
            y=alt.Y("Demand_GW:Q", scale=y_scale),
            text="PeakText:N",
        )
    )
    layers.extend([peak_marker, peak_label])

    # Layer 5: Interactive Crosshair & Unified Multi-Series Hover Tooltip
    hover = alt.selection_point(fields=["Hour"], nearest=True, on="pointerover", empty=False)
    tooltips = [
        alt.Tooltip("Horizon:N", title="Horizon"),
        alt.Tooltip("Window Time:N", title="Timestamp"),
    ] + [alt.Tooltip(f"{col}:Q", title=f"{col} (GW)", format=".2f") for col in tooltip_cols]

    crosshair_rule = (
        alt.Chart(wide_df)
        .mark_rule(color="#0284C7", strokeWidth=1.6, strokeDash=[4, 4])
        .encode(
            x=alt.X("Hour:Q"),
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0)),
            tooltip=tooltips,
        )
        .add_params(hover)
    )
    layers.append(crosshair_rule)

    chart = (
        alt.layer(*layers)
        .properties(
            height=410,
            title=alt.TitleParams(
                text=f"24-Hour Forward Demand Forecast Issued at {selected_time}",
                subtitle="Hover anywhere across t+1 to t+24 to inspect multi-model hourly predictions (GW)",
                font="Space Grotesk",
                fontSize=16,
                fontWeight="bold",
                color="#0F172A",
                subtitleFont="Plus Jakarta Sans",
                subtitleFontSize=12,
                subtitleColor="#64748B",
                anchor="start",
                offset=12,
            ),
        )
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure(background="#FFFFFF")
    )
    return chart


def build_benchmark_bar_charts(df_comp: pd.DataFrame):
    """Builds interactive horizontal rounded-bar Altair charts for Test MAE and R2."""
    plot_df = df_comp.copy()
    plot_df["ModelLabel"] = plot_df["Model"].str.replace("_", " ", regex=False)

    min_mae = plot_df["Test_MAE_MW"].min()
    max_r2 = plot_df["Test_R2"].max()

    plot_df["MAE_Tier"] = np.where(
        plot_df["Test_MAE_MW"] == min_mae,
        "Best Performer",
        "Benchmark Model",
    )
    plot_df["MAE_Text"] = plot_df["Test_MAE_MW"].map(lambda v: f"{v:,.0f} MW")

    plot_df["R2_Tier"] = np.where(
        plot_df["Test_R2"] < 0,
        "Negative R2",
        np.where(plot_df["Test_R2"] == max_r2, "Best Performer", "Benchmark Model"),
    )
    plot_df["R2_Text"] = plot_df["Test_R2"].map(lambda v: f"{v:.4f}")

    # Chart 1: Test MAE (Lower is Better)
    mae_max = float(plot_df["Test_MAE_MW"].max())
    mae_bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=7, height=28)
        .encode(
            y=alt.Y(
                "ModelLabel:N",
                sort=alt.EncodingSortField(field="Test_MAE_MW", order="ascending"),
                axis=alt.Axis(
                    title=None,
                    labelLimit=180,
                    labelFont="Plus Jakarta Sans",
                    labelFontSize=12,
                    labelFontWeight="bold",
                    labelColor="#0F172A",
                    ticks=False,
                    domain=False,
                ),
            ),
            x=alt.X(
                "Test_MAE_MW:Q",
                scale=alt.Scale(domain=[0, mae_max * 1.20]),
                axis=alt.Axis(
                    title="MAE (MW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    labelColor="#475569",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                    titleColor="#0F172A",
                    domainColor="#CBD5E1",
                ),
            ),
            color=alt.Color(
                "MAE_Tier:N",
                scale=alt.Scale(
                    domain=["Best Performer", "Benchmark Model"],
                    range=["#0284C7", "#64748B"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("ModelLabel:N", title="Model"),
                alt.Tooltip("Test_MAE_MW:Q", title="Test MAE (MW)", format=",.2f"),
                alt.Tooltip("Test_RMSE_MW:Q", title="Test RMSE (MW)", format=",.2f"),
                alt.Tooltip("Test_MAPE_%:Q", title="Test MAPE (%)", format=".3f"),
            ],
        )
    )
    mae_labels = (
        alt.Chart(plot_df)
        .mark_text(
            align="left",
            baseline="middle",
            dx=7,
            font="JetBrains Mono",
            fontSize=11,
            fontWeight="bold",
            color="#0F172A",
        )
        .encode(
            y=alt.Y("ModelLabel:N", sort=alt.EncodingSortField(field="Test_MAE_MW", order="ascending")),
            x=alt.X("Test_MAE_MW:Q"),
            text="MAE_Text:N",
        )
    )
    mae_chart = (
        alt.layer(mae_bars, mae_labels)
        .properties(height=280)
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure(background="#FFFFFF")
    )

    # Chart 2: Test R2 Score (Higher is Better)
    r2_min = min(0.0, float(plot_df["Test_R2"].min()))
    r2_max_val = float(plot_df["Test_R2"].max())
    r2_bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=7, height=28)
        .encode(
            y=alt.Y(
                "ModelLabel:N",
                sort=alt.EncodingSortField(field="Test_R2", order="descending"),
                axis=alt.Axis(
                    title=None,
                    labelLimit=180,
                    labelFont="Plus Jakarta Sans",
                    labelFontSize=12,
                    labelFontWeight="bold",
                    labelColor="#0F172A",
                    ticks=False,
                    domain=False,
                ),
            ),
            x=alt.X(
                "Test_R2:Q",
                scale=alt.Scale(domain=[r2_min - 0.16, r2_max_val + 0.16]),
                axis=alt.Axis(
                    title="R2 Score",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    labelColor="#475569",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                    titleColor="#0F172A",
                    domainColor="#CBD5E1",
                ),
            ),
            color=alt.Color(
                "R2_Tier:N",
                scale=alt.Scale(
                    domain=["Best Performer", "Benchmark Model", "Negative R2"],
                    range=["#059669", "#3B82F6", "#F43F5E"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("ModelLabel:N", title="Model"),
                alt.Tooltip("Test_R2:Q", title="Test R2", format=".4f"),
                alt.Tooltip("Test_Peak_MAE_MW:Q", title="Peak MAE (MW)", format=",.2f"),
                alt.Tooltip("Test_Peak_Timing_MAE_h:Q", title="Peak Timing MAE (h)", format=".2f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#94A3B8", strokeWidth=1.4).encode(x="x:Q")
    pos_labels = (
        alt.Chart(plot_df[plot_df["Test_R2"] >= 0])
        .mark_text(
            align="left",
            baseline="middle",
            dx=7,
            font="JetBrains Mono",
            fontSize=11,
            fontWeight="bold",
            color="#0F172A",
        )
        .encode(
            y=alt.Y("ModelLabel:N", sort=alt.EncodingSortField(field="Test_R2", order="descending")),
            x=alt.X("Test_R2:Q"),
            text="R2_Text:N",
        )
    )
    neg_labels = (
        alt.Chart(plot_df[plot_df["Test_R2"] < 0])
        .mark_text(
            align="right",
            baseline="middle",
            dx=-7,
            font="JetBrains Mono",
            fontSize=11,
            fontWeight="bold",
            color="#BE123C",
        )
        .encode(
            y=alt.Y("ModelLabel:N", sort=alt.EncodingSortField(field="Test_R2", order="descending")),
            x=alt.X("Test_R2:Q"),
            text="R2_Text:N",
        )
    )
    r2_chart = (
        alt.layer(r2_bars, zero_rule, pos_labels, neg_labels)
        .properties(height=280)
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure(background="#FFFFFF")
    )

    return mae_chart, r2_chart


@st.cache_data
def load_clean_data():
    if not PROCESSED_DATA_CSV.exists():
        return None
    df = pd.read_csv(PROCESSED_DATA_CSV)
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP])
    return df


@st.cache_data
def load_comparison_data():
    csv_path = RESULTS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


@st.cache_data
def load_comparison_json():
    json_path = RESULTS_DIR / "model_comparison.json"
    if not json_path.exists():
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dashboard_cache():
    cache_path = RESULTS_DIR / "dashboard_forecast_cache.json"
    if not cache_path.exists():
        return None
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)


# Data Loading
df_grid = load_clean_data()
df_comp = load_comparison_data()
comp_json = load_comparison_json()
cache_data = load_dashboard_cache()

# Sidebar Setup
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand-card">'
        '<svg width="40" height="40" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="11" fill="url(#gridGrad)"/>'
        '<path d="M22.5 8L12 22H20L17.5 32L28 18H20L22.5 8Z" fill="#F8FAFC" stroke="#38BDF8" stroke-width="1.2" stroke-linejoin="round"/>'
        '<defs><linearGradient id="gridGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#0284C7"/><stop offset="1" stop-color="#0F172A"/></linearGradient></defs>'
        '</svg>'
        '<div class="sidebar-brand-title">Smart Grid Forecasting</div>'
        '<div class="sidebar-brand-sub">Open-Source Machine Learning Project</div>'
        '<div class="sidebar-status-pill"><span class="status-dot"></span>24H HORIZON TELEMETRY</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    menu = st.radio(
        "Navigation Menu",
        [
            "📌 Project Overview",
            "📊 Historical Grid Telemetry",
            "⚡ 24-Hour Forward Forecast",
            "🏆 Model Benchmark Comparison",
            "🎯 Peak Demand Analysis",
            "🔬 Technical Model Analysis",
        ],
        index=0,
    )

    st.divider()
    st.markdown("#### **About**")
    st.markdown(f"<span class='team-badge'>{html.escape(PROJECT_INFO['Project'])}</span>", unsafe_allow_html=True)
    st.caption("Machine Learning & Deep Learning Project")


# TAB 1: Project Overview
if menu == "📌 Project Overview":
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">GRID TELEMETRY CONTROL • MULTI-HORIZON BENCHMARK</div>'
        '<div class="main-title">⚡ Smart Grid Power Demand Forecasting</div>'
        '<div class="sub-title">Direct 24-Hour Ahead Multi-Horizon Forecasting Using Machine Learning &amp; Deep Learning</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Top KPI Metrics
    best_mape = f"{df_comp['Test_MAPE_%'].min():.2f}%" if df_comp is not None else "3.84%"
    best_model = df_comp.loc[df_comp["Test_MAPE_%"].idxmin(), "Model"] if df_comp is not None else "XGBoost"
    best_mae = f"{df_comp['Test_MAE_MW'].min():,.0f} MW" if df_comp is not None else "7,820 MW"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card("Forecast Horizon", "24 Hours", "Multi-Output Direct", "#0284C7", "#E0F2FE", "#0369A1"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card("Best Model MAPE", best_mape, best_model.replace("_", " "), "#059669", "#D1FAE5", "#047857"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card("Best Test MAE", best_mae, "Mean Absolute Error", "#7C3AED", "#EDE9FE", "#6D28D9"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card("Hourly Records Audited", "12,984", "100% Continuous (0 Gaps)", "#D97706", "#FEF3C7", "#B45309"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        with st.container(border=True):
            st.markdown("### 🎯 Problem Statement & Practical Value")
            st.write("""
            In modern electric utilities, integrating renewable generation (solar and wind) introduces significant intermittency.
            To maintain grid balance, avoid costly load shedding, and plan day-ahead generator dispatch (unit commitment),
            grid system operators require accurate forecasts of **hourly electricity demand for the next 24 hours**.

            This project evaluates multi-horizon machine learning and recurrent neural network architectures on **18 months of Indian power grid telemetry**,
            benchmarking:
            1. **Seasonal Naive 24h Baseline** (Diurnal persistence benchmark)
            2. **Ridge Linear Regression** (Regularized multi-horizon linear modeling)
            3. **Random Forest Regressor** (Non-linear bagging ensemble)
            4. **XGBoost Regressor** (Gradient boosted decision trees)
            5. **PyTorch LSTM Neural Network** (Recurrent sequence-to-horizon deep learning)
            """)

        with st.container(border=True):
            st.markdown("### 🛡️ Strict Methodological Guarantees")
            st.markdown("""
            - **Zero Data Leakage:** All feature transformations, rolling statistics, and scalers are fitted strictly on training data.
            - **Chronological Splitting:** Never random; uses Train (2024), Validation (Q1 2025), and Test (Summer 2025).
            - **No Concurrent Future Telemetry:** Actual future solar/wind generation is treated as unknown at origin $t$.
            - **Zero Synthetic Weather:** Does not hallucinate unverified weather features; relies purely on grid telemetry and calendar periodicity.
            """)

    with col_right:
        with st.container(border=True):
            st.markdown("### 🗂️ Chronological Partitioning")
            if (FIGURES_DIR / "01_demand_time_series_and_splits.png").exists():
                st.image(str(FIGURES_DIR / "01_demand_time_series_and_splits.png"), caption="Chronological Train / Validation / Test Splits", width="stretch")

        with st.container(border=True):
            st.markdown("### 📘 Project Information")
            st.info("**Open-source machine learning project for electricity demand forecasting.**  \n**GitHub:** [Smart-Grid-Power-Demand-Forecasting](https://github.com/blessen-thomas/Smart-Grid-Power-Demand-Forecasting)")


# TAB 2: Historical Grid Telemetry
elif menu == "📊 Historical Grid Telemetry":
    render_section_banner(
        "EXPLORATORY TELEMETRY",
        "📊 Indian Electricity Grid Telemetry Analysis",
        "Exploratory analysis covering 12,984 consecutive hours from January 1, 2024 to June 24, 2025.",
    )

    if df_grid is not None:
        t1, t2, t3 = st.tabs(["Daily Diurnal Curve", "Weekly & Monthly Patterns", "Generation Mix & Correlations"])

        with t1:
            with st.container(border=True):
                st.markdown("#### 24-Hour Average Daily Rhythm (Diurnal Profile)")
                st.write("Demonstrates strong morning ramp-up, afternoon industrial plateau, and late evening residential peak.")
                if (FIGURES_DIR / "02_diurnal_hourly_demand_profile.png").exists():
                    st.image(str(FIGURES_DIR / "02_diurnal_hourly_demand_profile.png"), width="stretch")

        with t2:
            with st.container(border=True):
                st.markdown("#### Day-of-Week & Monthly Seasonal Variations")
                st.write("Highlighting lower weekend demand and intense summer peaks (May–June) driven by cooling loads.")
                if (FIGURES_DIR / "03_weekly_and_monthly_demand_patterns.png").exists():
                    st.image(str(FIGURES_DIR / "03_weekly_and_monthly_demand_patterns.png"), width="stretch")

        with t3:
            with st.container(border=True):
                st.markdown("#### Renewable Generation & Correlation Matrix")
                if (FIGURES_DIR / "04_generation_mix_and_correlation.png").exists():
                    st.image(str(FIGURES_DIR / "04_generation_mix_and_correlation.png"), width="stretch")

                st.info("""
                **Telemetry Audit Note:** 499 negative readings in `Solar (MW)` (down to -69.76 MW) are preserved in the original column.
                In electrical power systems, this is commonly hypothesized to reflect inverter auxiliary standby power drawn from the grid at night or sensor zero calibration offset.
                An experimental feature `Solar_Calibrated (MW)` was created for analysis without altering raw measurements.
                """)
    else:
        st.warning("Cleaned grid dataset not found. Please run the preprocessing pipeline first.")


# TAB 3: 24-Hour Forward Forecast Simulation
elif menu == "⚡ 24-Hour Forward Forecast":
    render_section_banner(
        "INTERACTIVE SIMULATION",
        "⚡ Interactive 24-Hour Demand Forecast Simulation",
        "Select a forecast origin time t from the held-out test set to inspect direct 24-hour predictions (t + 1 through t + 24).",
    )

    if cache_data is not None:
        timestamps = cache_data.get("timestamps", [])
        y_test_list = cache_data.get("y_test", [])
        predictions_dict = cache_data.get("predictions", {})
        models_available = cache_data.get("models", list(predictions_dict.keys()))

        # Determine strictly valid origins where actual target y_test is available
        valid_origins = min(len(timestamps), len(y_test_list))

        if valid_origins == 0:
            st.warning("⚠️ Forecast cache is incomplete. Please run the model comparison pipeline.")
        else:
            with st.container(border=True):
                c_orig, c_mod = st.columns([2, 3])
                with c_orig:
                    max_slider_idx = max(0, valid_origins - 1)
                    default_idx = min(50, max_slider_idx)
                    sample_idx = st.slider(
                        "Select Forecast Origin Time Index",
                        min_value=0,
                        max_value=max_slider_idx,
                        value=default_idx,
                        step=1,
                        help=f"Available forecast origin points: 0 to {max_slider_idx}."
                    )
                    selected_time = timestamps[sample_idx]
                    st.info(f"**Forecast Origin ($t$):** `{selected_time}`")

                with c_mod:
                    default_selection = [m for m in ["XGBoost", "LSTM", "Ridge_Linear_Regression", "Seasonal_Naive_24h"] if m in models_available]
                    selected_models = st.multiselect(
                        "Select Models to Display",
                        models_available,
                        default=default_selection if default_selection else models_available[:1],
                    )

            # Extract actual target for this forecast origin safely
            y_true_sample = np.array(y_test_list[sample_idx])

            # Compute future 24-hour timestamps for clear labeling
            try:
                origin_dt = pd.to_datetime(selected_time)
                future_hours = pd.date_range(start=origin_dt + pd.Timedelta(hours=1), periods=24, freq="h")
                window_str = f"{future_hours[0].strftime('%Y-%m-%d %H:%M')} to {future_hours[-1].strftime('%Y-%m-%d %H:%M')}"
            except Exception:
                future_hours = None
                window_str = "Next 24 Hours (t+1 through t+24)"

            st.markdown(
                f'<div class="telemetry-strip">'
                f'<span class="telemetry-chip">📅 <strong>Forecast Window:</strong> {html.escape(window_str)} (24 hourly steps)</span>'
                f'<span class="telemetry-chip">🎯 <strong>Origin Index:</strong> #{sample_idx} / {max_slider_idx}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

            active_models_for_table = []
            for m_name in selected_models:
                if m_name in predictions_dict and sample_idx < len(predictions_dict[m_name]):
                    pred_sample = np.array(predictions_dict[m_name][sample_idx])
                    active_models_for_table.append((m_name, pred_sample))
                else:
                    st.warning(f"⚠️ Model **{m_name}** does not have predictions available for origin index {sample_idx}.")

            # Interactive Altair 24h Forecast Chart inside an elevated card
            with st.container(border=True):
                forecast_chart = build_forecast_altair_chart(
                    y_true_sample=y_true_sample,
                    active_models_for_table=active_models_for_table,
                    selected_time=selected_time,
                    future_hours=future_hours,
                )
                st.altair_chart(forecast_chart, width="stretch", theme=None)

            # 24h Window Metrics Table
            if active_models_for_table:
                with st.container(border=True):
                    st.markdown("#### Forecast Window Performance Table")
                    metric_rows = []
                    actual_peak = float(np.max(y_true_sample))
                    actual_peak_h = int(np.argmax(y_true_sample)) + 1

                    for m_name, pred_sample in active_models_for_table:
                        mae = float(np.mean(np.abs(y_true_sample - pred_sample)))
                        mape = float(np.mean(np.abs(y_true_sample - pred_sample) / (y_true_sample + 1e-8)) * 100)
                        pred_peak = float(np.max(pred_sample))
                        pred_peak_h = int(np.argmax(pred_sample)) + 1
                        peak_err = pred_peak - actual_peak
                        timing_err = abs(pred_peak_h - actual_peak_h)

                        metric_rows.append({
                            "Model": m_name.replace("_", " "),
                            "Window MAE (MW)": f"{mae:,.1f}",
                            "Window MAPE (%)": f"{mape:.2f}%",
                            "Actual Peak (MW)": f"{actual_peak:,.1f} (h+{actual_peak_h})",
                            "Predicted Peak (MW)": f"{pred_peak:,.1f} (h+{pred_peak_h})",
                            "Peak Error (MW)": f"{peak_err:+,.1f}",
                            "Peak Timing Diff (h)": f"{timing_err} h",
                        })
                    st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
            else:
                st.info("ℹ️ Select at least one model from the dropdown above to display predictions and metrics.")

    else:
        st.info("Evaluation cache is loading or generating. Displaying precomputed forecast figure:")
        if (FIGURES_DIR / "07_forecast_next_24_hours.png").exists():
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "07_forecast_next_24_hours.png"), width="stretch")


# TAB 4: Model Benchmark Comparison
elif menu == "🏆 Model Benchmark Comparison":
    render_section_banner(
        "HELD-OUT TEST EVALUATION",
        "🏆 Comprehensive Model Comparison on Held-Out Test Set",
        "Fair evaluation across all 24 horizons using chronological partitioning (Test: April – June 2025).",
    )

    if df_comp is not None:
        with st.container(border=True):
            st.markdown("#### Benchmark Metrics Leaderboard")
            st.dataframe(
                df_comp.style.format({
                    "Test_MAE_MW": "{:,.2f}",
                    "Test_RMSE_MW": "{:,.2f}",
                    "Test_MAPE_%": "{:.3f}%",
                    "Test_R2": "{:.4f}",
                    "Test_Peak_MAE_MW": "{:,.2f}",
                    "Test_Peak_Bias_MW": "{:+,.2f}",
                    "Test_Peak_Timing_MAE_h": "{:.2f} h",
                }).highlight_min(subset=["Test_MAE_MW", "Test_RMSE_MW", "Test_MAPE_%", "Test_Peak_MAE_MW"], color="#d4edda")
                  .highlight_max(subset=["Test_R2"], color="#d4edda"),
                width="stretch",
                hide_index=True,
            )

        mae_chart, r2_chart = build_benchmark_bar_charts(df_comp)

        c_a, c_b = st.columns(2)
        with c_a:
            with st.container(border=True):
                st.markdown("#### Test MAE (Megawatts) – Lower is Better")
                st.altair_chart(mae_chart, width="stretch", theme=None)

        with c_b:
            with st.container(border=True):
                st.markdown("#### Test $R^2$ Score – Higher is Better")
                st.altair_chart(r2_chart, width="stretch", theme=None)

        with st.container(border=True):
            st.markdown("#### Multi-Model Error Distributions Across All Horizons")
            if (FIGURES_DIR / "06_model_error_distributions.png").exists():
                st.image(str(FIGURES_DIR / "06_model_error_distributions.png"), width="stretch")

    else:
        st.warning("Model comparison table not generated yet.")


# TAB 5: Peak Demand Analysis
elif menu == "🎯 Peak Demand Analysis":
    render_section_banner(
        "GRID RELIABILITY & DISPATCH RISK",
        "🎯 Peak Demand & Operational Risk Analysis",
        "Evaluating model accuracy specifically during peak demand hours — critical for grid stability and blackouts prevention.",
    )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("#### Operational Significance of Peak Errors")
            st.write("""
            - **Under-forecasting Peaks (Negative Bias):** Dangerous for grid operations because inadequate spinning reserves are committed, risking frequency drops and load-shedding.
            - **Over-forecasting Peaks (Positive Bias):** Results in burning excess fuel in thermal units and economic inefficiency, but maintains reliability.
            - **Peak Timing Errors:** If the forecast predicts a peak 2 hours early or late, fast-ramping peaker plants (gas/hydro) might be dispatched incorrectly.
            """)

    with col2:
        if df_comp is not None:
            with st.container(border=True):
                st.markdown("#### Peak Demand Reliability Summary")
                peak_summary = df_comp[["Model", "Test_Peak_MAE_MW", "Test_Peak_Bias_MW", "Test_Peak_Timing_MAE_h"]]
                st.table(peak_summary)

    if (FIGURES_DIR / "08_peak_demand_analysis.png").exists():
        with st.container(border=True):
            st.image(str(FIGURES_DIR / "08_peak_demand_analysis.png"), width="stretch")


# TAB 6: Technical Model Analysis
elif menu == "🔬 Technical Model Analysis":
    render_technical_model_analysis_tab(
        df_comp=df_comp,
        comp_json=comp_json,
        cache_data=cache_data,
        render_banner_fn=render_section_banner,
        render_kpi_fn=render_kpi_card,
    )
