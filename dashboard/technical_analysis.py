"""
Technical Model Analysis module for the Smart Grid Power Demand Forecasting Streamlit dashboard.

Provides reusable aligned evaluation data preparation, Altair visualization builders,
and the UI renderer for the sixth dashboard tab: "Technical Model Analysis".
"""

from typing import Dict, Any, List, Optional, Tuple
import html
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from src.evaluate import (
    calculate_metrics,
    compute_residuals,
    compute_residual_summary,
    analyze_peak_demand_comprehensive,
    compute_horizon_wise_metrics,
    validate_aligned_cache,
)

MODEL_DISPLAY_NAMES = {
    "Seasonal_Naive_24h": "Seasonal Naive 24h",
    "Ridge_Linear_Regression": "Ridge Linear Regression",
    "Random_Forest": "Random Forest",
    "XGBoost": "XGBoost",
    "LSTM": "LSTM",
}

MODEL_PALETTE = {
    "Actual Demand": "#0F172A",
    "XGBoost": "#E11D48",
    "LSTM": "#7C3AED",
    "Ridge Linear Regression": "#059669",
    "Random Forest": "#D97706",
    "Seasonal Naive 24h": "#64748B",
}

MODEL_MECHANISMS = {
    "Seasonal_Naive_24h": "Non-parametric diurnal persistence: Demand(t+h-24)",
    "Ridge_Linear_Regression": "Direct multi-output linear regression with L2 penalty (alpha=10.0)",
    "Random_Forest": "Bagging ensemble of 100 multi-output decision trees (max_depth=16)",
    "XGBoost": "Sequential gradient boosted decision trees (150 trees, lr=0.07, depth=6)",
    "LSTM": "2-layer recurrent neural network (hidden=64, seq_len=24) with dense 24h head",
}


def format_model_name(model_key: str) -> str:
    """Returns a clean human-readable label for a model identifier."""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key.replace("_", " "))


def prepare_aligned_evaluation_bundle(
    cache_data: Dict[str, Any],
    comp_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validates alignment across all five models in the forecast cache and computes
    consistent test metrics, residual distributions, standardized peak metrics,
    and horizon-wise (1-24h) error profiles from identical timestamps and targets.
    """
    alignment = validate_aligned_cache(cache_data)
    timestamps = cache_data["timestamps"]
    y_true = np.asarray(cache_data["y_test"], dtype=float)
    predictions = {
        m: np.asarray(cache_data["predictions"][m], dtype=float)
        for m in alignment["models"]
    }

    summary_rows: List[Dict[str, Any]] = []
    horizon_frames: List[pd.DataFrame] = []

    for model_key in alignment["models"]:
        y_pred = predictions[model_key]
        display_name = format_model_name(model_key)

        test_m = calculate_metrics(y_true, y_pred)
        res_m = compute_residual_summary(y_true, y_pred)
        peak_m = analyze_peak_demand_comprehensive(y_true, y_pred)

        val_m = (comp_json or {}).get(model_key, {}).get("val_metrics", {})
        val_samples = (comp_json or {}).get(model_key, {}).get("val_samples")

        row = {
            "Model_Key": model_key,
            "Model": display_name,
            "Learning_Mechanism": MODEL_MECHANISMS.get(model_key, "Forecasting model"),
            "Samples": alignment["n_origins"],
            "Val_Samples": val_samples,
            "Val_MAE_MW": val_m.get("MAE_MW"),
            "Val_RMSE_MW": val_m.get("RMSE_MW"),
            "Val_MAPE_%": val_m.get("MAPE_percent"),
            "Val_R2": val_m.get("R2_score"),
            "Test_MAE_MW": test_m["MAE_MW"],
            "Test_RMSE_MW": test_m["RMSE_MW"],
            "Test_MAPE_%": test_m["MAPE_percent"],
            "Test_R2": test_m["R2_score"],
            **res_m,
            **peak_m,
        }
        summary_rows.append(row)

        h_df = compute_horizon_wise_metrics(y_true, y_pred)
        h_df["Model_Key"] = model_key
        h_df["Model"] = display_name
        horizon_frames.append(h_df)

    metrics_df = pd.DataFrame(summary_rows).sort_values("Test_MAE_MW").reset_index(drop=True)
    horizon_df = pd.concat(horizon_frames, ignore_index=True)

    return {
        "alignment": alignment,
        "timestamps": timestamps,
        "y_true": y_true,
        "predictions": predictions,
        "metrics_df": metrics_df,
        "horizon_df": horizon_df,
    }


def _apply_chart_theme(chart: alt.Chart) -> alt.Chart:
    """Applies the shared light-surface telemetry theme to Altair charts."""
    return chart.configure_view(strokeWidth=0, fill="#FFFFFF").configure(background="#FFFFFF")


def build_common_horizon_window_chart(
    y_true_24h: np.ndarray,
    predictions_24h: Dict[str, np.ndarray],
    origin_timestamp: str,
) -> alt.Chart:
    """Builds a 24-hour forecast comparison chart with all five models and ground truth."""
    hours = np.arange(1, 25)
    try:
        origin_dt = pd.to_datetime(origin_timestamp)
        future_ts = pd.date_range(start=origin_dt + pd.Timedelta(hours=1), periods=24, freq="h")
        ts_labels = [ts.strftime("%b %d %H:%M") for ts in future_ts]
    except Exception:
        ts_labels = [f"t+{int(h)}h" for h in hours]

    records = []
    wide_df = pd.DataFrame({
        "Hour": hours,
        "Horizon": [f"h+{int(h)}" for h in hours],
        "TargetTimestamp": ts_labels,
        "Actual Demand": y_true_24h / 1000.0,
    })

    for idx, h in enumerate(hours):
        records.append({
            "Hour": int(h),
            "TargetTimestamp": ts_labels[idx],
            "Series": "Actual Demand",
            "Demand_GW": float(y_true_24h[idx] / 1000.0),
            "DashType": "solid",
        })

    ordered_series = ["Actual Demand"]
    tooltip_cols = ["Actual Demand"]
    for model_key, pred_24h in predictions_24h.items():
        label = format_model_name(model_key)
        ordered_series.append(label)
        tooltip_cols.append(label)
        wide_df[label] = pred_24h / 1000.0
        dash_style = "dashed" if model_key == "Seasonal_Naive_24h" else "solid"
        for idx, h in enumerate(hours):
            records.append({
                "Hour": int(h),
                "TargetTimestamp": ts_labels[idx],
                "Series": label,
                "Demand_GW": float(pred_24h[idx] / 1000.0),
                "DashType": dash_style,
            })

    plot_df = pd.DataFrame(records)
    domain_colors = [MODEL_PALETTE.get(s, "#0284C7") for s in ordered_series]
    y_min = float(plot_df["Demand_GW"].min())
    y_max = float(plot_df["Demand_GW"].max())
    y_pad = max(1.5, (y_max - y_min) * 0.14)
    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad], nice=False)

    model_df = plot_df[plot_df["Series"] != "Actual Demand"]
    truth_df = plot_df[plot_df["Series"] == "Actual Demand"]

    model_lines = (
        alt.Chart(model_df)
        .mark_line(strokeWidth=2.1, interpolate="monotone")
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
                    columns=3,
                    labelFont="Plus Jakarta Sans",
                    labelFontSize=12,
                    symbolStrokeWidth=3,
                ),
            ),
            strokeDash=alt.StrokeDash(
                "DashType:N",
                scale=alt.Scale(domain=["solid", "dashed"], range=[[1, 0], [6, 4]]),
                legend=None,
            ),
        )
    )

    truth_line = (
        alt.Chart(truth_df)
        .mark_line(strokeWidth=3.3, interpolate="monotone")
        .encode(
            x=alt.X(
                "Hour:Q",
                axis=alt.Axis(
                    title="Forecast Horizon (t+1 to t+24 hours)",
                    values=list(range(1, 25)),
                    format="d",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            y=alt.Y(
                "Demand_GW:Q",
                scale=y_scale,
                axis=alt.Axis(
                    title="Electricity Demand (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                    format=".1f",
                ),
            ),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=ordered_series, range=domain_colors),
            ),
        )
    )

    truth_pts = (
        alt.Chart(truth_df)
        .mark_circle(size=52, color="#0F172A", stroke="#FFFFFF", strokeWidth=1.4)
        .encode(x="Hour:Q", y=alt.Y("Demand_GW:Q", scale=y_scale))
    )

    hover = alt.selection_point(fields=["Hour"], nearest=True, on="pointerover", empty=False)
    tooltips = [
        alt.Tooltip("Horizon:N", title="Horizon"),
        alt.Tooltip("TargetTimestamp:N", title="Target Time"),
    ] + [alt.Tooltip(f"{c}:Q", title=f"{c} (GW)", format=".2f") for c in tooltip_cols]

    crosshair = (
        alt.Chart(wide_df)
        .mark_rule(color="#0284C7", strokeWidth=1.5, strokeDash=[4, 4])
        .encode(
            x="Hour:Q",
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0)),
            tooltip=tooltips,
        )
        .add_params(hover)
    )

    chart = alt.layer(model_lines, truth_line, truth_pts, crosshair).properties(
        height=390,
        title=alt.TitleParams(
            text=f"24-Hour Common Comparison at Origin {origin_timestamp}",
            subtitle="Identical actual demand and timestamps across all five models (GW)",
            font="Space Grotesk",
            fontSize=15,
            fontWeight="bold",
            subtitleFont="Plus Jakarta Sans",
            subtitleFontSize=12,
            subtitleColor="#64748B",
            anchor="start",
        ),
    )
    return _apply_chart_theme(chart)


def build_continuous_horizon_slice_chart(
    timestamps: List[str],
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    horizon_h: int = 1,
    start_idx: int = 100,
    window_hours: int = 168,
) -> alt.Chart:
    """
    Compares Actual Demand and all five model predictions at a fixed forecast horizon
    (e.g. h+1 or h+24) across a continuous multi-day test window.
    """
    n_total = len(timestamps)
    safe_start = max(0, min(start_idx, max(0, n_total - 24)))
    safe_end = min(n_total, safe_start + window_hours)
    h_idx = max(0, min(23, horizon_h - 1))

    origin_dt = pd.to_datetime(timestamps[safe_start:safe_end])
    target_dt = origin_dt + pd.Timedelta(hours=horizon_h)

    rows = []
    ordered_series = ["Actual Demand"]
    actual_vals = y_true[safe_start:safe_end, h_idx] / 1000.0
    for ts_val, val in zip(target_dt, actual_vals):
        rows.append({
            "Timestamp": ts_val,
            "Series": "Actual Demand",
            "Demand_GW": float(val),
            "DashType": "solid",
        })

    for model_key, pred_arr in predictions.items():
        label = format_model_name(model_key)
        ordered_series.append(label)
        dash_style = "dashed" if model_key == "Seasonal_Naive_24h" else "solid"
        pred_vals = pred_arr[safe_start:safe_end, h_idx] / 1000.0
        for ts_val, val in zip(target_dt, pred_vals):
            rows.append({
                "Timestamp": ts_val,
                "Series": label,
                "Demand_GW": float(val),
                "DashType": dash_style,
            })

    plot_df = pd.DataFrame(rows)
    domain_colors = [MODEL_PALETTE.get(s, "#0284C7") for s in ordered_series]
    y_min = float(plot_df["Demand_GW"].min())
    y_max = float(plot_df["Demand_GW"].max())
    y_pad = max(1.5, (y_max - y_min) * 0.12)
    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad], nice=False)

    model_df = plot_df[plot_df["Series"] != "Actual Demand"]
    truth_df = plot_df[plot_df["Series"] == "Actual Demand"]

    model_lines = (
        alt.Chart(model_df)
        .mark_line(strokeWidth=1.9, opacity=0.9)
        .encode(
            x=alt.X("Timestamp:T"),
            y=alt.Y("Demand_GW:Q", scale=y_scale),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=ordered_series, range=domain_colors),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    direction="horizontal",
                    columns=3,
                    labelFont="Plus Jakarta Sans",
                    labelFontSize=12,
                ),
            ),
            strokeDash=alt.StrokeDash(
                "DashType:N",
                scale=alt.Scale(domain=["solid", "dashed"], range=[[1, 0], [6, 4]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Timestamp:T", title="Target Timestamp", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Demand_GW:Q", title="Demand (GW)", format=".2f"),
            ],
        )
    )

    truth_line = (
        alt.Chart(truth_df)
        .mark_line(strokeWidth=2.8)
        .encode(
            x=alt.X(
                "Timestamp:T",
                axis=alt.Axis(
                    title="Target Timestamp",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            y=alt.Y(
                "Demand_GW:Q",
                scale=y_scale,
                axis=alt.Axis(
                    title="Electricity Demand (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                    format=".1f",
                ),
            ),
            color=alt.Color("Series:N", scale=alt.Scale(domain=ordered_series, range=domain_colors)),
            tooltip=[
                alt.Tooltip("Timestamp:T", title="Target Timestamp", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Demand_GW:Q", title="Demand (GW)", format=".2f"),
            ],
        )
    )

    chart = alt.layer(model_lines, truth_line).properties(
        height=370,
        title=alt.TitleParams(
            text=f"Multi-Day Continuous Trajectory at Horizon h+{horizon_h} ({safe_end - safe_start} hours)",
            subtitle="Demonstrates diurnal phase, curve smoothness, and seasonal tracking across days",
            font="Space Grotesk",
            fontSize=15,
            fontWeight="bold",
            subtitleFont="Plus Jakarta Sans",
            subtitleFontSize=12,
            subtitleColor="#64748B",
            anchor="start",
        ),
    )
    return _apply_chart_theme(chart)


def build_residual_distribution_charts(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    selected_model_key: str,
    max_box_per_model: int = 800,
) -> Tuple[alt.Chart, alt.Chart]:
    """
    Builds (1) multi-model residual boxplot and (2) exact binned residual histogram
    for the selected model. Residual = Actual Demand - Predicted Demand (GW).
    """
    box_rows = []
    hist_rows = []
    ordered_models = [format_model_name(m) for m in predictions.keys()]

    for model_key, pred_arr in predictions.items():
        label = format_model_name(model_key)
        res_gw = compute_residuals(y_true, pred_arr).ravel() / 1000.0
        step = max(1, len(res_gw) // max_box_per_model)
        sampled = res_gw[::step][:max_box_per_model]
        for val in sampled:
            box_rows.append({"Model": label, "Residual_GW": float(val)})
        if model_key == selected_model_key:
            counts, edges = np.histogram(res_gw, bins=36)
            for i in range(len(counts)):
                mid = float((edges[i] + edges[i + 1]) / 2.0)
                hist_rows.append({
                    "BinStart": float(edges[i]),
                    "BinEnd": float(edges[i + 1]),
                    "Count": int(counts[i]),
                    "Direction": "Underprediction (Actual > Pred)" if mid > 0 else "Overprediction (Pred >= Actual)",
                })

    box_df = pd.DataFrame(box_rows)
    domain_colors = [MODEL_PALETTE.get(m, "#0284C7") for m in ordered_models]

    boxplot = (
        alt.Chart(box_df)
        .mark_boxplot(extent=1.5, size=34, outliers={"size": 10, "opacity": 0.25})
        .encode(
            x=alt.X(
                "Model:N",
                sort=ordered_models,
                axis=alt.Axis(
                    title=None,
                    labelAngle=-15,
                    labelFont="Plus Jakarta Sans",
                    labelFontWeight="bold",
                    labelLimit=180,
                ),
            ),
            y=alt.Y(
                "Residual_GW:Q",
                axis=alt.Axis(
                    title="Residual = Actual - Predicted (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            color=alt.Color("Model:N", scale=alt.Scale(domain=ordered_models, range=domain_colors), legend=None),
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#E11D48", strokeDash=[5, 4], strokeWidth=1.8).encode(y="y:Q")
    box_chart = _apply_chart_theme(
        alt.layer(boxplot, zero_rule).properties(
            height=330,
            title=alt.TitleParams(
                text="Residual Spread Across All 24 Horizons (GW)",
                subtitle="Above 0 = Underprediction (Actual > Pred) | Below 0 = Overprediction",
                font="Space Grotesk",
                fontSize=14,
                fontWeight="bold",
                subtitleFont="Plus Jakarta Sans",
                subtitleFontSize=11,
                subtitleColor="#64748B",
                anchor="start",
            ),
        )
    )

    hist_df = pd.DataFrame(hist_rows)
    hist_bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.88, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "BinStart:Q",
                bin="binned",
                axis=alt.Axis(
                    title="Residual Bin (GW: Actual - Predicted)",
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            x2=alt.X2("BinEnd:Q"),
            y=alt.Y(
                "Count:Q",
                axis=alt.Axis(
                    title="Hourly Sample Count (All 47,832 Forecast Hours)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["Underprediction (Actual > Pred)", "Overprediction (Pred >= Actual)"],
                    range=["#D97706", "#0284C7"],
                ),
                legend=alt.Legend(title=None, orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Direction:N", title="Error Sign"),
                alt.Tooltip("BinStart:Q", title="Bin Start (GW)", format="+.2f"),
                alt.Tooltip("BinEnd:Q", title="Bin End (GW)", format="+.2f"),
                alt.Tooltip("Count:Q", title="Hourly Samples", format=","),
            ],
        )
    )
    zero_vrule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#0F172A", strokeDash=[4, 4], strokeWidth=1.8).encode(x="x:Q")
    hist_chart = _apply_chart_theme(
        alt.layer(hist_bars, zero_vrule).properties(
            height=330,
            title=alt.TitleParams(
                text=f"Residual Histogram: {format_model_name(selected_model_key)}",
                subtitle="Positive tail indicates underprediction; negative tail indicates overprediction",
                font="Space Grotesk",
                fontSize=14,
                fontWeight="bold",
                subtitleFont="Plus Jakarta Sans",
                subtitleFontSize=11,
                subtitleColor="#64748B",
                anchor="start",
            ),
        )
    )
    return box_chart, hist_chart


def build_actual_vs_predicted_scatter(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    selected_model_key: str,
    max_points: int = 1800,
) -> alt.Chart:
    """Builds an Actual vs Predicted scatter plot with identity diagonal y = x."""
    actual_gw = y_true.ravel() / 1000.0
    pred_gw = predictions[selected_model_key].ravel() / 1000.0
    step = max(1, len(actual_gw) // max_points)

    scatter_df = pd.DataFrame({
        "Actual_GW": actual_gw[::step],
        "Predicted_GW": pred_gw[::step],
        "Residual_GW": (actual_gw[::step] - pred_gw[::step]),
    })
    lo = float(min(scatter_df["Actual_GW"].min(), scatter_df["Predicted_GW"].min())) - 2.0
    hi = float(max(scatter_df["Actual_GW"].max(), scatter_df["Predicted_GW"].max())) + 2.0
    diag_df = pd.DataFrame({"Actual_GW": [lo, hi], "Predicted_GW": [lo, hi]})

    model_label = format_model_name(selected_model_key)
    pts = (
        alt.Chart(scatter_df)
        .mark_circle(size=24, opacity=0.38, color=MODEL_PALETTE.get(model_label, "#0284C7"))
        .encode(
            x=alt.X(
                "Actual_GW:Q",
                scale=alt.Scale(domain=[lo, hi], nice=False),
                axis=alt.Axis(
                    title="Actual Demand (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            y=alt.Y(
                "Predicted_GW:Q",
                scale=alt.Scale(domain=[lo, hi], nice=False),
                axis=alt.Axis(
                    title="Predicted Demand (GW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            tooltip=[
                alt.Tooltip("Actual_GW:Q", title="Actual (GW)", format=".2f"),
                alt.Tooltip("Predicted_GW:Q", title="Predicted (GW)", format=".2f"),
                alt.Tooltip("Residual_GW:Q", title="Residual (GW)", format="+.2f"),
            ],
        )
    )
    diag = (
        alt.Chart(diag_df)
        .mark_line(color="#0F172A", strokeDash=[6, 4], strokeWidth=2)
        .encode(x="Actual_GW:Q", y="Predicted_GW:Q")
    )
    chart = alt.layer(pts, diag).properties(
        height=350,
        title=alt.TitleParams(
            text=f"Actual vs. Predicted Demand: {model_label}",
            subtitle="Points below the dashed y=x line represent underprediction (Actual > Predicted)",
            font="Space Grotesk",
            fontSize=14,
            fontWeight="bold",
            subtitleFont="Plus Jakarta Sans",
            subtitleFontSize=11,
            subtitleColor="#64748B",
            anchor="start",
        ),
    )
    return _apply_chart_theme(chart)


def build_metric_comparison_chart(
    metrics_df: pd.DataFrame,
    metric_col: str,
    title: str,
    axis_title: str,
    higher_is_better: bool = False,
    fmt: str = ",.2f",
) -> alt.Chart:
    """Builds a horizontal bar chart comparing a single evaluation metric across all five models."""
    plot_df = metrics_df.copy()
    best_val = plot_df[metric_col].max() if higher_is_better else plot_df[metric_col].min()
    plot_df["Tier"] = np.where(
        plot_df[metric_col] == best_val,
        "Best",
        np.where(plot_df[metric_col] < 0, "Negative", "Other"),
    )
    plot_df["LabelText"] = plot_df[metric_col].map(lambda v: format(v, fmt))
    sort_order = "descending" if higher_is_better else "ascending"

    x_min = min(0.0, float(plot_df[metric_col].min()))
    x_max = float(plot_df[metric_col].max())
    pad = max(0.08 * abs(x_max - x_min), 1e-3)

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=6, height=24)
        .encode(
            y=alt.Y(
                "Model:N",
                sort=alt.EncodingSortField(field=metric_col, order=sort_order),
                axis=alt.Axis(title=None, labelFont="Plus Jakarta Sans", labelFontWeight="bold", labelLimit=180),
            ),
            x=alt.X(
                f"{metric_col}:Q",
                scale=alt.Scale(domain=[x_min - (pad if x_min < 0 else 0.0), x_max + pad * 1.8]),
                axis=alt.Axis(
                    title=axis_title,
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            color=alt.Color(
                "Tier:N",
                scale=alt.Scale(
                    domain=["Best", "Other", "Negative"],
                    range=["#059669" if higher_is_better else "#0284C7", "#64748B", "#E11D48"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip(f"{metric_col}:Q", title=axis_title, format=fmt),
            ],
        )
    )
    labels = (
        alt.Chart(plot_df)
        .mark_text(align="left", baseline="middle", dx=6, font="JetBrains Mono", fontSize=11, fontWeight="bold")
        .encode(
            y=alt.Y("Model:N", sort=alt.EncodingSortField(field=metric_col, order=sort_order)),
            x=f"{metric_col}:Q",
            text="LabelText:N",
        )
    )
    return _apply_chart_theme(
        alt.layer(bars, labels).properties(
            height=230,
            title=alt.TitleParams(text=title, font="Space Grotesk", fontSize=14, fontWeight="bold", anchor="start"),
        )
    )


def build_over_under_prediction_chart(metrics_df: pd.DataFrame) -> alt.Chart:
    """Builds a 100% stacked horizontal bar chart of underprediction vs overprediction share."""
    rows = []
    for _, row in metrics_df.iterrows():
        rows.append({
            "Model": row["Model"],
            "Direction": "Underprediction (Actual > Pred)",
            "Share_Pct": float(row["Underprediction_Pct"]),
            "Mean_Residual_MW": float(row["Mean_Residual_MW"]),
        })
        rows.append({
            "Model": row["Model"],
            "Direction": "Overprediction (Pred > Actual)",
            "Share_Pct": float(row["Overprediction_Pct"]),
            "Mean_Residual_MW": float(row["Mean_Residual_MW"]),
        })
    plot_df = pd.DataFrame(rows)
    chart = (
        alt.Chart(plot_df)
        .mark_bar(height=24)
        .encode(
            y=alt.Y("Model:N", sort=list(metrics_df["Model"]), axis=alt.Axis(title=None, labelLimit=180, labelFont="Plus Jakarta Sans", labelFontWeight="bold")),
            x=alt.X("Share_Pct:Q", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(title="Share of Forecast Hours (%)", labelFont="JetBrains Mono", titleFont="Plus Jakarta Sans", titleFontWeight="bold")),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(
                    domain=["Underprediction (Actual > Pred)", "Overprediction (Pred > Actual)"],
                    range=["#D97706", "#0284C7"],
                ),
                legend=alt.Legend(title=None, orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Direction:N", title="Direction"),
                alt.Tooltip("Share_Pct:Q", title="Share (%)", format=".2f"),
                alt.Tooltip("Mean_Residual_MW:Q", title="Net Mean Residual (MW)", format="+,.2f"),
            ],
        )
        .properties(
            height=250,
            title=alt.TitleParams(
                text="Overprediction vs. Underprediction Share Across All Test Hours",
                font="Space Grotesk",
                fontSize=14,
                fontWeight="bold",
                anchor="start",
            ),
        )
    )
    return _apply_chart_theme(chart)


def build_horizon_error_line_chart(
    horizon_df: pd.DataFrame,
    metric_col: str = "MAE_MW",
    metric_label: str = "MAE (MW)",
) -> alt.Chart:
    """Builds a 1-24 hour horizon-wise error curve for all five models."""
    ordered_models = [format_model_name(m) for m in MODEL_MECHANISMS.keys() if format_model_name(m) in horizon_df["Model"].unique()]
    domain_colors = [MODEL_PALETTE.get(m, "#0284C7") for m in ordered_models]

    y_min = float(horizon_df[metric_col].min())
    y_max = float(horizon_df[metric_col].max())
    y_pad = max(0.08 * (y_max - y_min), 1e-3)
    if metric_col == "Mean_Residual_MW":
        y_min = min(y_min, 0.0)
        y_max = max(y_max, 0.0)
        y_pad = max(0.1 * (y_max - y_min), 100.0)

    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad], nice=False)

    lines = (
        alt.Chart(horizon_df)
        .mark_line(strokeWidth=2.5, interpolate="monotone")
        .encode(
            x=alt.X(
                "Horizon_Hour:Q",
                axis=alt.Axis(
                    title="Forecast Horizon Step (h = 1 to 24 hours ahead)",
                    values=list(range(1, 25)),
                    format="d",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            y=alt.Y(
                f"{metric_col}:Q",
                scale=y_scale,
                axis=alt.Axis(
                    title=metric_label,
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=ordered_models, range=domain_colors),
                legend=alt.Legend(title=None, orient="top", direction="horizontal", columns=3, labelFont="Plus Jakarta Sans", labelFontSize=12),
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Horizon_Hour:Q", title="Horizon (h+)", format="d"),
                alt.Tooltip("MAE_MW:Q", title="MAE (MW)", format=",.2f"),
                alt.Tooltip("RMSE_MW:Q", title="RMSE (MW)", format=",.2f"),
                alt.Tooltip("MAPE_percent:Q", title="MAPE (%)", format=".3f"),
                alt.Tooltip("Mean_Residual_MW:Q", title="Mean Residual (MW)", format="+,.2f"),
            ],
        )
    )
    pts = (
        alt.Chart(horizon_df)
        .mark_circle(size=44, opacity=0.9)
        .encode(
            x="Horizon_Hour:Q",
            y=alt.Y(f"{metric_col}:Q", scale=y_scale),
            color=alt.Color("Model:N", scale=alt.Scale(domain=ordered_models, range=domain_colors), legend=None),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Horizon_Hour:Q", title="Horizon (h+)", format="d"),
                alt.Tooltip(f"{metric_col}:Q", title=metric_label, format=",.2f"),
            ],
        )
    )
    layers = [lines, pts]
    if metric_col == "Mean_Residual_MW":
        layers.append(alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#0F172A", strokeDash=[5, 4]).encode(y="y:Q"))

    chart = alt.layer(*layers).properties(
        height=390,
        title=alt.TitleParams(
            text=f"{metric_label} Across Forecast Horizons h+1 through h+24",
            subtitle="Computed independently at each lead hour across all 1,993 aligned test origins",
            font="Space Grotesk",
            fontSize=15,
            fontWeight="bold",
            subtitleFont="Plus Jakarta Sans",
            subtitleFontSize=12,
            subtitleColor="#64748B",
            anchor="start",
        ),
    )
    return _apply_chart_theme(chart)


def build_peak_comparison_chart(metrics_df: pd.DataFrame) -> alt.Chart:
    """
    Compares Peak Error under both standardized definitions:
    A. Peak MAE at Actual Peak Hour
    B. Daily Maximum Demand MAE
    """
    rows = []
    for _, row in metrics_df.iterrows():
        rows.append({
            "Model": row["Model"],
            "MetricDefinition": "A. At Actual Peak Hour (MAE)",
            "MAE_MW": float(row["Actual_Hour_Peak_MAE_MW"]),
            "Bias_MW": float(row["Actual_Hour_Peak_Bias_MW"]),
        })
        rows.append({
            "Model": row["Model"],
            "MetricDefinition": "B. Daily Max Demand (MAE)",
            "MAE_MW": float(row["Daily_Max_MAE_MW"]),
            "Bias_MW": float(row["Daily_Max_Bias_MW"]),
        })
    plot_df = pd.DataFrame(rows)
    chart = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X(
                "Model:N",
                sort=list(metrics_df["Model"]),
                axis=alt.Axis(title=None, labelAngle=-12, labelFont="Plus Jakarta Sans", labelFontWeight="bold", labelLimit=180),
            ),
            xOffset="MetricDefinition:N",
            y=alt.Y(
                "MAE_MW:Q",
                axis=alt.Axis(
                    title="Peak Error MAE (MW)",
                    grid=True,
                    gridColor="#E2E8F0",
                    gridDash=[3, 3],
                    labelFont="JetBrains Mono",
                    titleFont="Plus Jakarta Sans",
                    titleFontWeight="bold",
                ),
            ),
            color=alt.Color(
                "MetricDefinition:N",
                scale=alt.Scale(
                    domain=["A. At Actual Peak Hour (MAE)", "B. Daily Max Demand (MAE)"],
                    range=["#E11D48", "#0284C7"],
                ),
                legend=alt.Legend(title=None, orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("MetricDefinition:N", title="Peak Definition"),
                alt.Tooltip("MAE_MW:Q", title="Peak MAE (MW)", format=",.2f"),
                alt.Tooltip("Bias_MW:Q", title="Peak Bias Pred-Actual (MW)", format="+,.2f"),
            ],
        )
        .properties(
            height=330,
            title=alt.TitleParams(
                text="Standardized Peak Demand Error Comparison (Definitions A vs. B)",
                subtitle="Definition A evaluates error at the true peak hour; Definition B compares 24h window maxima",
                font="Space Grotesk",
                fontSize=14,
                fontWeight="bold",
                subtitleFont="Plus Jakarta Sans",
                subtitleFontSize=11,
                subtitleColor="#64748B",
                anchor="start",
            ),
        )
    )
    return _apply_chart_theme(chart)


def render_technical_model_analysis_tab(
    df_comp: Optional[pd.DataFrame],
    comp_json: Optional[Dict[str, Any]],
    cache_data: Optional[Dict[str, Any]],
    render_banner_fn,
    render_kpi_fn,
) -> None:
    """Renders the sixth Streamlit tab: Technical Model Analysis."""
    render_banner_fn(
        "TECHNICAL DEEP-DIVE & VIVA REFERENCE",
        "🔬 Technical Model Analysis",
        "Fair common-sample evaluation, residual & horizon diagnostics, architectural differences, and engineering limitations.",
    )

    if cache_data is None:
        st.error("Forecast cache (`results/dashboard_forecast_cache.json`) is missing. Run `python -m src.compare_models` first.")
        return

    try:
        bundle = prepare_aligned_evaluation_bundle(cache_data, comp_json)
    except ValueError as exc:
        st.error(f"Data-alignment validation failed: {exc}")
        return

    align = bundle["alignment"]
    timestamps = bundle["timestamps"]
    y_true = bundle["y_true"]
    predictions = bundle["predictions"]
    metrics_df = bundle["metrics_df"]
    horizon_df = bundle["horizon_df"]
    meta = cache_data.get("metadata", {})

    best_row = metrics_df.iloc[0]
    naive_row = metrics_df.loc[metrics_df["Model_Key"] == "Seasonal_Naive_24h"].iloc[0]
    eval_offset = meta.get("eval_offset", 23)

    # Alignment Guarantee Strip
    st.markdown(
        f'<div class="telemetry-strip">'
        f'<span class="telemetry-chip">✅ <strong>Fair Alignment Verified:</strong> {align["n_origins"]:,} identical test origins × {align["horizon_hours"]} horizons</span>'
        f'<span class="telemetry-chip">📅 <strong>Common Test Period:</strong> {html.escape(align["start_timestamp"][:16])} → {html.escape(align["end_timestamp"][:16])}</span>'
        f'<span class="telemetry-chip">🔢 <strong>LSTM Warm-up Offset:</strong> {eval_offset}h applied to all 5 models</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_fn(
                "Common Test Origins",
                f"{align['n_origins']:,}",
                f"Shape ({align['n_origins']}, 24) per model",
                "#0284C7",
                "#E0F2FE",
                "#0369A1",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_fn(
                "Best Overall Test MAE",
                f"{best_row['Test_MAE_MW']:,.0f} MW",
                f"{best_row['Model']} ({best_row['Test_MAPE_%']:.2f}% MAPE)",
                "#059669",
                "#D1FAE5",
                "#047857",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_fn(
                "True Seasonal Naive MAE",
                f"{naive_row['Test_MAE_MW']:,.0f} MW",
                f"R² = {naive_row['Test_R2']:.4f} (24h Lag Fixed)",
                "#64748B",
                "#F1F5F9",
                "#334155",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_fn(
                "Lowest Actual-Hour Peak MAE",
                f"{metrics_df['Actual_Hour_Peak_MAE_MW'].min():,.0f} MW",
                metrics_df.loc[metrics_df["Actual_Hour_Peak_MAE_MW"].idxmin(), "Model"],
                "#E11D48",
                "#FFE4E6",
                "#BE123C",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f = st.tabs([
        "A. Prediction Comparison",
        "B. Why Models Differ",
        "C. Error & Peak Analysis",
        "D. Horizon Error (1–24h)",
        "E. Limitations & Overfitting",
        "F. Viva Terminology",
    ])

    # ------------------------------------------------------------------
    # SUBSECTION A: Model Prediction Comparison
    # ------------------------------------------------------------------
    with tab_a:
        with st.container(border=True):
            st.markdown("#### 24-Hour Common Graph: Actual Demand vs. All Five Models")
            st.caption(
                "All five models are evaluated on identical forecast origins, identical ground-truth demand arrays, "
                "and identical 24-hour horizons (t+1 through t+24)."
            )

            # Useful presets for viva demonstration
            daily_peaks = np.max(y_true, axis=1)
            peak_origin_idx = int(np.argmax(daily_peaks))
            xgb_mae_per_origin = np.mean(np.abs(y_true - predictions["XGBoost"]), axis=1)
            hardest_xgb_idx = int(np.argmax(xgb_mae_per_origin))

            col_ctrl1, col_ctrl2 = st.columns([2, 3])
            with col_ctrl1:
                preset = st.selectbox(
                    "Quick Origin Preset",
                    [
                        "Custom Slider Index",
                        f"Highest Test Peak Demand (#{peak_origin_idx})",
                        f"Largest XGBoost Window Error (#{hardest_xgb_idx})",
                        "Mid-Test Snapshot (#200)",
                    ],
                )
            with col_ctrl2:
                default_idx = 200 if preset == "Custom Slider Index" else (
                    peak_origin_idx if "Highest Test Peak" in preset else (
                        hardest_xgb_idx if "Largest XGBoost" in preset else 200
                    )
                )
                origin_idx = st.slider(
                    "Forecast Origin Index (Aligned Test Set)",
                    min_value=0,
                    max_value=align["n_origins"] - 1,
                    value=min(default_idx, align["n_origins"] - 1),
                    step=1,
                    key="tech_origin_slider",
                )

            ordered_preds_24h = {m: predictions[m][origin_idx] for m in align["models"]}
            common_chart = build_common_horizon_window_chart(
                y_true_24h=y_true[origin_idx],
                predictions_24h=ordered_preds_24h,
                origin_timestamp=timestamps[origin_idx],
            )
            st.altair_chart(common_chart, width="stretch", theme=None)

            # Window snapshot metrics
            snap_rows = []
            y_win = y_true[origin_idx]
            for m in align["models"]:
                p_win = ordered_preds_24h[m]
                res_win = y_win - p_win
                snap_rows.append({
                    "Model": format_model_name(m),
                    "Window MAE (MW)": f"{np.mean(np.abs(res_win)):,.1f}",
                    "Window RMSE (MW)": f"{np.sqrt(np.mean(res_win ** 2)):,.1f}",
                    "Mean Residual (Actual-Pred, MW)": f"{np.mean(res_win):+,.1f}",
                    "Actual Peak (MW)": f"{np.max(y_win):,.1f} (h+{int(np.argmax(y_win))+1})",
                    "Predicted Max (MW)": f"{np.max(p_win):,.1f} (h+{int(np.argmax(p_win))+1})",
                })
            st.dataframe(pd.DataFrame(snap_rows), width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown("#### Multi-Day Continuous Window Comparison by Horizon Step")
            c_h, c_s, c_w = st.columns(3)
            with c_h:
                horizon_sel = st.slider("Fixed Horizon Step (h+)", 1, 24, 1, key="tech_horizon_slice")
            with c_s:
                start_sel = st.slider("Start Origin Index", 0, max(0, align["n_origins"] - 168), 100, step=24, key="tech_window_start")
            with c_w:
                win_len = st.selectbox("Window Length (hours)", [72, 168, 336], index=1, key="tech_window_len")

            slice_chart = build_continuous_horizon_slice_chart(
                timestamps=timestamps,
                y_true=y_true,
                predictions=predictions,
                horizon_h=horizon_sel,
                start_idx=start_sel,
                window_hours=win_len,
            )
            st.altair_chart(slice_chart, width="stretch", theme=None)

            st.info(
                "**Why the Curves Differ on Identical Data:** Seasonal Naive reproduces yesterday's exact diurnal shape shifted by 24 hours "
                "(showing a 1-day lag during sudden weather or weekday/weekend transitions). Ridge produces smooth linear combinations of calendar harmonics and lags. "
                "Random Forest outputs piecewise-constant averaged step predictions, dampening sharp spikes. XGBoost corrects residual errors sequentially across trees, "
                "tracking ramps more tightly. LSTM compresses the 24-hour input sequence through a single 64-unit bottleneck, producing smooth curves shifted below the Summer 2025 demand level."
            )

    # ------------------------------------------------------------------
    # SUBSECTION B: Why Models Produce Different Predictions
    # ------------------------------------------------------------------
    with tab_b:
        with st.container(border=True):
            st.markdown("#### Architectural Mechanisms: Verified Behavior vs. Technical Hypotheses")
            st.write(
                "Each forecasting architecture applies a different mathematical mapping from the same historical grid state "
                "to the 24-hour output vector. Below, **Verified Findings** come directly from measured metrics, while **Possible Explanations** "
                "describe hypothesized causes not directly isolated by controlled ablation experiments."
            )

            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("""
                ##### 1. Seasonal Naive 24h
                - **Mechanism:** Seasonal baseline forecasting using `Prediction(t+h) = Demand(t+h-24)` for all `h=1..24`. Reuses exact demand from the previous day's corresponding hour.
                - **Verified Findings:** Test MAE `6,674.92 MW`, R² `0.5183`. Beats Ridge and LSTM on overall Test MAE and achieves the lowest actual-hour peak MAE (`6,022.88 MW`).
                - **Limitation:** Struggles with sudden day-to-day demand changes (weekday-to-weekend drops, heatwave onset, holidays) because it has zero mechanism to adjust for trend or calendar shifts.

                ##### 2. Ridge Linear Regression
                - **Mechanism:** Direct multi-output linear regression with **L2 regularization** (`alpha=10.0`), shrinking correlated lag coefficients to stabilize collinear inputs.
                - **Verified Findings:** Very accurate at `h+1` (`1,508 MW` MAE), where persistence from `demand_lag_0h` is nearly linear, but degrades to `9,569 MW` MAE at `h+15` (overall Test MAE `7,077.67 MW`, R² `0.5021`).
                - **Limitation / Hypothesis:** Linear additivity cannot model nonlinear interactions (e.g., how afternoon solar ramps interact differently with weekend vs. weekday cooling demand).

                ##### 3. Random Forest Regressor
                - **Mechanism:** **Ensemble learning** via **bagging** (bootstrap aggregation) of 100 independent decision trees (`max_depth=16`), averaging leaf predictions to reduce variance.
                - **Verified Findings:** Test MAE `5,912.98 MW`, R² `0.6550` — substantially better than Ridge and Seasonal Naive on overall accuracy, yet underpredicts actual-hour peaks `86.95%` of the time (`-6,290 MW` bias).
                - **Limitation / Hypothesis:** Tree leaf averaging cannot extrapolate beyond historical 2024 training leaf means and smooths out extreme peak demands.
                """)

            with col_r:
                st.markdown("""
                ##### 4. XGBoost Regressor
                - **Mechanism:** **Gradient boosting** with **sequential decision-tree learning** (`150` estimators, `max_depth=6`, `lr=0.07`). Each tree fits the negative gradient of the squared-error loss to perform **sequential error correction**.
                - **Verified Findings:** Best overall Test MAE (`5,380.04 MW`), RMSE (`7,477.81 MW`), MAPE (`2.704%`), R² (`0.7034`), and Daily Max MAE (`4,562.45 MW`). Still exhibits `-5,128.19 MW` bias at actual peak hours (`81.59%` underprediction).
                - **Limitation / Hypothesis:** Squared-error loss optimizes conditional mean rather than upper quantiles, and tree splits still cap extrapolation when Summer 2025 demand exceeds 2024 training regimes without temperature telemetry.

                ##### 5. PyTorch LSTM Neural Network
                - **Mechanism:** **Recurrent neural network** using **memory cells and gates** (input, forget, output gates) across a 24-hour sequence (`seq_len=24`) to encode sequential dynamics into a 64-unit hidden vector before a dense 24-hour projection head.
                - **Verified Findings:** Highest ML/DL Test MAE (`8,169.85 MW`), R² `0.4019`, and severe systematic underprediction (`+3,715.59 MW` mean residual; underpredicts `65.17%` of all hours and `96.64%` of actual peak hours).
                - **Possible Explanations (Hypotheses):** Performance depends heavily on architecture, training configuration (trained for 15 epochs without learning-rate scheduling or residual skip connections from `demand_lag_0h`), and dataset size (`8,616` training sequences). Without weather covariates, forcing 24 timesteps through a regularized 64-dim bottleneck with `StandardScaler` target normalization likely caused mean-reversion toward the 2024 training mean (`192.0 GW`) rather than tracking the `203.4 GW` Summer 2025 baseline.
                """)

    # ------------------------------------------------------------------
    # SUBSECTION C: Error Analysis & Standardized Peak Analysis
    # ------------------------------------------------------------------
    with tab_c:
        with st.container(border=True):
            st.markdown("#### Residual Convention & Overprediction vs. Underprediction")
            st.info(
                "**Consistent Residual Definition:** `Residual = Actual Demand − Predicted Demand` (MW or GW).  \n"
                "• **Positive Residual (> 0):** **Underprediction** (actual grid load exceeded model forecast — reserve risk).  \n"
                "• **Negative Residual (< 0):** **Overprediction** (model forecast exceeded actual grid load — dispatch excess).  \n"
                "*(Note: Forecast Bias = Predicted − Actual = −Mean Residual.)*"
            )

            col_ov1, col_ov2 = st.columns([3, 2])
            with col_ov1:
                st.altair_chart(build_over_under_prediction_chart(metrics_df), width="stretch", theme=None)
            with col_ov2:
                bias_cols = [
                    "Model",
                    "Mean_Residual_MW",
                    "Forecast_Bias_MW",
                    "Underprediction_Pct",
                    "Overprediction_Pct",
                    "Mean_Underprediction_MW",
                    "Mean_Overprediction_MW",
                ]
                bias_disp = metrics_df[bias_cols].rename(columns={
                    "Mean_Residual_MW": "Mean Residual (Act-Pred)",
                    "Forecast_Bias_MW": "Forecast Bias (Pred-Act)",
                    "Underprediction_Pct": "Underpred (%)",
                    "Overprediction_Pct": "Overpred (%)",
                    "Mean_Underprediction_MW": "Avg Underpred (MW)",
                    "Mean_Overprediction_MW": "Avg Overpred (MW)",
                })
                st.dataframe(
                    bias_disp.style.format({
                        "Mean Residual (Act-Pred)": "{:+,.1f}",
                        "Forecast Bias (Pred-Act)": "{:+,.1f}",
                        "Underpred (%)": "{:.2f}%",
                        "Overpred (%)": "{:.2f}%",
                        "Avg Underpred (MW)": "{:,.1f}",
                        "Avg Overpred (MW)": "{:,.1f}",
                    }),
                    width="stretch",
                    hide_index=True,
                )

        with st.container(border=True):
            st.markdown("#### Residual Distribution & Actual vs. Predicted Scatter")
            selected_err_model = st.selectbox(
                "Inspect Detailed Residual Histogram & Scatter for Model",
                align["models"],
                index=align["models"].index("XGBoost") if "XGBoost" in align["models"] else 0,
                format_func=format_model_name,
                key="tech_err_model_select",
            )
            box_chart, hist_chart = build_residual_distribution_charts(y_true, predictions, selected_err_model)
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                st.altair_chart(box_chart, width="stretch", theme=None)
            with c_r2:
                st.altair_chart(hist_chart, width="stretch", theme=None)

            scatter_chart = build_actual_vs_predicted_scatter(y_true, predictions, selected_err_model)
            st.altair_chart(scatter_chart, width="stretch", theme=None)

        with st.container(border=True):
            st.markdown("#### Global Accuracy Metrics Comparison (MAE, RMSE, MAPE, R²)")
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.altair_chart(
                    build_metric_comparison_chart(metrics_df, "Test_MAE_MW", "Test MAE (MW) — Lower is Better", "MAE (MW)", False, ",.2f"),
                    width="stretch",
                    theme=None,
                )
                st.altair_chart(
                    build_metric_comparison_chart(metrics_df, "Test_MAPE_%", "Test MAPE (%) — Lower is Better", "MAPE (%)", False, ".3f"),
                    width="stretch",
                    theme=None,
                )
            with c_m2:
                st.altair_chart(
                    build_metric_comparison_chart(metrics_df, "Test_RMSE_MW", "Test RMSE (MW) — Lower is Better", "RMSE (MW)", False, ",.2f"),
                    width="stretch",
                    theme=None,
                )
                st.altair_chart(
                    build_metric_comparison_chart(metrics_df, "Test_R2", "Test R² Score — Higher is Better", "R² Score", True, ".4f"),
                    width="stretch",
                    theme=None,
                )

        with st.container(border=True):
            st.markdown("#### Standardized Peak-Demand Error Comparison")
            st.write(
                "To eliminate ambiguity across evaluation modules, peak errors are reported under **two distinct definitions**:  \n"
                "• **Method A (Peak Error at Actual Peak Hour):** Compares the prediction at the exact timestamp of the actual peak against the actual peak demand.  \n"
                "• **Method B (Daily Maximum Demand Error):** Compares the maximum predicted demand anywhere in the 24h window against the maximum actual demand."
            )
            st.altair_chart(build_peak_comparison_chart(metrics_df), width="stretch", theme=None)

            peak_table = metrics_df[[
                "Model",
                "Actual_Hour_Peak_MAE_MW",
                "Actual_Hour_Peak_Bias_MW",
                "Actual_Hour_Underprediction_Pct",
                "Daily_Max_MAE_MW",
                "Daily_Max_Bias_MW",
                "Daily_Max_Underprediction_Pct",
                "Peak_Timing_MAE_Hours",
                "Peak_Timing_Exact_Match_Pct",
            ]].rename(columns={
                "Actual_Hour_Peak_MAE_MW": "A: Actual-Hour MAE (MW)",
                "Actual_Hour_Peak_Bias_MW": "A: Actual-Hour Bias (MW)",
                "Actual_Hour_Underprediction_Pct": "A: Underpred (%)",
                "Daily_Max_MAE_MW": "B: Daily-Max MAE (MW)",
                "Daily_Max_Bias_MW": "B: Daily-Max Bias (MW)",
                "Daily_Max_Underprediction_Pct": "B: Underpred (%)",
                "Peak_Timing_MAE_Hours": "Timing MAE (h)",
                "Peak_Timing_Exact_Match_Pct": "Exact Peak Hour (%)",
            })
            st.dataframe(
                peak_table.style.format({
                    "A: Actual-Hour MAE (MW)": "{:,.2f}",
                    "A: Actual-Hour Bias (MW)": "{:+,.2f}",
                    "A: Underpred (%)": "{:.1f}%",
                    "B: Daily-Max MAE (MW)": "{:,.2f}",
                    "B: Daily-Max Bias (MW)": "{:+,.2f}",
                    "B: Underpred (%)": "{:.1f}%",
                    "Timing MAE (h)": "{:.2f}",
                    "Exact Peak Hour (%)": "{:.1f}%",
                }),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # SUBSECTION D: Error by Forecast Horizon (Hours 1-24)
    # ------------------------------------------------------------------
    with tab_d:
        with st.container(border=True):
            st.markdown("#### Error Profile Across Forecast Horizons (Hour 1 through Hour 24)")
            metric_choice = st.selectbox(
                "Select Horizon Metric",
                [
                    ("MAE_MW", "MAE (MW)"),
                    ("RMSE_MW", "RMSE (MW)"),
                    ("MAPE_percent", "MAPE (%)"),
                    ("Mean_Residual_MW", "Mean Residual = Actual - Predicted (MW)"),
                ],
                format_func=lambda item: item[1],
                key="tech_horizon_metric",
            )
            h_chart = build_horizon_error_line_chart(horizon_df, metric_choice[0], metric_choice[1])
            st.altair_chart(h_chart, width="stretch", theme=None)

            # Computed summary at key horizons h=1, 6, 12, 16, 24
            pivot_mae = horizon_df.pivot(index="Model", columns="Horizon_Hour", values="MAE_MW")
            summary_h_rows = []
            for m_label in metrics_df["Model"]:
                s = pivot_mae.loc[m_label]
                min_h = int(s.idxmin())
                max_h = int(s.idxmax())
                summary_h_rows.append({
                    "Model": m_label,
                    "h+1 MAE (MW)": float(s[1]),
                    "h+6 MAE (MW)": float(s[6]),
                    "h+12 MAE (MW)": float(s[12]),
                    "h+18 MAE (MW)": float(s[18]),
                    "h+24 MAE (MW)": float(s[24]),
                    "Lowest Error Horizon": f"h+{min_h} ({s[min_h]:,.0f} MW)",
                    "Highest Error Horizon": f"h+{max_h} ({s[max_h]:,.0f} MW)",
                })
            st.dataframe(
                pd.DataFrame(summary_h_rows).style.format({
                    "h+1 MAE (MW)": "{:,.1f}",
                    "h+6 MAE (MW)": "{:,.1f}",
                    "h+12 MAE (MW)": "{:,.1f}",
                    "h+18 MAE (MW)": "{:,.1f}",
                    "h+24 MAE (MW)": "{:,.1f}",
                }),
                width="stretch",
                hide_index=True,
            )

            st.success(
                "**Key Empirical Finding — Errors Do NOT Increase Monotonically to Hour 24:**  \n"
                "1. **Seasonal Naive 24h** remains nearly flat across all 24 horizons (~6,670 to ~6,677 MW MAE) because every horizon "
                "`t+h` uses the exact same 24-hour lookback distance `t+h-24`.  \n"
                "2. **ML & LSTM Models** achieve their lowest error at `h+1` (anchored by `demand_lag_0h`), **peak in the mid-to-late horizon "
                "(h+15 to h+17)**, and **improve again toward h+24**. At `h+24`, the target corresponds to the exact same time-of-day as `demand_lag_0h`, "
                "`demand_lag_24h`, and `demand_lag_168h` at forecast origin `t`, restoring strong diurnal autocorrelation."
            )

    # ------------------------------------------------------------------
    # SUBSECTION E: Model Limitations and Performance Analysis
    # ------------------------------------------------------------------
    with tab_e:
        with st.container(border=True):
            st.markdown("#### Comprehensive Technical Comparison Table (Aligned Validation N=2,137 & Test N=1,993)")
            limitation_notes = {
                "XGBoost": "Underpredicts summer peaks (-5,128 MW bias at actual peak hour); lacks weather inputs.",
                "Random_Forest": "Weakest Val generalization (9,733 MW MAE); leaf averaging attenuates extreme peaks.",
                "Seasonal_Naive_24h": "Cannot anticipate heatwave ramps, weekday/weekend shifts, or holiday anomalies.",
                "Ridge_Linear_Regression": "Linear additivity underfits mid-horizon diurnal/renewable nonlinearities (h+15 peak error).",
                "LSTM": "Largest systematic underprediction (+3,716 MW mean residual); 96.6% peak underprediction rate.",
            }
            tech_table = metrics_df.copy()
            tech_table["Observed_Limitations"] = tech_table["Model_Key"].map(limitation_notes)
            display_tech = tech_table[[
                "Model",
                "Learning_Mechanism",
                "Val_MAE_MW",
                "Test_MAE_MW",
                "Test_RMSE_MW",
                "Test_MAPE_%",
                "Test_R2",
                "Actual_Hour_Peak_MAE_MW",
                "Daily_Max_MAE_MW",
                "Observed_Limitations",
            ]].rename(columns={
                "Learning_Mechanism": "Learning Mechanism",
                "Val_MAE_MW": "Val MAE (MW)",
                "Test_MAE_MW": "Test MAE (MW)",
                "Test_RMSE_MW": "Test RMSE (MW)",
                "Test_MAPE_%": "Test MAPE (%)",
                "Test_R2": "Test R²",
                "Actual_Hour_Peak_MAE_MW": "Peak MAE (Act Hr)",
                "Daily_Max_MAE_MW": "Peak MAE (Daily Max)",
                "Observed_Limitations": "Observed Limitations",
            })
            st.dataframe(
                display_tech.style.format({
                    "Val MAE (MW)": "{:,.2f}",
                    "Test MAE (MW)": "{:,.2f}",
                    "Test RMSE (MW)": "{:,.2f}",
                    "Test MAPE (%)": "{:.3f}%",
                    "Test R²": "{:.4f}",
                    "Peak MAE (Act Hr)": "{:,.2f}",
                    "Peak MAE (Daily Max)": "{:,.2f}",
                }),
                width="stretch",
                hide_index=True,
            )

        with st.container(border=True):
            st.markdown("#### Diagnostic Analysis: Underfitting, Overfitting, Generalization & Peak Failures")
            c_d1, c_d2 = st.columns(2)
            with c_d1:
                st.markdown("""
                - **Underfitting (Ridge & LSTM):** Ridge's linear decision boundary underfits mid-horizon diurnal curvature (`9,569 MW` MAE at `h+15`). LSTM exhibits severe underprediction bias (`+3,716 MW` mean residual), indicating underfitting of the Summer 2025 level shift under its 15-epoch, 64-unit configuration.
                - **Overfitting Evidence (Val vs. Test):** Because training-set errors were not persisted in `model_comparison.json`, training-vs-validation overfitting cannot be quantified directly without re-evaluating on train. Comparing Validation (Q1 2025) vs. Test (Apr–Jun 2025), **Random Forest** shows the largest validation degradation (`9,733 MW` Val MAE vs. `5,913 MW` Test MAE), whereas **XGBoost** (`6,952 MW` Val MAE vs. `5,380 MW` Test MAE) generalizes more stably across seasons.
                - **Why Test R² Drops While Test MAE Improves:** From `eda_summary.json`, Summer 2025 Test demand has higher mean (`203.4 GW` vs. `193.4 GW` Val) but **much lower variance** (`std = 13.7 GW` vs. `22.8 GW` Val). Because $R^2 = 1 - \\text{MSE} / \\text{Var}(y)$, a smaller denominator $\\text{Var}(y)$ reduces $R^2$ even when absolute error (MAE) decreases.
                """)
            with c_d2:
                st.markdown("""
                - **Generalization Under Chronological Regime Shift:** Train (2024) averaged `192.0 GW`, whereas Test (Summer 2025) averaged `203.4 GW` (+11.5 GW). Models anchored to 2024 distributions systematically underpredict elevated summer base loads and peaks.
                - **Nonlinear Relationships:** Electricity demand depends nonlinearly on hour-of-day, weekend effects, and cooling loads. Tree ensembles (XGBoost, RF) capture lag-calendar interactions far better than Ridge, explaining the >1,100–1,700 MW MAE gap.
                - **Why Even the Best Model (XGBoost) Misses Extreme Peaks:**
                  1. **Missing Weather Telemetry:** Ambient temperature and humidity drive summer AC spikes; only calendar/lag proxies are available.
                  2. **MSE Loss Shrinkage:** Squared-error training targets the conditional expectation rather than extreme tails.
                  3. **Tree Range Bounds:** Decision-tree leaves cannot extrapolate beyond training target bounds, yielding `-5,128 MW` bias at actual peak hours (`81.6%` underprediction).
                """)

    # ------------------------------------------------------------------
    # SUBSECTION F: Technical Terminology for Viva
    # ------------------------------------------------------------------
    with tab_f:
        with st.container(border=True):
            st.markdown("#### Engineering Viva Reference: Core Forecasting & ML Concepts")
            terminology_rows = [
                ("MAE (Mean Absolute Error)", "Average absolute difference between actual and predicted demand: mean(|Actual − Predicted|).", "XGBoost achieves 5,380 MW Test MAE (~2.7% of typical ~200 GW grid load)."),
                ("RMSE (Root Mean Squared Error)", "Square root of mean squared errors; penalizes large errors (such as missed peaks) more heavily than MAE.", "XGBoost RMSE (7,478 MW) exceeds MAE (5,380 MW), indicating occasional large spike errors."),
                ("MAPE (Mean Absolute Percentage Error)", "Average percentage error relative to actual demand. Numerically stable here because grid demand stays ≥ 97,065 MW.", "XGBoost reaches 2.704% Test MAPE vs. 3.369% for Seasonal Naive 24h."),
                ("R² (Coefficient of Determination)", "Proportion of target variance explained by the model: 1 − MSE/Var(y). Sensitive to test-set variance.", "Drops from 0.8214 (Val, std 22.8 GW) to 0.7034 (Test, std 13.7 GW) due to lower summer variance."),
                ("Residual", "Signed prediction error defined here as Actual Demand − Predicted Demand.", "Positive residual (> 0) = underprediction; negative residual (< 0) = overprediction."),
                ("Forecast Bias", "Systematic directional tendency: mean(Predicted − Actual) = −mean(Residual).", "LSTM shows -3,716 MW overall bias (heavy underprediction); all 5 models have negative peak bias."),
                ("Overfitting", "Model memorizes training noise or season-specific patterns and degrades on unseen validation/test periods.", "Checked via chronological validation vs. test metrics rather than random splits."),
                ("Underfitting", "Model lacks capacity or nonlinear flexibility to capture true demand structure.", "Visible in Ridge at mid-horizons (9,569 MW MAE at h+15) and LSTM's level underprediction."),
                ("Generalization", "Ability of a model trained on 2024 data to remain accurate on unseen Q1 2025 (Val) and Summer 2025 (Test) periods.", "XGBoost generalizes best across both unseen partitions despite a +11.5 GW summer mean shift."),
                ("Hyperparameters", "Configuration choices set before training (e.g., XGBoost max_depth=6, n_estimators=150, Ridge alpha=10.0, LSTM seq_len=24).", "Control model complexity, regularization strength, and training dynamics."),
                ("Feature Engineering", "Transforming raw timestamps and telemetry into informative inputs: cyclical sin/cos encodings, demand lags, and past rolling stats.", "33 strictly historical features provide diurnal and weekly context without future inputs."),
                ("Data Leakage", "Using future information or test-set statistics during feature creation, scaling, or training.", "Prevented via chronological splits, train-only StandardScaler, and excluding future wind/solar."),
                ("Gradient Boosting", "Sequential ensemble training where each new tree fits the residual gradients left by previous trees.", "Allows XGBoost to reduce Test MAE to 5,380 MW vs. 5,913 MW for Random Forest."),
                ("Ensemble Learning", "Combining predictions from multiple base learners (bagging in Random Forest, boosting in XGBoost) to reduce variance or bias.", "Both tree ensembles outperform single linear and sequence baselines on Test MAE."),
                ("Regularization", "Penalizing model complexity (L2 weight penalty in Ridge, tree depth/subsampling in XGBoost, dropout/weight decay in LSTM).", "Prevents collinear lag weights from exploding and stabilizes predictions."),
                ("Multi-Horizon Forecasting", "Predicting a vector of 24 future hourly demands [t+1, ..., t+24] simultaneously from origin t (direct strategy).", "Avoids recursive error accumulation across 24 autoregressive steps."),
                ("Time-Series Forecasting", "Predicting future values of temporally ordered observations while respecting causal order and autocorrelation.", "Requires chronological partitioning rather than random k-fold shuffling."),
            ]
            term_df = pd.DataFrame(
                terminology_rows,
                columns=["Term", "Definition", "Relevance to This Grid Forecasting Project"],
            )
            st.dataframe(term_df, width="stretch", hide_index=True)
