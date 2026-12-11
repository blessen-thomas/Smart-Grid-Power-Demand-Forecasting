"""
Evaluation metrics and utility module for 24-Hour Smart Grid Demand Forecasting.

Implements fair, common metrics:
- MAE (Mean Absolute Error, MW)
- RMSE (Root Mean Squared Error, MW)
- MAPE (Mean Absolute Percentage Error, %) with documented limitations
- R2 (Coefficient of Determination)
- Peak Demand Analysis (Peak Hour MAE, Peak Under/Over-prediction)
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes global evaluation metrics across all 24 horizons.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth demand values (shape: [N, 24] or [N*24]).
    y_pred : np.ndarray
        Predicted demand values (shape: [N, 24] or [N*24]).

    Returns
    -------
    Dict[str, float]
        Dictionary with MAE, RMSE, MAPE, and R2.
    """
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))

    # MAPE: Handled carefully. Since grid demand is strictly >= 97,000 MW,
    # division by zero is not an issue, but percentage error is computed reliably.
    epsilon = 1e-8
    mape = float(np.mean(np.abs((y_t - y_p) / (y_t + epsilon))) * 100.0)

    r2 = float(r2_score(y_t, y_p))

    return {
        "MAE_MW": round(mae, 2),
        "RMSE_MW": round(rmse, 2),
        "MAPE_percent": round(mape, 3),
        "R2_score": round(r2, 4),
    }


def compute_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Computes residuals defined consistently as:
        Residual = Actual Demand - Predicted Demand
    Positive residual indicates underprediction; negative residual indicates overprediction.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch between y_true {y_t.shape} and y_pred {y_p.shape}.")
    return y_t - y_p


def compute_residual_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes distribution and bias statistics for residuals (Actual - Predicted)."""
    residuals = compute_residuals(y_true, y_pred).ravel()
    under_mask = residuals > 0
    over_mask = residuals < 0
    exact_mask = residuals == 0

    mean_res = float(np.mean(residuals))
    mean_under = float(np.mean(residuals[under_mask])) if np.any(under_mask) else 0.0
    mean_over_mag = float(np.mean(-residuals[over_mask])) if np.any(over_mask) else 0.0

    return {
        "Mean_Residual_MW": round(mean_res, 2),
        "Forecast_Bias_MW": round(-mean_res, 2),
        "Median_Residual_MW": round(float(np.median(residuals)), 2),
        "Std_Residual_MW": round(float(np.std(residuals)), 2),
        "P05_Residual_MW": round(float(np.percentile(residuals, 5)), 2),
        "P25_Residual_MW": round(float(np.percentile(residuals, 25)), 2),
        "P75_Residual_MW": round(float(np.percentile(residuals, 75)), 2),
        "P95_Residual_MW": round(float(np.percentile(residuals, 95)), 2),
        "Underprediction_Pct": round(float(np.mean(under_mask) * 100.0), 2),
        "Overprediction_Pct": round(float(np.mean(over_mask) * 100.0), 2),
        "Exact_Pct": round(float(np.mean(exact_mask) * 100.0), 2),
        "Mean_Underprediction_MW": round(mean_under, 2),
        "Mean_Overprediction_MW": round(mean_over_mag, 2),
    }


def _extract_2d_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_true_2d = np.asarray(y_true, dtype=float)
    y_pred_2d = np.asarray(y_pred, dtype=float)
    if y_true_2d.ndim == 1:
        y_true_2d = y_true_2d.reshape(-1, 24)
        y_pred_2d = y_pred_2d.reshape(-1, 24)
    if y_true_2d.shape != y_pred_2d.shape:
        raise ValueError(f"Shape mismatch between y_true {y_true_2d.shape} and y_pred {y_pred_2d.shape}.")
    return y_true_2d, y_pred_2d


def analyze_peak_demand_comprehensive(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Standardized peak-demand error analysis distinguishing:
    A. Peak error at actual peak hour (comparing prediction at argmax(y_true) vs max(y_true)).
    B. Daily maximum demand error (comparing max(y_pred) vs max(y_true) across the 24h window).
    """
    y_true_2d, y_pred_2d = _extract_2d_arrays(y_true, y_pred)

    true_daily_peaks = np.max(y_true_2d, axis=1)
    true_peak_indices = np.argmax(y_true_2d, axis=1)
    pred_at_true_peaks = y_pred_2d[np.arange(len(true_daily_peaks)), true_peak_indices]

    pred_daily_peaks = np.max(y_pred_2d, axis=1)
    pred_peak_indices = np.argmax(y_pred_2d, axis=1)

    res_at_actual_hour = true_daily_peaks - pred_at_true_peaks
    res_daily_max = true_daily_peaks - pred_daily_peaks

    return {
        "Actual_Hour_Peak_MAE_MW": round(float(np.mean(np.abs(res_at_actual_hour))), 2),
        "Actual_Hour_Peak_Bias_MW": round(float(np.mean(-res_at_actual_hour)), 2),
        "Actual_Hour_Peak_Mean_Residual_MW": round(float(np.mean(res_at_actual_hour)), 2),
        "Actual_Hour_Underprediction_Pct": round(float(np.mean(res_at_actual_hour > 0) * 100.0), 2),
        "Actual_Hour_Overprediction_Pct": round(float(np.mean(res_at_actual_hour < 0) * 100.0), 2),
        "Daily_Max_MAE_MW": round(float(np.mean(np.abs(res_daily_max))), 2),
        "Daily_Max_Bias_MW": round(float(np.mean(-res_daily_max)), 2),
        "Daily_Max_Mean_Residual_MW": round(float(np.mean(res_daily_max)), 2),
        "Daily_Max_Underprediction_Pct": round(float(np.mean(res_daily_max > 0) * 100.0), 2),
        "Daily_Max_Overprediction_Pct": round(float(np.mean(res_daily_max < 0) * 100.0), 2),
        "Peak_Timing_MAE_Hours": round(float(np.mean(np.abs(true_peak_indices - pred_peak_indices))), 2),
        "Peak_Timing_Exact_Match_Pct": round(float(np.mean(true_peak_indices == pred_peak_indices) * 100.0), 2),
    }


def analyze_peak_demand_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluates forecasting accuracy specifically during daily peak demand periods.
    For each 24-hour window, compares prediction at the actual peak hour against actual peak demand.
    """
    comp = analyze_peak_demand_comprehensive(y_true, y_pred)
    return {
        "Peak_Demand_MAE_MW": comp["Actual_Hour_Peak_MAE_MW"],
        "Peak_Demand_Bias_MW": comp["Actual_Hour_Peak_Bias_MW"],
        "Peak_Timing_MAE_Hours": comp["Peak_Timing_MAE_Hours"],
    }


def compute_horizon_wise_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Computes MAE, RMSE, MAPE, R2, and residual bias for each horizon step h=1..24."""
    y_true_2d, y_pred_2d = _extract_2d_arrays(y_true, y_pred)

    rows = []
    for h in range(y_true_2d.shape[1]):
        step_true = y_true_2d[:, h]
        step_pred = y_pred_2d[:, h]
        step_res = step_true - step_pred
        metrics = calculate_metrics(step_true, step_pred)
        mean_res = float(np.mean(step_res))
        metrics["Horizon_Hour"] = h + 1
        metrics["Mean_Residual_MW"] = round(mean_res, 2)
        metrics["Forecast_Bias_MW"] = round(-mean_res, 2)
        metrics["Underprediction_Pct"] = round(float(np.mean(step_res > 0) * 100.0), 2)
        metrics["Overprediction_Pct"] = round(float(np.mean(step_res < 0) * 100.0), 2)
        rows.append(metrics)

    return pd.DataFrame(rows)


def validate_aligned_cache(
    cache_data: Dict[str, Any],
    expected_models: Tuple[str, ...] = (
        "Seasonal_Naive_24h",
        "Ridge_Linear_Regression",
        "Random_Forest",
        "XGBoost",
        "LSTM",
    ),
) -> Dict[str, Any]:
    """
    Verifies that all models in the forecast cache share identical timestamps,
    identical 24-hour actual demand arrays, and matching (N, 24) prediction shapes.
    """
    if not isinstance(cache_data, dict):
        raise ValueError("Forecast cache must be a dictionary.")

    timestamps = cache_data.get("timestamps", [])
    y_test = np.asarray(cache_data.get("y_test", []), dtype=float)
    predictions = cache_data.get("predictions", {})
    models = cache_data.get("models", list(predictions.keys()))

    if y_test.ndim != 2 or y_test.shape[1] != 24:
        raise ValueError(f"Expected y_test shape (N, 24), got {y_test.shape}.")

    n_origins = y_test.shape[0]
    if len(timestamps) != n_origins:
        raise ValueError(
            f"Timestamp count ({len(timestamps)}) does not match y_test origins ({n_origins})."
        )

    missing_models = [m for m in expected_models if m not in predictions]
    if missing_models:
        raise ValueError(f"Missing models in forecast cache: {missing_models}")

    shapes: Dict[str, Tuple[int, ...]] = {}
    for model_name in models:
        arr = np.asarray(predictions[model_name], dtype=float)
        if arr.shape != (n_origins, 24):
            raise ValueError(
                f"Model '{model_name}' prediction shape {arr.shape} != expected {(n_origins, 24)}."
            )
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"Model '{model_name}' contains NaN or Inf predictions.")
        shapes[model_name] = arr.shape

    return {
        "n_origins": int(n_origins),
        "horizon_hours": 24,
        "start_timestamp": str(timestamps[0]) if n_origins > 0 else "",
        "end_timestamp": str(timestamps[-1]) if n_origins > 0 else "",
        "models": list(models),
        "shapes": shapes,
        "is_aligned": True,
    }

