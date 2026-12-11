"""
Comprehensive Model Comparison and Evaluation Runner for Smart Grid Power Demand Forecasting.

Benchmarks:
1. Seasonal Naive 24h
2. Ridge Linear Regression
3. Random Forest Regressor
4. XGBoost Regressor
5. LSTM Neural Network

Outputs:
- results/model_comparison.csv
- results/model_comparison.json
- results/figures/05_model_actual_vs_predicted.png
- results/figures/06_model_error_distributions.png
- results/figures/07_forecast_next_24_hours.png
- results/figures/08_peak_demand_analysis.png
"""

from typing import Dict, Any, Tuple
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import RESULTS_DIR, FIGURES_DIR, MODELS_DIR, FORECAST_HORIZON_HOURS, COL_TIMESTAMP
from src.features import create_forecasting_dataset, split_chronological_data
from src.models_baseline import SeasonalNaiveForecaster, train_evaluate_baselines_and_ml
from src.models_lstm import LSTM24hForecaster, TimeSeriesSequenceDataset, train_lstm_model
from src.evaluate import calculate_metrics, analyze_peak_demand_errors


MODEL_ORDER = [
    "Seasonal_Naive_24h",
    "Ridge_Linear_Regression",
    "Random_Forest",
    "XGBoost",
    "LSTM",
]


def _predict_all_models_aligned(
    splits: Dict[str, Any],
    df_feat: pd.DataFrame,
    seq_len: int = 24,
) -> Dict[str, Any]:
    """
    Loads saved trained model artifacts and evaluates all five models on the exact
    same aligned validation (N=2,137) and test (N=1,993) forecast origins.
    """
    eval_offset = seq_len - 1
    val_mask = (df_feat[COL_TIMESTAMP] > splits["timestamps_train"][-1]) & (
        df_feat[COL_TIMESTAMP] <= splits["timestamps_val"][-1]
    )
    test_mask = df_feat[COL_TIMESTAMP] > splits["timestamps_val"][-1]

    X_val_aligned = splits["X_val"][eval_offset:]
    y_val_aligned = splits["y_val"][eval_offset:]
    X_test_aligned = splits["X_test"][eval_offset:]
    y_test_aligned = splits["y_test"][eval_offset:]
    ts_val_aligned = splits["timestamps_val"][eval_offset:]
    ts_test_aligned = splits["timestamps_test"][eval_offset:]

    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}

    # 1. Corrected Seasonal Naive 24h Baseline (aligned to same origins)
    naive24 = SeasonalNaiveForecaster(lag_period=24)
    val_preds["Seasonal_Naive_24h"] = naive24.predict(df_feat, val_mask)[eval_offset:]
    test_preds["Seasonal_Naive_24h"] = naive24.predict(df_feat, test_mask)[eval_offset:]

    # 2-4. Saved classical ML models
    artifact_map = {
        "Ridge_Linear_Regression": MODELS_DIR / "ridge_regression.joblib",
        "Random_Forest": MODELS_DIR / "random_forest.joblib",
        "XGBoost": MODELS_DIR / "xgboost.joblib",
    }
    for model_name, model_path in artifact_map.items():
        model = joblib.load(model_path)
        val_preds[model_name] = model.predict(X_val_aligned)
        test_preds[model_name] = model.predict(X_test_aligned)

    # 5. Saved PyTorch LSTM Forecaster
    device = torch.device("cpu")
    target_scaler = StandardScaler()
    target_scaler.fit(splits["y_train"])
    y_val_scaled = target_scaler.transform(splits["y_val"])
    y_test_scaled = target_scaler.transform(splits["y_test"])

    val_loader = DataLoader(
        TimeSeriesSequenceDataset(splits["X_val"], y_val_scaled, seq_len=seq_len),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        TimeSeriesSequenceDataset(splits["X_test"], y_test_scaled, seq_len=seq_len),
        batch_size=64,
        shuffle=False,
    )

    lstm_model = LSTM24hForecaster(
        input_dim=splits["X_train"].shape[1],
        hidden_dim=64,
        num_layers=2,
        horizon=FORECAST_HORIZON_HOURS,
    ).to(device)
    lstm_model.load_state_dict(
        torch.load(MODELS_DIR / "lstm_demand_forecaster.pt", map_location=device)
    )
    lstm_model.eval()

    def _predict_lstm(loader: DataLoader) -> np.ndarray:
        preds_scaled = []
        with torch.no_grad():
            for x_batch, _ in loader:
                preds_scaled.append(lstm_model(x_batch.to(device)).cpu().numpy())
        return target_scaler.inverse_transform(np.vstack(preds_scaled))

    val_preds["LSTM"] = _predict_lstm(val_loader)
    test_preds["LSTM"] = _predict_lstm(test_loader)

    return {
        "eval_offset": eval_offset,
        "y_val_aligned": y_val_aligned,
        "y_test_aligned": y_test_aligned,
        "ts_val_aligned": ts_val_aligned,
        "ts_test_aligned": ts_test_aligned,
        "val_preds": val_preds,
        "test_preds": test_preds,
    }


def _export_aligned_results(aligned_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Computes fair aligned metrics, exports CSV/JSON/cache, and regenerates figures."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    eval_offset = aligned_bundle["eval_offset"]
    y_val_aligned = aligned_bundle["y_val_aligned"]
    y_test_aligned = aligned_bundle["y_test_aligned"]
    ts_val_aligned = aligned_bundle["ts_val_aligned"]
    ts_test_aligned = aligned_bundle["ts_test_aligned"]
    val_preds = aligned_bundle["val_preds"]
    test_preds = aligned_bundle["test_preds"]

    results_dict: Dict[str, Any] = {}
    table_rows = []
    for model_name in MODEL_ORDER:
        val_m = calculate_metrics(y_val_aligned, val_preds[model_name])
        val_p = analyze_peak_demand_errors(y_val_aligned, val_preds[model_name])
        test_m = calculate_metrics(y_test_aligned, test_preds[model_name])
        test_p = analyze_peak_demand_errors(y_test_aligned, test_preds[model_name])

        results_dict[model_name] = {
            "val_metrics": val_m,
            "val_peak": val_p,
            "test_metrics": test_m,
            "test_peak": test_p,
            "eval_offset": int(eval_offset),
            "val_samples": int(len(y_val_aligned)),
            "test_samples": int(len(y_test_aligned)),
            "val_start": str(ts_val_aligned[0]),
            "val_end": str(ts_val_aligned[-1]),
            "test_start": str(ts_test_aligned[0]),
            "test_end": str(ts_test_aligned[-1]),
        }

        table_rows.append({
            "Model": model_name,
            "Val_MAE_MW": val_m["MAE_MW"],
            "Val_RMSE_MW": val_m["RMSE_MW"],
            "Val_MAPE_%": val_m["MAPE_percent"],
            "Val_R2": val_m["R2_score"],
            "Test_MAE_MW": test_m["MAE_MW"],
            "Test_RMSE_MW": test_m["RMSE_MW"],
            "Test_MAPE_%": test_m["MAPE_percent"],
            "Test_R2": test_m["R2_score"],
            "Test_Peak_MAE_MW": test_p["Peak_Demand_MAE_MW"],
            "Test_Peak_Bias_MW": test_p["Peak_Demand_Bias_MW"],
            "Test_Peak_Timing_MAE_h": test_p["Peak_Timing_MAE_Hours"],
        })

    comparison_df = pd.DataFrame(table_rows).sort_values("Test_MAE_MW").reset_index(drop=True)

    csv_path = RESULTS_DIR / "model_comparison.csv"
    json_path = RESULTS_DIR / "model_comparison.json"
    comparison_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=4)
    print(f"Aligned comparison saved to:\n  {csv_path}\n  {json_path}")

    print("\nGenerating Evaluation Figures (Aligned Common Test Origins)...")
    sns.set_theme(style="whitegrid", font_scale=1.1)

    # 1. Actual vs Predicted (Sample 7 days / 168 hours from aligned test set)
    sample_window = 168
    sample_start = 100
    sample_end = sample_start + sample_window

    plt.figure(figsize=(15, 6))
    actual_sample = y_test_aligned[sample_start:sample_end, 0] / 1000.0
    plt.plot(range(sample_window), actual_sample, label="Actual Demand", color="black", lw=2.5)

    colors = {
        "Seasonal_Naive_24h": "#7f7f7f",
        "Ridge_Linear_Regression": "#2ca02c",
        "Random_Forest": "#ff7f0e",
        "XGBoost": "#d62728",
        "LSTM": "#9467bd",
    }
    for name in MODEL_ORDER:
        pred_sample = test_preds[name][sample_start:sample_end, 0] / 1000.0
        plt.plot(
            range(sample_window),
            pred_sample,
            label=name.replace("_", " "),
            color=colors.get(name, "blue"),
            lw=1.5,
            alpha=0.85,
        )

    plt.title(
        f"Actual vs. Predicted Grid Demand (1-Hour Ahead, 7-Day Aligned Test Window, N={len(y_test_aligned)})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Aligned Test Hour Index", fontsize=12)
    plt.ylabel("Demand (GW)", fontsize=12)
    plt.legend(loc="lower left", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_model_actual_vs_predicted.png", dpi=300)
    plt.close()

    # 2. Error Distributions Boxplot (Residual = Actual - Predicted)
    plt.figure(figsize=(12, 6))
    error_data = []
    for name in MODEL_ORDER:
        residuals = (y_test_aligned - test_preds[name]).ravel() / 1000.0
        for err in residuals[::20]:
            error_data.append({"Model": name.replace("_", " "), "Residual_GW": err})
    err_df = pd.DataFrame(error_data)

    sns.boxplot(data=err_df, x="Model", y="Residual_GW", hue="Model", palette="Set2", legend=False)
    plt.axhline(0, color="red", linestyle="--", lw=1.5)
    plt.title(
        f"Residual Distributions Across All 24 Horizons (Aligned Test Set, N={len(y_test_aligned)})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Forecasting Model", fontsize=12)
    plt.ylabel("Residual (GW: Actual - Predicted)", fontsize=12)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_model_error_distributions.png", dpi=300)
    plt.close()

    # 3. Next 24 Hours Detailed Forecast Profile (Single origin snapshot)
    plt.figure(figsize=(12, 6))
    origin_idx = 200
    actual_24h = y_test_aligned[origin_idx, :] / 1000.0
    plt.plot(range(1, 25), actual_24h, marker="o", color="black", lw=2.5, label="Actual Ground Truth")

    for name in MODEL_ORDER:
        pred_24h = test_preds[name][origin_idx, :] / 1000.0
        plt.plot(
            range(1, 25),
            pred_24h,
            marker="s",
            label=name.replace("_", " "),
            color=colors.get(name, "blue"),
            lw=1.8,
            alpha=0.85,
        )

    plt.title(
        f"24-Hour Forward Demand Forecast Snapshot (Aligned Origin {ts_test_aligned[origin_idx]})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Forecast Horizon Hour (t + 1 through t + 24)", fontsize=12)
    plt.ylabel("Demand (GW)", fontsize=12)
    plt.xticks(range(1, 25))
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_forecast_next_24_hours.png", dpi=300)
    plt.close()

    # 4. Peak Demand Analysis
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    models_clean = [m.replace("_", " ") for m in comparison_df["Model"]]
    axes[0].bar(models_clean, comparison_df["Test_Peak_MAE_MW"] / 1000.0, color="#3498db")
    axes[0].set_title(f"Peak Demand MAE at Actual Peak Hour (GW, N={len(y_test_aligned)})", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Peak MAE (GW)", fontsize=11)
    axes[0].tick_params(axis="x", rotation=25)

    best_pred = test_preds["XGBoost"]
    true_peaks = np.max(y_test_aligned, axis=1) / 1000.0
    pred_peaks = np.max(best_pred, axis=1) / 1000.0

    axes[1].scatter(true_peaks, pred_peaks, alpha=0.35, color="#e74c3c", edgecolors="none")
    diag_line = np.linspace(true_peaks.min(), true_peaks.max(), 100)
    axes[1].plot(diag_line, diag_line, color="black", linestyle="--", lw=1.5, label="Perfect Forecast")
    axes[1].set_title(f"Actual vs. Predicted Daily Max Demand (XGBoost, N={len(y_test_aligned)})", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Actual Daily Max Demand (GW)", fontsize=11)
    axes[1].set_ylabel("Predicted Daily Max Demand (GW)", fontsize=11)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_peak_demand_analysis.png", dpi=300)
    plt.close()
    print("All figures successfully saved in results/figures/.")

    dashboard_data = {
        "models": list(MODEL_ORDER),
        "timestamps": [str(ts) for ts in ts_test_aligned],
        "y_test": np.round(y_test_aligned, 2).tolist(),
        "predictions": {k: np.round(test_preds[k], 2).tolist() for k in MODEL_ORDER},
        "metadata": {
            "eval_offset": int(eval_offset),
            "test_samples": int(len(y_test_aligned)),
            "val_samples": int(len(y_val_aligned)),
            "horizon_hours": int(FORECAST_HORIZON_HOURS),
            "test_start": str(ts_test_aligned[0]),
            "test_end": str(ts_test_aligned[-1]),
            "val_start": str(ts_val_aligned[0]),
            "val_end": str(ts_val_aligned[-1]),
        },
    }
    dash_cache = RESULTS_DIR / "dashboard_forecast_cache.json"
    with open(dash_cache, "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f)
    print(f"Dashboard cache saved to: {dash_cache}")

    return comparison_df


def regenerate_aligned_outputs(seq_len: int = 24) -> pd.DataFrame:
    """
    Regenerates aligned evaluation tables, forecast cache, and figures from saved
    model artifacts without retraining ML or LSTM models.
    """
    print("Preparing features and chronological splits...")
    df_feat, feats, targets = create_forecasting_dataset(save_features=False)
    splits = split_chronological_data(df_feat, feats, targets)
    aligned_bundle = _predict_all_models_aligned(splits, df_feat, seq_len=seq_len)
    return _export_aligned_results(aligned_bundle)


def run_full_model_comparison() -> pd.DataFrame:
    """Executes training, aligned evaluation, comparison, and visual reporting for all models."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1: Preparing Features and Chronological Splits...")
    df_feat, feats, targets = create_forecasting_dataset()
    splits = split_chronological_data(df_feat, feats, targets)

    print("\nStep 2: Training & Evaluating Baselines, Ridge, Random Forest, and XGBoost...")
    train_evaluate_baselines_and_ml(splits, df_feat, save_models=True)

    print("\nStep 3: Training & Evaluating Deep Learning LSTM Model...")
    lstm_results, _ = train_lstm_model(splits, epochs=15, save_model=True)
    seq_len = int(lstm_results["LSTM"]["eval_offset"]) + 1

    print("\nStep 4: Aligning All Models to Common Origins & Compiling Metrics...")
    aligned_bundle = _predict_all_models_aligned(splits, df_feat, seq_len=seq_len)
    return _export_aligned_results(aligned_bundle)


if __name__ == "__main__":
    df_comp = run_full_model_comparison()
    print("\n" + "=" * 80)
    print("FINAL ALIGNED BENCHMARK COMPARISON TABLE (TEST SET, N=1993)")
    print("=" * 80)
    print(df_comp.to_string(index=False))
