"""
Unit and Integration Tests for:
1. Corrected Seasonal Naive 24h forecasting across all 24 horizons
2. Fair 1,993-origin sample alignment across all five models
3. Standardized residual, horizon-wise (1-24h), and peak-demand calculations
4. Technical Model Analysis dashboard helpers and Altair chart builders
"""

import json
import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, PROCESSED_DATA_CSV, RESULTS_DIR, COL_TIMESTAMP, COL_DEMAND
from src.evaluate import (
    calculate_metrics,
    compute_residuals,
    compute_residual_summary,
    analyze_peak_demand_comprehensive,
    analyze_peak_demand_errors,
    compute_horizon_wise_metrics,
    validate_aligned_cache,
)
from src.models_baseline import SeasonalNaiveForecaster
from dashboard.technical_analysis import (
    prepare_aligned_evaluation_bundle,
    build_common_horizon_window_chart,
    build_continuous_horizon_slice_chart,
    build_residual_distribution_charts,
    build_actual_vs_predicted_scatter,
    build_metric_comparison_chart,
    build_over_under_prediction_chart,
    build_horizon_error_line_chart,
    build_peak_comparison_chart,
)


@pytest.fixture
def aligned_artifacts():
    with open(RESULTS_DIR / "dashboard_forecast_cache.json", "r", encoding="utf-8") as f:
        cache = json.load(f)
    with open(RESULTS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        comp_json = json.load(f)
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    return cache, comp_json, comp_df


class TestSeasonalNaiveFix:
    """Verifies SeasonalNaiveForecaster uses exact Demand(t+h-24) for all h=1..24."""

    def test_all_24_horizons_on_synthetic_series_without_intermediate_lags(self):
        timestamps = pd.date_range("2025-01-01 00:00:00", periods=72, freq="h")
        demand = np.array([100000.0 + i * 250.0 for i in range(72)])
        df = pd.DataFrame({
            COL_TIMESTAMP: timestamps,
            COL_DEMAND: demand,
            # Intentionally provide only the sparse lag columns from features.py
            "demand_lag_0h": pd.Series(demand).shift(0),
            "demand_lag_1h": pd.Series(demand).shift(1),
            "demand_lag_2h": pd.Series(demand).shift(2),
            "demand_lag_3h": pd.Series(demand).shift(3),
            "demand_lag_23h": pd.Series(demand).shift(23),
            "demand_lag_24h": pd.Series(demand).shift(24),
        })
        mask = df[COL_TIMESTAMP] >= pd.Timestamp("2025-01-02 00:00:00")

        forecaster = SeasonalNaiveForecaster(lag_period=24)
        preds = forecaster.predict(df, mask)
        assert preds.shape == (48, 24)

        # Origin row idx=24 (2025-01-02 00:00): h=1..24 should equal demand[1..24]
        expected_first_row = np.array([demand[24 + h - 24] for h in range(1, 25)])
        np.testing.assert_allclose(preds[0], expected_first_row)
        # Ensure h=2..20 are strictly distinct and NOT substituted with demand_lag_0h (demand[24])
        assert len(np.unique(preds[0])) == 24

    def test_refuses_to_substitute_lag_0_when_history_missing(self):
        timestamps = pd.date_range("2025-01-01 00:00:00", periods=10, freq="h")
        df = pd.DataFrame({
            COL_TIMESTAMP: timestamps,
            COL_DEMAND: np.arange(10, dtype=float) + 100000.0,
            "demand_lag_0h": np.arange(10, dtype=float) + 100000.0,
        })
        mask = pd.Series([True] * 10)
        forecaster = SeasonalNaiveForecaster(lag_period=24)
        with pytest.raises(ValueError, match="refusing to substitute demand_lag_0h"):
            forecaster.predict(df, mask)

    def test_cached_seasonal_naive_matches_historical_demand(self, aligned_artifacts):
        cache, _, _ = aligned_artifacts
        df_clean = pd.read_csv(PROCESSED_DATA_CSV)
        df_clean[COL_TIMESTAMP] = pd.to_datetime(df_clean[COL_TIMESTAMP])
        demand_map = df_clean.set_index(COL_TIMESTAMP)[COL_DEMAND]

        ts_aligned = pd.to_datetime(cache["timestamps"])
        naive_preds = np.array(cache["predictions"]["Seasonal_Naive_24h"])
        assert naive_preds.shape == (1993, 24)

        # Verify sampled origins across start, middle, and end
        for idx in [0, 500, 1000, 1500, 1992]:
            origin = ts_aligned[idx]
            expected = np.array([demand_map.loc[origin + pd.Timedelta(hours=h - 24)] for h in range(1, 25)])
            np.testing.assert_allclose(naive_preds[idx], expected, atol=0.02)


class TestModelAlignmentAndMetrics:
    """Verifies fair 1,993-origin alignment across all five models and recalculated CSV/JSON."""

    def test_all_five_models_aligned_to_1993_test_origins(self, aligned_artifacts):
        cache, comp_json, comp_df = aligned_artifacts
        summary = validate_aligned_cache(cache)
        assert summary["is_aligned"] is True
        assert summary["n_origins"] == 1993
        assert summary["horizon_hours"] == 24

        for model_name in summary["models"]:
            assert summary["shapes"][model_name] == (1993, 24)
            assert comp_json[model_name]["eval_offset"] == 23
            assert comp_json[model_name]["test_samples"] == 1993
            assert comp_json[model_name]["val_samples"] == 2137

        # Recomputed metrics from aligned cache must match model_comparison.csv
        y_true = np.array(cache["y_test"])
        for _, row in comp_df.iterrows():
            m_name = row["Model"]
            recomputed = calculate_metrics(y_true, np.array(cache["predictions"][m_name]))
            assert pytest.approx(row["Test_MAE_MW"], abs=0.05) == recomputed["MAE_MW"]
            assert pytest.approx(row["Test_RMSE_MW"], abs=0.05) == recomputed["RMSE_MW"]
            assert pytest.approx(row["Test_MAPE_%"], abs=0.002) == recomputed["MAPE_percent"]
            assert pytest.approx(row["Test_R2"], abs=0.0002) == recomputed["R2_score"]

    def test_validate_aligned_cache_rejects_mismatched_shapes(self):
        bad_cache = {
            "models": ["Seasonal_Naive_24h", "Ridge_Linear_Regression", "Random_Forest", "XGBoost", "LSTM"],
            "timestamps": ["2025-04-01T23:00:00"] * 10,
            "y_test": [[100000.0] * 24 for _ in range(10)],
            "predictions": {
                "Seasonal_Naive_24h": [[100000.0] * 24 for _ in range(10)],
                "Ridge_Linear_Regression": [[100000.0] * 24 for _ in range(10)],
                "Random_Forest": [[100000.0] * 24 for _ in range(10)],
                "XGBoost": [[100000.0] * 24 for _ in range(10)],
                "LSTM": [[100000.0] * 24 for _ in range(8)],
            },
        }
        with pytest.raises(ValueError, match="prediction shape"):
            validate_aligned_cache(bad_cache)


class TestEvaluationHelpers:
    """Verifies residual, horizon-wise, and standardized peak error calculations."""

    def test_residual_sign_convention_and_summary(self):
        y_true = np.array([[110.0, 90.0, 100.0]])
        y_pred = np.array([[100.0, 105.0, 100.0]])
        res = compute_residuals(y_true, y_pred)
        np.testing.assert_allclose(res, [[10.0, -15.0, 0.0]])

        summary = compute_residual_summary(y_true, y_pred)
        assert summary["Mean_Residual_MW"] == pytest.approx(-5.0 / 3.0, abs=0.01)
        assert summary["Forecast_Bias_MW"] == pytest.approx(5.0 / 3.0, abs=0.01)
        assert summary["Underprediction_Pct"] == pytest.approx(33.33, abs=0.05)
        assert summary["Overprediction_Pct"] == pytest.approx(33.33, abs=0.05)
        assert summary["Mean_Underprediction_MW"] == 10.0
        assert summary["Mean_Overprediction_MW"] == 15.0

    def test_horizon_wise_metrics_per_step(self):
        rng = np.random.default_rng(7)
        y_true = 180000.0 + rng.normal(0, 5000.0, size=(40, 24))
        # Inject exact known error at horizon h=1 (idx 0) and h=24 (idx 23)
        y_pred = y_true.copy()
        y_pred[:, 0] -= 1000.0   # Actual - Pred = +1000
        y_pred[:, 23] += 2500.0  # Actual - Pred = -2500

        h_df = compute_horizon_wise_metrics(y_true, y_pred)
        assert len(h_df) == 24
        assert list(h_df["Horizon_Hour"]) == list(range(1, 25))
        assert h_df.loc[h_df["Horizon_Hour"] == 1, "MAE_MW"].iloc[0] == 1000.0
        assert h_df.loc[h_df["Horizon_Hour"] == 1, "Mean_Residual_MW"].iloc[0] == 1000.0
        assert h_df.loc[h_df["Horizon_Hour"] == 24, "MAE_MW"].iloc[0] == 2500.0
        assert h_df.loc[h_df["Horizon_Hour"] == 24, "Mean_Residual_MW"].iloc[0] == -2500.0

    def test_standardized_peak_metrics_distinguish_methods_a_and_b(self):
        y_true = np.full((1, 24), 1000.0)
        y_true[0, 10] = 2000.0  # Actual peak = 2000 at hour index 10

        y_pred = np.full((1, 24), 1000.0)
        y_pred[0, 10] = 1600.0  # Prediction at actual peak hour = 1600 (error = 400)
        y_pred[0, 13] = 1900.0  # Daily max prediction = 1900 at hour index 13 (error = 100, timing diff = 3h)

        comp = analyze_peak_demand_comprehensive(y_true, y_pred)
        assert comp["Actual_Hour_Peak_MAE_MW"] == 400.0
        assert comp["Actual_Hour_Peak_Bias_MW"] == -400.0
        assert comp["Daily_Max_MAE_MW"] == 100.0
        assert comp["Daily_Max_Bias_MW"] == -100.0
        assert comp["Peak_Timing_MAE_Hours"] == 3.0

        legacy = analyze_peak_demand_errors(y_true, y_pred)
        assert legacy["Peak_Demand_MAE_MW"] == comp["Actual_Hour_Peak_MAE_MW"]
        assert legacy["Peak_Demand_Bias_MW"] == comp["Actual_Hour_Peak_Bias_MW"]


class TestDashboardTechnicalAnalysisHelpers:
    """Verifies dashboard bundle preparation and Altair chart generation."""

    def test_bundle_and_all_charts_render_cleanly(self, aligned_artifacts):
        cache, comp_json, _ = aligned_artifacts
        bundle = prepare_aligned_evaluation_bundle(cache, comp_json)

        metrics_df = bundle["metrics_df"]
        horizon_df = bundle["horizon_df"]
        assert len(metrics_df) == 5
        assert len(horizon_df) == 120

        y_true = bundle["y_true"]
        predictions = bundle["predictions"]
        timestamps = bundle["timestamps"]

        c1 = build_common_horizon_window_chart(
            y_true[0],
            {m: predictions[m][0] for m in bundle["alignment"]["models"]},
            timestamps[0],
        )
        c2 = build_continuous_horizon_slice_chart(timestamps, y_true, predictions, horizon_h=1, start_idx=0, window_hours=72)
        c3, c4 = build_residual_distribution_charts(y_true, predictions, "XGBoost")
        c5 = build_actual_vs_predicted_scatter(y_true, predictions, "XGBoost")
        c6 = build_metric_comparison_chart(metrics_df, "Test_MAE_MW", "MAE", "MAE (MW)")
        c7 = build_over_under_prediction_chart(metrics_df)
        c8 = build_horizon_error_line_chart(horizon_df, "MAE_MW", "MAE (MW)")
        c9 = build_peak_comparison_chart(metrics_df)

        for chart in [c1, c2, c3, c4, c5, c6, c7, c8, c9]:
            spec = chart.to_dict()
            assert isinstance(spec, dict)
            assert "$schema" in spec

    def test_streamlit_all_six_tabs_render_without_exception(self):
        from streamlit.testing.v1 import AppTest

        app_path = PROJECT_ROOT / "dashboard" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=20).run()
        assert not at.exception
        options = at.radio[0].options
        assert len(options) == 6
        assert "🔬 Technical Model Analysis" in options

        for option in options:
            at.radio[0].set_value(option).run()
            assert not at.exception, f"Dashboard raised exception on tab '{option}': {at.exception}"
