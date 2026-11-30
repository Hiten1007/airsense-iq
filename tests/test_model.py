import os
import pytest
import pandas as pd
from src.predict import (
    categorize_pm2_5,
    pm25_to_aqi,
    calculate_overall_aqi,
    load_champion_model,
    predict_from_dataframe
)
from src.evaluate import evaluate_model
from src.models import ResidualPM25Model


def test_categorize_pm2_5():
    assert categorize_pm2_5(15.0) == "Good"
    assert categorize_pm2_5(45.0) == "Satisfactory"
    assert categorize_pm2_5(75.0) == "Moderate"
    assert categorize_pm2_5(110.0) == "Poor"
    assert categorize_pm2_5(200.0) == "Very Poor"
    assert categorize_pm2_5(350.0) == "Severe"


def test_pm25_to_aqi():
    assert pm25_to_aqi(0.0) == 0
    assert pm25_to_aqi(30.0) == 50
    assert pm25_to_aqi(60.0) == 100
    assert pm25_to_aqi(90.0) == 200
    assert pm25_to_aqi(120.0) == 300
    assert pm25_to_aqi(250.0) == 400
    assert pm25_to_aqi(380.0) == 500
    # Truncation test: 112.67 truncated to 112.6 -> 275
    assert pm25_to_aqi(112.67) == 275


def test_calculate_overall_aqi():
    pollutants = {
        "pm2_5": 112.0,
        "pm10": 80.0,
        "nitrogen_dioxide": 30.0,
        "ozone": 45.0,
        "carbon_monoxide": 600.0
    }
    res = calculate_overall_aqi(pollutants)
    assert res["overall_aqi"] == 274
    assert res["dominant_pollutant"] == "PM2.5"
    assert "PM2.5" in res["sub_indices"]
    assert "PM10" in res["sub_indices"]


def test_champion_model_loading():
    if os.path.exists("models/champion/model.joblib"):
        model, feature_names, config = load_champion_model()
        assert model is not None
        assert len(feature_names) > 0
        assert "city" in config


def test_evaluate_model_metrics():
    test_data_path = "data/processed/test_holdout.csv"
    champion_path = "models/champion/model.joblib"

    if os.path.exists(test_data_path) and os.path.exists(champion_path):
        test_df = pd.read_csv(test_data_path)
        metrics = evaluate_model(champion_path, test_df)

        assert "r2" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics
        assert metrics["r2"] > 0.5  # Basic sanity floor
        assert metrics["rmse"] < 100.0


def test_residual_pm25_model_non_negative():
    df = pd.DataFrame({
        "pm2_5_lag_1": [50.0, 60.0, 70.0, 80.0, 90.0] * 10,
        "pm10": [80.0, 95.0, 110.0, 125.0, 140.0] * 10,
    })
    y = pd.Series([52.0, 63.0, 72.0, 81.0, 93.0] * 10)
    m = ResidualPM25Model(model_params={"n_estimators": 10, "random_state": 42, "verbose": -1})
    m.fit(df, y)
    preds = m.predict(df)
    assert len(preds) == len(df)
    assert (preds >= 0.0).all()


def test_predict_from_dataframe_multipollutant_and_rolling():
    if not os.path.exists("models/champion/model.joblib"):
        pytest.skip("Champion model not present")
    dates = pd.date_range("2026-01-01 00:00:00", periods=48, freq="h")
    df = pd.DataFrame({
        "time": dates,
        "pm2_5": [40.0 + (i % 10) for i in range(48)],
        "pm10": [90.0 + (i % 15) for i in range(48)],
        "nitrogen_dioxide": [25.0] * 48,
        "sulphur_dioxide": [10.0] * 48,
        "ozone": [180.0] * 48,
        "carbon_monoxide": [600.0] * 48,
        "temperature_2m": [24.0] * 48,
        "relative_humidity_2m": [55.0] * 48,
        "precipitation": [0.0] * 48,
        "surface_pressure": [1012.0] * 48,
        "wind_speed_10m": [6.0] * 48,
        "wind_direction_10m": [180.0] * 48,
    })
    preds = predict_from_dataframe(df)
    assert len(preds) == 48
    last = preds[-1]
    assert last["overall_predicted_aqi"] is not None
    assert last["rolling_cpcb_aqi"] is not None
    assert last["dominant_pollutant"] in {"PM2.5", "PM10", "NO2", "O3", "CO"}
    assert last["overall_predicted_aqi"] >= last["predicted_aqi"]
