# AirSense IQ — Model Evaluation Report

> **Champion Model:** `ResidualPM25Model` (`Residual PM₂.₅ + LightGBM`) with 10-Fold Walk-Forward Seasonal Cross-Validation  
> **Dataset:** Delhi (28.6139°N, 77.2090°E), `2025-11-29 00:00` → `2026-11-29 23:00`, 8,784 hourly observations (`8,040` train / `720` holdout test after lag warmup)  
> **Feature Count:** 46 features (cyclical calendar, meteorological physics, multi-pollutant lags, trailing rolling statistics, strictly causal fine/coarse ratios & velocity deltas)

---

## 1. Executive Summary

| Metric | Previous `README` Baseline | **New Champion (`ResidualPM25Model`)** | Notes |
|---|---|---|---|
| **30-Day Holdout Test R²** | 0.9717 | **0.9869** (`0.98695`) | Measured on last 30 days (`720` hours) |
| **30-Day Holdout Test RMSE** | 5.65 µg/m³ | **5.64 µg/m³** (`5.644`) | Measured on last 30 days (`720` hours) |
| **30-Day Holdout Test MAE** | — | **3.58 µg/m³** (`3.583`) | Lower than direct previous champion (`4.004`) |
| **30-Day Holdout Mean Bias** | — | **−0.50 µg/m³** | Minimal systematic bias |
| **Seasonal Walk-Forward Mean R²** | — | **0.9630** | Across 10 sequential 30-day seasonal folds |
| **Seasonal Walk-Forward Min R²** | — | **0.9383** (`2026-05-28..2026-06-26`) | Above `min_seasonal_r2 = 0.85` gate threshold |
| **Seasonal Mean RMSE vs Persistence** | — | **6.50 vs 10.35 µg/m³** (−37.2%) | **10 / 10 folds** beat persistence baseline |

---

## 2. Leakage Controls & Data Integrity

> [!IMPORTANT]
> All predictive features are strictly lagged (`t-1` or earlier) for target history, forward-filled only (`ffill()`, no `bfill()`), and evaluated using temporal splits with causal buffers.

| Control | Implementation in Codebase |
|---|---|
| **Target lags** | `pm2_5_lag_{1,2,3,6,12,24}`, `pm10_lag_{1,2,24}`, `nitrogen_dioxide_lag_{1,2,24}`, `ozone_lag_{1,2,24}` via `.shift(lag)` (`src/features.py`) |
| **Trailing rolling statistics** | `.shift(1).rolling(window={6,12,24})` mean and std — excludes current hour `t` (`src/features.py`) |
| **Ratio & delta features** | `pm_ratio_lag_1 = pm2_5_lag_1 / clip(pm10_lag_1, 1.0)`, `pm_ratio_lag_24`, `pm2_5_diff_1 = pm2_5_lag_1 - pm2_5_lag_2`, `pm10_diff_1` (`src/features.py`) |
| **No backward fill** | `build_feature_pipeline()` uses `.ffill()` only (`src/features.py`), verified by `tests/test_features.py::test_no_backward_fill_leakage` |
| **Temporal holdout split** | `split_train_test_time_series(..., test_days=30)` holds out the final `720` hours (`8,040` train / `720` test) |
| **Walk-forward CV causal buffer** | Each seasonal fold reconstructs test features with a 24-hour pre-window buffer before `test_start` and drops warmup rows prior to `test_start` (`src/evaluate.py`) |
| **Residual target formulation** | `ResidualPM25Model` fits `Δ = y(t) - pm2_5_lag_1` and predicts `clip(pm2_5_lag_1 + Δ̂, 0, None)` (`src/models.py`) |

---

## 3. Ablation Study — Feature Group & Target Formulation

Evaluated via `run_ablation_benchmark()` on the chronological 30-day holdout (`8,040` train / `720` test, `config/config.yaml` LGBM hyperparameters: `n_estimators=200`, `learning_rate=0.05`, `max_depth=6`, `num_leaves=31`, `random_state=42`):

| Variant | Features | R² | RMSE (µg/m³) | MAE (µg/m³) | Notes |
|---|---|---|---|---|---|
| Persistence (`y_{t-1}`) | 1 | 0.9217 | 13.82 | 9.32 | Naive lag-1 lower bound |
| Lag-only LGBM | 12 | 0.9603 | 9.84 | 6.36 | Target lags + rolling only |
| All minus Physics | 43 | 0.9855 | 5.95 | 4.02 | Drops `wind_u`, `wind_v`, `ventilation_index` |
| Direct Full Features | 46 | 0.9854 | 5.96 | 4.05 | Direct `LGBMRegressor` on raw PM₂.₅ |
| **Residual + Lagged Ratio (Champion)** | **46** | **0.9869** | **5.64** | **3.58** | ✅ Highest R², lowest RMSE & MAE |
| Strict Causal Residual (no `t` poll) | 41 | 0.9809 | 6.83 | 4.25 | Drops same-hour secondary pollutants |

**Key Observations:**
1. On direct PM₂.₅ prediction, **All minus Physics** (`R² = 0.9855`, `RMSE = 5.95`) matches **Direct Full Features** (`R² = 0.9854`, `RMSE = 5.96`), showing that autocorrelation (`pm2_5_lag_*` and same-hour atmospheric covariates) dominates direct tree splits over the derived wind vector / ventilation features on this 30-day winter holdout.
2. Switching to the **Residual (`ΔPM₂.₅`)** formulation reduces holdout MAE from **4.05 → 3.58 µg/m³ (−11.6%)** and RMSE from **5.96 → 5.64 µg/m³**, while improving cross-season generalization.
3. Dropping same-hour secondary pollutant covariates (`Strict Causal Residual`, 41 features) still maintains **`R² = 0.9809`** and **`RMSE = 6.83 µg/m³`**, confirming strong predictive skill even without concurrent multi-pollutant inputs.

---

## 4. Walk-Forward Seasonal Cross-Validation (10 Folds)

Executed via `run_walk_forward_seasonal_cv()` (`window_days=30`, 24-hour causal feature buffer) across Delhi's annual climatology:

| Fold | Period | Model R² | Model RMSE | Persistence R² | Persistence RMSE | Beats Persistence? |
|---|---|---|---|---|---|---|
| 1 | `2026-01-28..2026-02-26` | 0.9719 | 6.47 | 0.9157 | 11.20 | ✅ |
| 2 | `2026-02-27..2026-03-28` | 0.9426 | 6.64 | 0.8984 | 8.83 | ✅ |
| 3 | `2026-03-29..2026-04-27` | 0.9403 | 7.60 | 0.8814 | 10.71 | ✅ |
| 4 | `2026-04-28..2026-05-27` | 0.9691 | 8.25 | 0.9324 | 12.21 | ✅ |
| 5 | `2026-05-28..2026-06-26` | 0.9383 | 9.63 | 0.8757 | 13.67 | ✅ |
| 6 | `2026-06-27..2026-07-26` | 0.9822 | 7.31 | 0.9571 | 11.34 | ✅ |
| 7 | `2026-07-27..2026-08-25` | 0.9392 | 5.13 | 0.8721 | 7.44 | ✅ |
| 8 | `2026-08-26..2026-09-24` | 0.9816 | 4.26 | 0.9397 | 7.72 | ✅ |
| 9 | `2026-09-25..2026-10-24` | 0.9755 | 4.69 | 0.9232 | 8.31 | ✅ |
| 10 | `2026-10-25..2026-11-23` | 0.9894 | 5.06 | 0.9396 | 12.07 | ✅ |
| **Summary** | **10 Sequential Folds** | **Mean 0.9630 (Min 0.9383)** | **Mean 6.50** | — | **Mean 10.35** | **10 / 10** |

**Key Finding:** Across every season (winter, pre-monsoon dust/heat, monsoon, and post-monsoon transition), `ResidualPM25Model` achieves `R² ≥ 0.9383` and cuts mean RMSE from `10.35` (naive 1h persistence) to `6.50 µg/m³` (**−37.2%**).

---

## 5. Multi-Pollutant & Official 24h/8h Rolling CPCB AQI Analysis

Empirical comparison on Delhi's 8,784-hour year (`2025-11-29` → `2026-11-29`) and final 30-day window (`720` hours) using CPCB sub-index piecewise formulas (`src/predict.py::calculate_overall_aqi`):

| Comparison | Full Year (`8,784` h) MAE / Category Match | Final 30 Days (`720` h) MAE / Category Match | Why It Matters |
|---|---|---|---|
| **PM₂.₅-only AQI vs. Multi-Pollutant Instantaneous AQI** | **74.94 AQI** / **51.3%** match | **13.38 AQI** / **86.7%** match | Across the full year, PM₂.₅ is dominant only **40.2%** of hours (`PM₁₀` **35.3%**, `O₃` **23.9%**, `CO` **0.3%**, `NO₂` **0.3%**). |
| **Instantaneous Multi-Pollutant vs. 24h/8h Rolling CPCB AQI** | **66.83 AQI** / **47.8%** match | **51.29 AQI** / **51.9%** match | Official CPCB AQI mandates 24h trailing averages for PM₂.₅/PM₁₀/NO₂ and 8h trailing averages for O₃/CO. |

To address both methodological simplifications explicitly without breaking backward compatibility, the API and interactive dashboard (`templates/index.html` & `docs/index.html`) now compute and expose all three views per hour via a live chart toggle:
1. `PM₂.₅ (µg/m³)` — direct hourly particulate concentration forecast
2. `Multi-Pollutant AQI` — hourly `max(PM2.5, PM10, NO2, O3, CO)` CPCB sub-index with dominant pollutant attribution (`overall_predicted_aqi`, `dominant_pollutant`)
3. `Official 24h CPCB` — trailing 24h (PM₂.₅, PM₁₀, NO₂) / 8h (O₃, CO) CPCB regulatory AQI (`rolling_cpcb_aqi`)

---

## 6. Model Architecture

```
Input (46 strictly causal / current meteorological & multi-pollutant features)
  ├── Cyclical Calendar: hour_sin/cos, month_sin/cos, dayofweek_sin/cos, is_weekend
  ├── Physics: wind_u, wind_v, ventilation_index (+ raw weather & atmospheric gases)
  ├── Target & Pollutant Lags: pm2_5_lag_{1,2,3,6,12,24}, {pm10, no2, o3}_lag_{1,2,24}
  ├── Trailing Rolling Stats: pm2_5_rolling_{mean,std}_{6,12,24} (via shift(1))
  └── Ratio & Velocity Deltas: pm_ratio_lag_{1,24}, pm2_5_diff_1, pm10_diff_1

ResidualPM25Model (src/models.py)
  ├── Fit target: Δ = pm2_5(t) − pm2_5_lag_1
  ├── Inner estimator: LGBMRegressor(n_estimators=200, learning_rate=0.05,
  │                                  max_depth=6, num_leaves=31, random_state=42, verbose=-1)
  └── Predict: ŷ(t) = clip(pm2_5_lag_1 + Δ̂, 0, None)
```

---

## 7. Known Limitations & Future Work

| Limitation | Description | Planned Mitigation |
|---|---|---|
| Single-city validation | Trained and seasonal-CV validated on Delhi (`28.6139°N, 77.2090°E`) | Multi-city walk-forward CV across Mumbai, Bengaluru, Kolkata, London, Tokyo |
| Single forecast target | ML model forecasts PM₂.₅; secondary pollutants in future 24h come from Open-Meteo AQ model forecasts | Dedicated multi-target regressors for O₃ and PM₁₀ |
| Horizon rolling blend | Future-horizon `rolling_cpcb_aqi` uses hybrid observed past + predicted PM₂.₅ alongside Open-Meteo secondary pollutant forecasts | Recursive multi-step simulation with uncertainty bands |
| Single-year history | Trained on 365 days (`8,784` hours) | Multi-year ingestion for rare episodic pollution years |
