import os
import sys
import logging
from typing import Dict, Any, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_config
from src.features import build_feature_pipeline
from src.models import ResidualPM25Model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _resolve_model_features(model: Any, df: pd.DataFrame, target_col: str) -> List[str]:
    """Resolve exact feature columns expected by either LGBMRegressor or ResidualPM25Model."""
    est = getattr(model, "estimator", model)
    names = getattr(est, "feature_name_", None)
    if names:
        return [c for c in names if c in df.columns]
    return [c for c in df.columns if c not in ["time", target_col]]


def evaluate_model(
    model_path: str,
    test_df: pd.DataFrame,
    target_col: str = "pm2_5"
) -> Dict[str, float]:
    """
    Evaluate a saved model against a test dataset and calculate performance metrics.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    model = joblib.load(model_path)
    feature_cols = _resolve_model_features(model, test_df, target_col)

    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    mean_bias = float((y_pred - y_test).mean())

    metrics = {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae),
        "mean_bias": mean_bias,
        "sample_count": len(test_df)
    }

    logger.info(
        f"Evaluation for {os.path.basename(model_path)} -> "
        f"R2: {r2:.4f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}, Bias: {mean_bias:.2f}"
    )
    return metrics


def run_walk_forward_seasonal_cv(
    raw_df: pd.DataFrame,
    config: Dict[str, Any],
    window_days: int = 30
) -> Dict[str, Any]:
    """
    Run leak-free expanding-window seasonal cross-validation across the historical
    year, benchmarking ResidualPM25Model against naive 1-hour Persistence.
    """
    raw_sorted = raw_df.copy()
    raw_sorted["time"] = pd.to_datetime(raw_sorted["time"])
    raw_sorted = raw_sorted.sort_values("time").reset_index(drop=True)

    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})
    model_params = config.get("model", {}).get("params", {})
    target_col = data_cfg.get("target_column", "pm2_5")
    lags = feat_cfg.get("lags")
    rolling_windows = feat_cfg.get("rolling_windows")

    start_t = raw_sorted["time"].min()
    max_t = raw_sorted["time"].max()
    fold_results: List[Dict[str, Any]] = []

    m_idx = 2
    while True:
        test_start = start_t + pd.Timedelta(days=window_days * m_idx)
        test_end = test_start + pd.Timedelta(days=window_days)
        if test_start >= max_t:
            break

        tr_raw = raw_sorted[raw_sorted["time"] < test_start].copy()
        buf_start = test_start - pd.Timedelta(hours=24)
        te_buf_raw = raw_sorted[(raw_sorted["time"] >= buf_start) & (raw_sorted["time"] < test_end)].copy()

        tr_df = build_feature_pipeline(tr_raw, target_col=target_col, lags=lags, rolling_windows=rolling_windows, drop_na=True)
        te_buf = build_feature_pipeline(te_buf_raw, target_col=target_col, lags=lags, rolling_windows=rolling_windows, drop_na=False)
        te_df = te_buf[te_buf["time"] >= test_start].dropna().reset_index(drop=True)
        m_idx += 1

        if len(te_df) < 200 or len(tr_df) < 200:
            continue

        feature_cols = [c for c in tr_df.columns if c not in ["time", target_col]]
        model = ResidualPM25Model(model_params=model_params, anchor_col=f"{target_col}_lag_1")
        model.fit(tr_df[feature_cols], tr_df[target_col])

        y_true = te_df[target_col]
        y_pred = model.predict(te_df[feature_cols])
        y_pers = te_df[f"{target_col}_lag_1"]

        r2 = float(r2_score(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        pers_r2 = float(r2_score(y_true, y_pers))
        pers_rmse = float(np.sqrt(mean_squared_error(y_true, y_pers)))

        fold_results.append({
            "period": f"{test_start.strftime('%Y-%m-%d')}..{(test_end - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}",
            "r2": r2,
            "rmse": rmse,
            "persistence_r2": pers_r2,
            "persistence_rmse": pers_rmse,
            "beats_persistence": rmse < pers_rmse
        })

    if not fold_results:
        return {"fold_count": 0, "mean_r2": 0.0, "min_r2": 0.0, "mean_rmse": 999.0, "persistence_mean_rmse": 999.0, "beats_persistence_folds": 0, "folds": []}

    return {
        "fold_count": len(fold_results),
        "mean_r2": float(np.mean([f["r2"] for f in fold_results])),
        "min_r2": float(np.min([f["r2"] for f in fold_results])),
        "mean_rmse": float(np.mean([f["rmse"] for f in fold_results])),
        "persistence_mean_rmse": float(np.mean([f["persistence_rmse"] for f in fold_results])),
        "beats_persistence_folds": sum(1 for f in fold_results if f["beats_persistence"]),
        "folds": fold_results
    }


def run_ablation_benchmark(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_params: Dict[str, Any],
    target_col: str = "pm2_5"
) -> List[Dict[str, Any]]:
    """
    Compare Persistence, Lag-only, No-Physics, Residual+Ratio, and Strict Causal
    feature subsets on the same chronological holdout split.
    """
    from lightgbm import LGBMRegressor
    all_feats = [c for c in train_df.columns if c not in ["time", target_col]]
    y_tr, y_te = train_df[target_col], test_df[target_col]

    lag_feats = [c for c in all_feats if c.startswith(f"{target_col}_lag_") or c.startswith(f"{target_col}_rolling_")]
    physics_feats = {"wind_u", "wind_v", "ventilation_index"}
    same_hour_poll = {"pm10", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "carbon_monoxide"}

    configs = [
        ("Persistence (y_t-1)", None, "persistence"),
        ("Lag-only LGBM", lag_feats, "direct"),
        ("All minus Physics", [c for c in all_feats if c not in physics_feats], "direct"),
        ("Direct Full Features", all_feats, "direct"),
        ("Residual + Lagged Ratio", all_feats, "residual"),
        ("Strict Causal Residual (no t poll)", [c for c in all_feats if c not in same_hour_poll], "residual"),
    ]

    results = []
    for name, cols, mode in configs:
        if mode == "persistence":
            preds = test_df[f"{target_col}_lag_1"].values
            feat_count = 1
        elif mode == "direct":
            m = LGBMRegressor(**{**model_params, "verbose": -1})
            m.fit(train_df[cols], y_tr)
            preds = m.predict(test_df[cols])
            feat_count = len(cols)
        else:
            m = ResidualPM25Model(model_params={**model_params, "verbose": -1}, anchor_col=f"{target_col}_lag_1")
            m.fit(train_df[cols], y_tr)
            preds = m.predict(test_df[cols])
            feat_count = len(cols)

        results.append({
            "variant": name,
            "feature_count": feat_count,
            "r2": float(r2_score(y_te, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_te, preds))),
            "mae": float(mean_absolute_error(y_te, preds)),
        })
    return results


if __name__ == "__main__":
    config = load_config()
    candidate_path = config["model"]["candidate_model_path"]
    test_data_path = "data/processed/test_holdout.csv"

    if os.path.exists(test_data_path) and os.path.exists(candidate_path):
        test_data = pd.read_csv(test_data_path)
        metrics = evaluate_model(candidate_path, test_data)
        print("Evaluation Results:", metrics)
    else:
        print("Model or test holdout data not found. Run train.py first.")
