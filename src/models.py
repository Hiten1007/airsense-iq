from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


class ResidualPM25Model:
    """
    Wrapper around LGBMRegressor that predicts the hourly residual change
    (y(t) - y(t-1)) anchored on `pm2_5_lag_1` rather than raw concentration levels.

    Predicting stationary residuals prevents tree-extrapolation failure across
    seasonal regime shifts (e.g., winter combustion smoke vs. spring coarse dust).
    """

    def __init__(
        self,
        model_params: Optional[Dict[str, Any]] = None,
        anchor_col: str = "pm2_5_lag_1"
    ):
        params = dict(model_params or {})
        params.setdefault("verbose", -1)
        self.model_params = params
        self.anchor_col = anchor_col
        self.estimator = LGBMRegressor(**self.model_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ResidualPM25Model":
        if self.anchor_col not in X.columns:
            raise ValueError(f"Anchor feature '{self.anchor_col}' missing from training matrix.")
        y_residual = np.asarray(y, dtype=float) - np.asarray(X[self.anchor_col], dtype=float)
        self.estimator.fit(X, y_residual)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.anchor_col not in X.columns:
            raise ValueError(f"Anchor feature '{self.anchor_col}' missing from prediction matrix.")
        delta_pred = self.estimator.predict(X)
        reconstructed = np.asarray(X[self.anchor_col], dtype=float) + delta_pred
        return np.clip(reconstructed, 0.0, None)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator.feature_importances_
