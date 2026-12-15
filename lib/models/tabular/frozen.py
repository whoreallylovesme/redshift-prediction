from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class NonnegativeRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        estimator: Any,
        log1p_target: bool = False,
        mean: NDArray[np.float64] | None = None,
        scale: NDArray[np.float64] | None = None,
    ) -> None:
        self.estimator = estimator
        self.log1p_target = log1p_target
        self.mean = mean
        self.scale = scale

    def predict(self, X: Any) -> NDArray[np.float64]:
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
            raise ValueError("Finite nonempty two-dimensional regression input required")
        if self.mean is not None:
            if self.scale is None or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
                raise ValueError("Frozen standardization requires positive finite scales")
            features = (features - self.mean) / self.scale
        prediction = np.asarray(self.estimator.predict(features), dtype=np.float64)
        if self.log1p_target:
            prediction = np.expm1(prediction)
        if prediction.ndim != 1 or not np.isfinite(prediction).all():
            raise ValueError("Expected one finite regression prediction per row")
        return np.maximum(prediction, 0)
