from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class AnnzCommitteeRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, states: list[dict[str, torch.Tensor]]) -> None:
        self.states = states

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def predict(self, X: Any) -> NDArray[np.float64]:
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or not np.isfinite(features).all():
            raise ValueError("Finite two-dimensional ANNz input required")
        predictions = []
        for state in self.states:
            network = torch.nn.Sequential(
                torch.nn.Linear(features.shape[1], 10),
                torch.nn.Tanh(),
                torch.nn.Linear(10, 10),
                torch.nn.Tanh(),
                torch.nn.Linear(10, 1),
            ).double()
            network.load_state_dict(state, strict=True)
            with torch.no_grad():
                values = network(torch.as_tensor(features)).squeeze(1).numpy().copy()
            predictions.append(values)
        return np.asarray(np.mean(predictions, axis=0), dtype=np.float64)
