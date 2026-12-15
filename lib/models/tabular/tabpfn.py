from __future__ import annotations

import importlib.metadata
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin

ENVIRONMENT = {
    "tabpfn": "2.0.9",
    "torch": "2.10.0",
    "scikit-learn": "1.6.1",
    "pandas": "2.3.3",
    "einops": "0.8.2",
    "huggingface_hub": "0.36.2",
}


class TabPFNContextRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        train_x: NDArray[np.float64],
        train_z: NDArray[np.float64],
        checkpoint: bytes,
        device: str = "cuda",
    ) -> None:
        self.train_x = train_x
        self.train_z = train_z
        self.checkpoint = checkpoint
        self.device = device

    @staticmethod
    def validate_environment(environment: dict[str, str]) -> None:
        for package, expected in environment.items():
            actual = importlib.metadata.version(package)
            current = actual.split("+", 1)[0] if package == "torch" else actual
            if current != expected:
                raise ValueError(f"{package} {expected} is required; current is {actual}")

    def predict(self, X: Any) -> NDArray[np.float64]:
        self.validate_environment(ENVIRONMENT)
        from tabpfn import TabPFNRegressor

        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 39 or not np.isfinite(features).all():
            raise ValueError("Finite TabPFN input with 39 columns required")
        if (
            self.train_x.shape != (21156, 39)
            or self.train_z.shape != (21156,)
            or not np.isfinite(self.train_x).all()
            or not np.isfinite(self.train_z).all()
            or (self.train_z <= -1).any()
        ):
            raise ValueError("Frozen TabPFN context mismatch")
        predictions = []
        with NamedTemporaryFile(suffix=".ckpt") as checkpoint:
            checkpoint.write(self.checkpoint)
            checkpoint.flush()
            model = TabPFNRegressor(
                model_path=Path(checkpoint.name),
                device=self.device,
                n_estimators=8,
                random_state=0,
                average_before_softmax=False,
                softmax_temperature=0.9,
                ignore_pretraining_limits=True,
                memory_saving_mode=2,
                n_jobs=2,
            )
            model.fit(self.train_x, np.log1p(self.train_z))
            for start in range(0, len(features), 512):
                summary = model.predict(features[start : start + 512], output_type="main")
                predictions.append(np.asarray(summary["median"], dtype=np.float64))
        prediction = np.expm1(np.concatenate(predictions))
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite TabPFN predictions")
        return np.asarray(prediction, dtype=np.float64)
