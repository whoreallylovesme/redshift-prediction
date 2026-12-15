from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array, check_is_fitted


class LocalLinearRegression(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        k: int = 50,
        chunk_size: int = 512,
        n_jobs: int = 1,
        solver: Literal["sklearn", "lstsq"] = "sklearn",
    ) -> None:
        self.k = k
        self.chunk_size = chunk_size
        self.n_jobs = n_jobs
        self.solver = solver

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> Self:
        X = check_array(X)
        y = np.asarray(y).ravel()

        self.X_train_ = X
        self.y_train_ = y

        self._nn = NearestNeighbors(n_neighbors=self.k, n_jobs=self.n_jobs)
        self._nn.fit(self.X_train_)

        return self

    def predict(
        self,
        X: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        check_is_fitted(self, ["X_train_", "y_train_"])
        X = check_array(X)

        preds = np.empty(X.shape[0], dtype=float)
        for start in range(0, X.shape[0], self.chunk_size):
            block = X[start : start + self.chunk_size]
            idx = self._nn.kneighbors(block, return_distance=False)
            for offset in range(len(block)):
                Xn = self.X_train_[idx[offset]]
                yn = self.y_train_[idx[offset]]
                if self.solver == "lstsq":
                    design = np.c_[np.ones(len(Xn)), Xn]
                    coefficients = np.linalg.lstsq(design, yn, rcond=None)[0]
                    preds[start + offset] = np.r_[1.0, block[offset]] @ coefficients
                else:
                    lr = LinearRegression()
                    lr.fit(Xn, yn)
                    preds[start + offset] = lr.predict(block[offset : offset + 1])[0]

        return preds
