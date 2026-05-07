from abc import ABC, abstractmethod

import numpy as np


class Regressor(ABC):
    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Regressor":
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:

        if self.weights is None:
            raise ValueError("Model must be fitted before prediction.")

        return X @ self.weights

    def weight_norm(self) -> float:

        if self.weights is None:
            raise ValueError("Model must be fitted before computing weight norm.")

        return float(np.linalg.norm(self.weights, ord=2))


class LeastSquaresRegressor(Regressor):
    """
    Least squares regression using the Moore-Penrose pseudoinverse.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LeastSquaresRegressor":
        self.weights = np.linalg.pinv(X) @ y
        return self


class RidgeRegressor(Regressor):
    """
    Ridge regression using the closed-form solution.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        n_features = X.shape[1]
        identity = np.eye(n_features)

        self.weights = np.linalg.solve(
            X.T @ X + self.alpha * identity,
            X.T @ y,
        )

        return self
