import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    return float(np.mean((y_true - y_pred) ** 2))
