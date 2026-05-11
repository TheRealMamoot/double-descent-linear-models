import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.logger import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data"


class SyntheticLinearDataset:
    """
    Generates synthetic linear regression datasets of the form:

        y = Xw + ε

    where:
        X : feature matrix
        w : true parameter vector
        ε : Gaussian noise

    A single global true parameter vector is generated once,
    and each call to generate(d) uses its first d components.
    This keeps the underlying regression problem consistent
    while varying the model dimension d.
    """

    def __init__(
        self,
        n_train: int = 100,
        n_test: int = 1000,
        max_d: int = 300,
        noise_std: float = 0.5,
        random_state: int | None = None,
    ) -> None:

        self.n_train = n_train
        self.n_test = n_test
        self.max_d = max_d
        self.noise_std = noise_std

        self.rng = np.random.default_rng(random_state)

        self.w_true_full = self.rng.normal(
            loc=0.0,
            scale=1.0,
            size=self.max_d,
        )

    def generate(self, d: int):

        if d > self.max_d:
            raise ValueError(
                f"d={d} cannot exceed max_d={self.max_d}. "
                "Increase max_d when creating SyntheticLinearDataset."
            )

        X_train_full = self.rng.normal(
            loc=0.0,
            scale=1.0,
            size=(self.n_train, self.max_d),
        ) / np.sqrt(self.max_d)

        X_test_full = self.rng.normal(
            loc=0.0,
            scale=1.0,
            size=(self.n_test, self.max_d),
        ) / np.sqrt(self.max_d)

        noise_train = self.rng.normal(
            loc=0.0,
            scale=self.noise_std,
            size=self.n_train,
        )

        noise_test = self.rng.normal(
            loc=0.0,
            scale=self.noise_std,
            size=self.n_test,
        )

        y_train = X_train_full @ self.w_true_full + noise_train
        y_test = X_test_full @ self.w_true_full + noise_test

        X_train = X_train_full[:, :d]
        X_test = X_test_full[:, :d]
        w_true = self.w_true_full[:d]

        return (
            X_train,
            y_train,
            X_test,
            y_test,
            w_true,
        )

    def save_to_csv(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        d: int,
        save_dir: str | Path = DATASET_PATH,
    ) -> None:

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        train_df = pd.DataFrame(X_train)
        train_df["y"] = y_train

        test_df = pd.DataFrame(X_test)
        test_df["y"] = y_test

        train_path = save_dir / f"train_d_{d}.csv"
        test_path = save_dir / f"test_d_{d}.csv"

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        logging.info(f"Saved training data -> {train_path}")
        logging.info(f"Saved test data -> {test_path}")


if __name__ == "__main__":
    setup_logger()

    dataset = SyntheticLinearDataset(
        n_train=100,
        n_test=1000,
        max_d=300,
        noise_std=0.5,
        random_state=42,
    )

    X_train, y_train, X_test, y_test, w_true = dataset.generate(d=50)

    dataset.save_to_csv(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        d=50,
    )

    logging.info(f"X_train shape: {X_train.shape}")
    logging.info(f"y_train shape: {y_train.shape}")
    logging.info(f"X_test shape: {X_test.shape}")
    logging.info(f"y_test shape: {y_test.shape}")
    logging.info(f"w_true shape: {w_true.shape}")
