import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import SyntheticLinearDataset
from src.metrics import mean_squared_error
from src.models import (
    LeastSquaresRegressor,
    Regressor,
    RidgeRegressor,
)


class DoubleDescentExperiment:
    """
    Runs double descent experiments by fixing n and varying d.

    One full dataset is generated per trial.
    For each d, only the first d features are revealed to the model.
    """

    def __init__(
        self,
        d_values: list[int],
        n_train: int = 100,
        n_test: int = 1000,
        noise_std: float = 0.5,
        n_trials: int = 30,
        random_state: int = 42,
        normalize: bool = False,
        model_configs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.d_values = d_values
        self.n_train = n_train
        self.n_test = n_test
        self.noise_std = noise_std
        self.n_trials = n_trials
        self.random_state = random_state
        self.normalize = normalize

        self.model_configs = model_configs or [
            {
                "name": "LeastSquaresRegressor",
                "class": LeastSquaresRegressor,
                "params": {},
            },
            {
                "name": "RidgeRegressor_alpha_0.001",
                "class": RidgeRegressor,
                "params": {"alpha": 0.001},
            },
        ]

    def _build_model(self, model_config: dict[str, Any]) -> Regressor:
        model_class = model_config["class"]
        params = model_config.get("params", {})

        return model_class(**params)

    def run(self) -> pd.DataFrame:
        results: list[dict] = []

        for trial in range(self.n_trials):
            logging.info(f"Starting trial {trial + 1}/{self.n_trials}")

            dataset = SyntheticLinearDataset(
                n_train=self.n_train,
                n_test=self.n_test,
                max_d=max(self.d_values),
                noise_std=self.noise_std,
                random_state=self.random_state + trial,
                normalize=self.normalize,
            )

            for d in self.d_values:
                X_train, y_train, X_test, y_test, _ = dataset.generate(d=d)

                for model_config in self.model_configs:
                    model_name = model_config["name"]
                    model = self._build_model(model_config)

                    model.fit(X_train, y_train)

                    train_pred = model.predict(X_train)
                    test_pred = model.predict(X_test)

                    results.append(
                        {
                            "trial": trial,
                            "d": d,
                            "d_over_n": d / self.n_train,
                            "model": model_name,
                            "train_mse": mean_squared_error(y_train, train_pred),
                            "test_mse": mean_squared_error(y_test, test_pred),
                            "weight_norm": model.weight_norm(),
                        }
                    )

        return pd.DataFrame(results)

    @staticmethod
    def save_results(results: pd.DataFrame, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        results.to_csv(path, index=False)
        logging.info(f"Saved experiment results -> {path}")
