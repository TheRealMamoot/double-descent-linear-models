from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class DoubleDescentPlotter:
    def __init__(
        self,
        interpolation_threshold: float = 1.0,
        template: str = "plotly_white",
        width: int = 1300,
        height: int = 800,
    ) -> None:
        self.interpolation_threshold = interpolation_threshold
        self.template = template
        self.width = width
        self.height = height

    def _summarize(self, results: pd.DataFrame) -> pd.DataFrame:
        return (
            results.groupby(["d", "d_over_n", "model"], as_index=False)
            .mean(numeric_only=True)
            .sort_values("d_over_n")
        )

    def plot_train_test_norm_for_model(
        self,
        results: pd.DataFrame,
        model_name: str = "LeastSquaresRegressor",
        log_test: bool = True,
        log_train: bool = False,
        log_norm: bool = True,
    ) -> go.Figure:
        summary = self._summarize(results)
        data = summary[summary["model"] == model_name]

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.2,
            subplot_titles=(
                "Test Error",
                "Training Error",
                "Weight Norm",
            ),
        )

        fig.add_trace(
            go.Scatter(
                x=data["d_over_n"],
                y=data["test_mse"],
                mode="lines+markers",
                name="Test MSE",
                line=dict(width=2),
                marker=dict(size=6),
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=data["d_over_n"],
                y=data["train_mse"],
                mode="lines+markers",
                name="Train MSE",
                line=dict(width=2),
                marker=dict(size=6),
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=data["d_over_n"],
                y=data["weight_norm"],
                mode="lines+markers",
                name="Weight Norm",
                line=dict(width=2),
                marker=dict(size=6),
            ),
            row=3,
            col=1,
        )

        for row in [1, 2, 3]:
            fig.add_vline(
                x=self.interpolation_threshold,
                line_dash="dash",
                line_width=3,
                row=row,
                col=1,
            )

        fig.update_layout(
            template=self.template,
            width=self.width,
            height=950,
            title=f"Train Error, Test Error, and Weight Norm — {model_name}",
            title_x=0.5,
            font=dict(size=15),
            legend=dict(font=dict(size=11)),
            hovermode="x unified",
            margin=dict(l=90, r=40, t=90, b=80),
        )

        fig.update_xaxes(
            title_text="Model complexity ratio d/n",
            title_font=dict(size=15),
            tickfont=dict(size=11),
            row=3,
            col=1,
        )

        fig.update_yaxes(
            title_text="Log Test MSE" if log_test else "Test MSE",
            title_font=dict(size=12),
            tickfont=dict(size=11),
            row=1,
            col=1,
        )

        fig.update_yaxes(
            title_text="Log Train MSE" if log_train else "Train MSE",
            title_font=dict(size=12),
            tickfont=dict(size=11),
            row=2,
            col=1,
        )

        fig.update_yaxes(
            title_text="Log Weight Norm" if log_norm else "Weight Norm",
            title_font=dict(size=12),
            tickfont=dict(size=11),
            row=3,
            col=1,
        )

        if log_test:
            fig.update_yaxes(type="log", row=1, col=1)

        if log_train:
            fig.update_yaxes(type="log", row=2, col=1)

        if log_norm:
            fig.update_yaxes(type="log", row=3, col=1)

        fig.add_annotation(
            x=self.interpolation_threshold,
            y=1.04,
            xref="x",
            yref="paper",
            text="Interpolation threshold",
            showarrow=False,
            font=dict(size=11),
        )

        return fig

    def plot_ridge_comparison(
        self,
        results: pd.DataFrame,
        log_y: bool = False,
    ) -> go.Figure:
        summary = self._summarize(results)
        ridge_data = summary[summary["model"].str.contains("Ridge")]

        fig = go.Figure()

        for model_name in ridge_data["model"].unique():
            data = ridge_data[ridge_data["model"] == model_name]

            fig.add_trace(
                go.Scatter(
                    x=data["d_over_n"],
                    y=data["test_mse"],
                    mode="lines+markers",
                    name=model_name,
                    line=dict(width=3),
                    marker=dict(size=9),
                )
            )

        fig.add_vline(
            x=self.interpolation_threshold,
            line_dash="dash",
            line_width=3,
            annotation_text="Interpolation threshold",
            annotation_position="top",
        )

        fig.update_layout(
            template=self.template,
            width=self.width,
            height=600,
            title="Ridge Regression Comparison",
            title_x=0.5,
            font=dict(size=18),
            legend=dict(font=dict(size=15)),
            hovermode="x unified",
            margin=dict(l=90, r=40, t=90, b=80),
        )

        fig.update_xaxes(
            title_text="Model complexity ratio d/n",
            title_font=dict(size=20),
            tickfont=dict(size=16),
        )

        fig.update_yaxes(
            title_text="Log Test MSE" if log_y else "Test MSE",
            title_font=dict(size=20),
            tickfont=dict(size=16),
        )

        if log_y:
            fig.update_yaxes(type="log")

        return fig

    def save_html(self, fig: go.Figure, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(path)
