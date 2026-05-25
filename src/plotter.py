from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class DoubleDescentPlotter:
    def __init__(
        self,
        interpolation_threshold: float = 1.0,
        template: str = "plotly_white",
        width: int = 900,
        height: int = 700,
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

    def plot_models_metrics_grid(
        self,
        results: pd.DataFrame,
        model_names: list[str],
        metrics: list[str],
        log_metrics: list[str] | None = None,
    ) -> go.Figure:

        summary = self._summarize(results)
        log_metrics = log_metrics or []

        metric_labels = {
            "test_mse": "Test MSE",
            "train_mse": "Train MSE",
            "weight_norm": "Weight Norm",
        }

        metric_colors = {
            "test_mse": "#1f77b4",
            "train_mse": "#ff7f0e",
            "weight_norm": "#2ca02c",
        }

        n_rows = len(metrics)
        n_cols = len(model_names)

        subplot_titles = []

        for metric in metrics:
            for model_name in model_names:
                subplot_titles.append(
                    f"{metric_labels.get(metric, metric)} — {model_name}"
                )

        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            shared_xaxes=True,
            vertical_spacing=0.10,
            horizontal_spacing=0.08,
            subplot_titles=subplot_titles,
        )

        for col_idx, model_name in enumerate(model_names, start=1):
            model_data = summary[summary["model"] == model_name]

            if model_data.empty:
                raise ValueError(f"No data found for model: {model_name}")

            for row_idx, metric in enumerate(metrics, start=1):
                if metric not in model_data.columns:
                    raise ValueError(f"Metric '{metric}' not found in results.")

                fig.add_trace(
                    go.Scatter(
                        x=model_data["d_over_n"],
                        y=model_data[metric],
                        mode="lines+markers",
                        name=f"{model_name} - {metric_labels.get(metric, metric)}",
                        line=dict(
                            width=2,
                            color=metric_colors.get(metric),
                        ),
                        marker=dict(
                            size=5,
                            color=metric_colors.get(metric),
                        ),
                        showlegend=False,
                    ),
                    row=row_idx,
                    col=col_idx,
                )

                fig.add_vline(
                    x=self.interpolation_threshold,
                    line_dash="dash",
                    line_width=2,
                    row=row_idx,
                    col=col_idx,
                )

                y_title = metric_labels.get(metric, metric)

                if metric in log_metrics:
                    y_title = f"Log {y_title}"
                    fig.update_yaxes(type="log", row=row_idx, col=col_idx)

                fig.update_yaxes(
                    title_text=y_title,
                    title_font=dict(size=11),
                    tickfont=dict(size=9),
                    row=row_idx,
                    col=col_idx,
                )

                if row_idx == n_rows:
                    fig.update_xaxes(
                        title_text="d/n",
                        title_font=dict(size=11),
                        tickfont=dict(size=9),
                        row=row_idx,
                        col=col_idx,
                    )

        fig.update_layout(
            template=self.template,
            width=max(self.width, 400 * n_cols),
            height=max(self.height, 250 * n_rows),
            title="Model Comparison Across Metrics",
            title_x=0.5,
            font=dict(size=11),
            title_font=dict(size=16),
            hovermode="x unified",
            margin=dict(l=70, r=30, t=70, b=70),
        )

        for annotation in fig.layout.annotations:
            annotation.font.size = 10

        fig.add_annotation(
            x=0.98,
            y=-0.08,
            xref="paper",
            yref="paper",
            text="Dashed line = interpolation threshold",
            showarrow=False,
            font=dict(size=10),
        )

        return fig

    def plot_noise_effect_grid(
        self,
        results: pd.DataFrame,
        model_names: list[str],
        metrics: list[str],
        noise_values: list[float],
        log_metrics: list[str] | None = None,
    ) -> go.Figure:

        log_metrics = log_metrics or []

        summary = (
            results.groupby(
                ["noise_std", "d", "d_over_n", "model"],
                as_index=False,
            )
            .mean(numeric_only=True)
            .sort_values(["noise_std", "d_over_n"])
        )

        metric_labels = {
            "test_mse": "Test MSE",
            "train_mse": "Train MSE",
            "weight_norm": "Weight Norm",
        }

        noise_colors = {
            noise: color
            for noise, color in zip(
                noise_values,
                [
                    "#1f77b4",
                    "#ff7f0e",
                    "#2ca02c",
                    "#d62728",
                    "#9467bd",
                    "#8c564b",
                ],
            )
        }

        n_rows = len(model_names)
        n_cols = len(metrics)

        subplot_titles = []

        for model_name in model_names:
            for metric in metrics:
                subplot_titles.append(
                    f"{model_name} — {metric_labels.get(metric, metric)}"
                )

        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            shared_xaxes=True,
            vertical_spacing=0.12,
            horizontal_spacing=0.08,
            subplot_titles=subplot_titles,
        )

        for row_idx, model_name in enumerate(model_names, start=1):
            for col_idx, metric in enumerate(metrics, start=1):
                for noise_std in noise_values:
                    data = summary[
                        (summary["model"] == model_name)
                        & (summary["noise_std"] == noise_std)
                    ]

                    if data.empty:
                        continue

                    fig.add_trace(
                        go.Scatter(
                            x=data["d_over_n"],
                            y=data[metric],
                            mode="lines+markers",
                            name=f"noise={noise_std}",
                            line=dict(
                                width=2,
                                color=noise_colors.get(noise_std),
                            ),
                            marker=dict(
                                size=5,
                                color=noise_colors.get(noise_std),
                            ),
                            legendgroup=f"noise={noise_std}",
                            showlegend=(row_idx == 1 and col_idx == 1),
                        ),
                        row=row_idx,
                        col=col_idx,
                    )

                fig.add_vline(
                    x=self.interpolation_threshold,
                    line_dash="dash",
                    line_width=2,
                    row=row_idx,
                    col=col_idx,
                )

                y_title = metric_labels.get(metric, metric)

                if metric in log_metrics:
                    y_title = f"Log {y_title}"
                    fig.update_yaxes(type="log", row=row_idx, col=col_idx)

                fig.update_yaxes(
                    title_text=y_title,
                    title_font=dict(size=11),
                    tickfont=dict(size=9),
                    row=row_idx,
                    col=col_idx,
                )

                if row_idx == n_rows:
                    fig.update_xaxes(
                        title_text="d/n",
                        title_font=dict(size=11),
                        tickfont=dict(size=9),
                        row=row_idx,
                        col=col_idx,
                    )

        fig.update_layout(
            template=self.template,
            width=max(self.width, 400 * n_cols),
            height=max(self.height, 280 * n_rows),
            title="Effect of Noise Across Models and Metrics",
            title_x=0.5,
            font=dict(size=11),
            title_font=dict(size=16),
            hovermode="x unified",
            margin=dict(l=70, r=30, t=80, b=70),
            legend=dict(
                title="Noise level",
                font=dict(size=10),
            ),
        )

        for annotation in fig.layout.annotations:
            annotation.font.size = 10

        fig.add_annotation(
            x=0.98,
            y=-0.08,
            xref="paper",
            yref="paper",
            text="Dashed line = interpolation threshold",
            showarrow=False,
            font=dict(size=10),
        )

        return fig

    def save_html(self, fig: go.Figure, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(path)
