from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class Visualizer:
    """
    Plots for binary classification with logistic regression.

    Attributes:
        figsize: Default figure dimensions (width, height) in inches.
        colors:  Mapping of class index → matplotlib color.

    Example:
        >>> viz = Visualizer()
        >>> viz.plot_data(X, y)
        >>> viz.plot_decision_boundary(X, y, model.weights_, model.bias_)
        >>> viz.plot_cost_history(model.cost_history_)
    """

    figsize: tuple[int, int] = (7, 5)
    colors: dict[int, str] = None

    def __post_init__(self) -> None:
        if self.colors is None:
            self.colors = {0: "tab:blue", 1: "tab:orange"}

    #Public plots
    def plot_data(self, X: np.ndarray, y: np.ndarray, title: str = "Dataset") -> None:
        """Scatter-plot the two-feature dataset coloured by class."""
        _, ax = plt.subplots(figsize=self.figsize)
        self._scatter_classes(ax, X, y)
        ax.set(xlabel="Feature 1", ylabel="Feature 2", title=title)
        ax.legend()
        plt.tight_layout()
        plt.show()

    def plot_decision_boundary(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float,
        title: str = "Decision Boundary",
    ) -> None:
        """
        Plot the linear decision boundary alongside the data.

        The boundary is derived from  w·x + b = 0
        →  x₁ = -(w₀·x₀ + b) / w₁
        """
        xmin, xmax = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        ymin, ymax = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

        xd = np.array([xmin, xmax])
        yd = -(weights[0] * xd + bias) / weights[1]

        _, ax = plt.subplots(figsize=self.figsize)
        ax.plot(xd, yd, "k--", label="Decision Boundary")
        ax.fill_between(xd, yd, ymin, color=self.colors[0], alpha=0.15)
        ax.fill_between(xd, yd, ymax, color=self.colors[1], alpha=0.15)
        self._scatter_classes(ax, X, y)

        ax.set(
            xlim=(xmin, xmax), ylim=(ymin, ymax),
            xlabel="Feature 1", ylabel="Feature 2",
            title=title,
        )
        ax.legend()
        plt.tight_layout()
        plt.show()

    def plot_cost_history(
        self,
        cost_history: list[float],
        title: str = "Training Loss",
    ) -> None:
        """Plot cost over gradient descent iterations."""
        _, ax = plt.subplots(figsize=(7, 4))
        ax.plot(cost_history, color="steelblue", linewidth=1.5)
        ax.set(xlabel="Iteration", ylabel="Cost", title=title)
        plt.tight_layout()
        plt.show()

    #Private helpers
    def _scatter_classes(
        self, ax: plt.Axes, X: np.ndarray, y: np.ndarray
    ) -> None:
        """Add one scatter layer per unique class to ax."""
        for cls, color in self.colors.items():
            mask = y == cls
            ax.scatter(
                X[mask, 0], X[mask, 1],
                color=color, label=f"Class {cls}", s=20,
            )

    #Dunder methods
    def __repr__(self) -> str:
        return f"Visualizer(figsize={self.figsize}, colors={self.colors})"