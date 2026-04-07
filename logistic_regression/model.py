from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class LogisticRegression:
    """
    Binary logistic regression trained via batch gradient descent.

    Attributes:
        learning_rate: Step size for each parameter update.
        iterations:    Total number of gradient descent steps.
        log_interval:  Print cost every N iterations (0 = silent).

    Example:
        >>> model = LogisticRegression(learning_rate=0.01, iterations=10_000)
        >>> model.fit(X_train, y_train)
        >>> predictions = model.predict(X_test)
        >>> print(model.score(X_test, y_test))
    """

    learning_rate: float = 0.01
    iterations: int = 10_000
    log_interval: int = 1_000

    # Learned parameters — set after calling .fit()
    weights_: np.ndarray = field(init=False, repr=False, default=None)
    bias_: float = field(init=False, repr=False, default=None)
    cost_history_: list[float] = field(init=False, repr=False, default_factory=list)

    #Public API
    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        """
        Train the model on (X, y).

        Args:
            X: Feature matrix of shape (m, n).
            y: Binary label vector of shape (m,).

        Returns:
            self — enables method chaining: model.fit(X, y).predict(X)
        """
        n = X.shape[1]
        self.weights_ = np.zeros(n)
        self.bias_ = 0.0
        self.cost_history_ = []

        for i in range(self.iterations):
            grad_w, grad_b = self._compute_gradients(X, y)
            self.weights_ -= self.learning_rate * grad_w
            self.bias_    -= self.learning_rate * grad_b

            cost = self._compute_cost(X, y)
            self.cost_history_.append(cost)

            if self.log_interval and i % self.log_interval == 0:
                print(f"  Iteration {i:>6,}: cost = {cost:.6f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability P(y=1) for each sample."""
        self._check_is_fitted()
        return self._sigmoid(X @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary class labels (0 or 1).

        Args:
            X:         Feature matrix of shape (m, n).
            threshold: Decision boundary probability (default 0.5).

        Returns:
            Integer array of predictions.
        """
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the accuracy (0–1) on the given data."""
        return float(np.mean(self.predict(X) == y))

    #Private helpers

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def _compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        """Binary cross-entropy loss."""
        g = self._sigmoid(X @ self.weights_ + self.bias_)
        return float(-np.mean(y * np.log(g) + (1 - y) * np.log(1 - g)))

    def _compute_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Gradients of the cost w.r.t. weights and bias."""
        error  = self._sigmoid(X @ self.weights_ + self.bias_) - y
        grad_w = (X.T @ error) / len(y)
        grad_b = float(np.mean(error))
        return grad_w, grad_b

    def _check_is_fitted(self) -> None:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted yet. Call .fit() first.")

    #Dunder methods
    def __repr__(self) -> str:
        fitted = "fitted" if self.weights_ is not None else "not fitted"
        return (
            f"LogisticRegression("
            f"learning_rate={self.learning_rate}, "
            f"iterations={self.iterations:,}, "
            f"{fitted})"
        )

    def __bool__(self) -> bool:
        """True if the model has been fitted."""
        return self.weights_ is not None