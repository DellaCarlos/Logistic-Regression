from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class DataLoader:
    """
    Loads a CSV dataset and exposes feature/label arrays.

    Attributes:
        filepath:        Path to the CSV file.
        feature_columns: Column names used as features.
        label_column:    Column name used as the target label.

    Example:
        >>> loader = DataLoader("dataset.csv")
        >>> loader.load()
        >>> X, y = loader.X, loader.y
    """

    filepath: str
    feature_columns: list[str] = field(default_factory=lambda: ["f1", "f2"])
    label_column: str = "label"

    # Set after calling .load()
    X: np.ndarray = field(init=False, repr=False, default=None)
    y: np.ndarray = field(init=False, repr=False, default=None)

    def load(self) -> DataLoader:
        df = pd.read_csv(self.filepath)
        self._validate(df)

        self.X = df[self.feature_columns].to_numpy(dtype=float)
        self.y = df[self.label_column].to_numpy(dtype=int)
        return self

    # Private helpers
    def _validate(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.feature_columns + [self.label_column] if c not in df.columns]
        if missing:
            raise ValueError(f"Column(s) not found in '{self.filepath}': {missing}")

    #Dunder methods
    def __len__(self) -> int:
        if self.y is None:
            raise RuntimeError("Call .load() before using len().")
        return len(self.y)

    def __repr__(self) -> str:
        loaded = self.X is not None
        info = f"samples={len(self)}" if loaded else "not loaded"
        return (
            f"DataLoader(filepath={self.filepath!r}, "
            f"features={self.feature_columns}, {info})"
        )