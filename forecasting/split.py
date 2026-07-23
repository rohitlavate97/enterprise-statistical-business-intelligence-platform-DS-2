"""Chronological Train/Test splitting and Walk-Forward Validation utilities enforcing zero lookahead bias."""

from dataclasses import dataclass
from typing import Generator
import numpy as np
import polars as pl


@dataclass
class TimeSeriesFold:
    """Dataclass encapsulating single fold indices and arrays for walk-forward validation."""

    fold_index: int
    train_indices: list[int]
    test_indices: list[int]
    train_data: np.ndarray
    test_data: np.ndarray


class ChronologicalSplitter:
    """Strictly chronological splitter for time series data guaranteeing no future data leakage."""

    def train_test_split(
        self,
        data: pl.Series | np.ndarray | list[float],
        test_ratio: float = 0.20,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split data into chronological train and test segments without shuffling."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        n = len(arr)
        if n < 10:
            raise ValueError("Chronological split requires at least 10 observations.")

        split_idx = int(n * (1.0 - test_ratio))
        train = arr[:split_idx]
        test = arr[split_idx:]
        return train, test

    def walk_forward_split(
        self,
        data: pl.Series | np.ndarray | list[float],
        min_train_size: int,
        horizon: int = 7,
        step: int = 7,
    ) -> list[TimeSeriesFold]:
        """Generate expanding-window folds for walk-forward validation without lookahead leakage."""
        arr = np.asarray(data if not isinstance(data, pl.Series) else data.to_numpy(), dtype=np.float64)
        n = len(arr)

        if min_train_size + horizon > n:
            raise ValueError(f"Dataset length {n} too small for min_train_size={min_train_size} + horizon={horizon}.")

        folds = []
        fold_idx = 0
        current_train_end = min_train_size

        while current_train_end + horizon <= n:
            train_idx = list(range(0, current_train_end))
            test_idx = list(range(current_train_end, current_train_end + horizon))

            folds.append(
                TimeSeriesFold(
                    fold_index=fold_idx,
                    train_indices=train_idx,
                    test_indices=test_idx,
                    train_data=arr[train_idx],
                    test_data=arr[test_idx],
                )
            )

            current_train_end += step
            fold_idx += 1

        return folds
