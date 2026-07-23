"""Online incremental statistics using Welford's algorithm."""

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class StreamingSummary:
    """Dataclass encapsulating current running state of streaming statistics."""

    count: int
    mean: float
    variance: float
    std_dev: float
    min_val: float
    max_val: float
    sum_val: float


class WelfordAccumulator:
    """Numerically stable incremental online statistics accumulator implementing Welford's algorithm."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.M2: float = 0.0  # Sum of squared differences from current mean
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")
        self.sum_val: float = 0.0

    def update(self, x: float) -> None:
        """Update running statistics with a single new incoming numeric observation."""
        self.count += 1
        self.sum_val += x

        if x < self.min_val:
            self.min_val = x
        if x > self.max_val:
            self.max_val = x

        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self) -> float:
        """Calculate current sample variance (ddof=1)."""
        if self.count < 2:
            return 0.0
        return self.M2 / (self.count - 1)

    @property
    def std_dev(self) -> float:
        """Calculate current sample standard deviation."""
        return float(np.sqrt(self.variance))

    def get_summary(self) -> StreamingSummary:
        """Return a snapshot of current streaming metrics."""
        return StreamingSummary(
            count=self.count,
            mean=self.mean,
            variance=self.variance,
            std_dev=self.std_dev,
            min_val=self.min_val if self.count > 0 else 0.0,
            max_val=self.max_val if self.count > 0 else 0.0,
            sum_val=self.sum_val,
        )
