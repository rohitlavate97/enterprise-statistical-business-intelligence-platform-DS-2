"""Streaming Anomaly Detector using Exponentially Weighted Moving Average (EWMA) & Control-Charts."""

from dataclasses import dataclass
from typing import Any
import numpy as np
from streaming.feed import StreamingTransaction


@dataclass
class AnomalyAlert:
    """Dataclass encapsulating a flagged streaming anomaly alert."""

    transaction_id: str
    timestamp: float
    value: float
    ewma_mean: float
    ewma_std: float
    z_score: float
    threshold: float
    severity: str


class StreamingAnomalyDetector:
    """Real-time streaming anomaly detector implementing EWMA control-chart limits."""

    def __init__(self, alpha: float = 0.10, z_threshold: float = 3.0) -> None:
        self.alpha = alpha  # EWMA smoothing factor
        self.z_threshold = z_threshold
        self.ewma_mean: float | None = None
        self.ewma_var: float = 0.0

    def process_transaction(self, tx: StreamingTransaction) -> AnomalyAlert | None:
        """Process incoming live transaction tick, update EWMA control chart, and flag anomalies."""
        val = tx.total_amount

        if self.ewma_mean is None:
            self.ewma_mean = val
            self.ewma_var = 1.0
            return None

        ewma_std = float(np.sqrt(self.ewma_var)) if self.ewma_var > 0 else 1.0
        z_score = float((val - self.ewma_mean) / ewma_std)

        # Update EWMA mean and variance for next tick
        delta = val - self.ewma_mean
        self.ewma_mean += self.alpha * delta
        self.ewma_var = (1.0 - self.alpha) * (self.ewma_var + self.alpha * delta**2)

        if abs(z_score) >= self.z_threshold:
            severity = "CRITICAL" if abs(z_score) > 5.0 else "WARNING"
            return AnomalyAlert(
                transaction_id=tx.transaction_id,
                timestamp=tx.timestamp,
                value=val,
                ewma_mean=self.ewma_mean,
                ewma_std=ewma_std,
                z_score=z_score,
                threshold=self.z_threshold,
                severity=severity,
            )

        return None
