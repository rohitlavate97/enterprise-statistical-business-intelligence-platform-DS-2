"""Real-Time Dashboard Data Panel connecting feed, Welford accumulator, and anomaly detector."""

from dataclasses import dataclass
from typing import Any
import polars as pl
from streaming.anomaly import AnomalyAlert, StreamingAnomalyDetector
from streaming.feed import LiveTransactionFeed, StreamingTransaction
from streaming.welford import StreamingSummary, WelfordAccumulator


@dataclass
class LivePanelSnapshot:
    """Dataclass encapsulating live streaming snapshot for dashboard UI rendering."""

    summary: StreamingSummary
    recent_transactions: list[dict[str, Any]]
    active_alerts: list[AnomalyAlert]
    tps: float  # Transactions per second


class LiveDataPanel:
    """Manages real-time streaming pipeline state for dashboard visualization."""

    def __init__(self, seed: int = 42) -> None:
        self.feed = LiveTransactionFeed(seed=seed)
        self.accumulator = WelfordAccumulator()
        self.detector = StreamingAnomalyDetector()
        self.alerts: list[AnomalyAlert] = []
        self.recent_txs: list[StreamingTransaction] = []

    def tick(self, count: int = 10, anomaly_rate: float = 0.05) -> LivePanelSnapshot:
        """Advance streaming clock by count ticks, processing events and updating metrics."""
        emitted = self.feed.emit_batch(count=count, anomaly_rate=anomaly_rate)

        for tx in emitted:
            self.accumulator.update(tx.total_amount)
            self.recent_txs.append(tx)
            
            alert = self.detector.process_transaction(tx)
            if alert is not None:
                self.alerts.append(alert)

        # Keep recent transaction buffer bounded at 100
        if len(self.recent_txs) > 100:
            self.recent_txs = self.recent_txs[-100:]

        summary = self.accumulator.get_summary()

        tx_dicts = [
            {
                "tx_id": t.transaction_id,
                "timestamp": t.timestamp,
                "store_id": t.store_id,
                "amount": t.total_amount,
                "is_anomalous": t.is_anomalous,
            }
            for t in self.recent_txs[-20:]
        ]

        return LivePanelSnapshot(
            summary=summary,
            recent_transactions=tx_dicts,
            active_alerts=self.alerts[-10:],
            tps=float(count),
        )
