"""Simulated live transaction feed emitting synthetic order records into a real-time buffer."""

import queue
import time
from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class StreamingTransaction:
    """Dataclass encapsulating a live streaming transaction record."""

    transaction_id: str
    timestamp: float
    store_id: str
    customer_id: str
    total_amount: float
    is_anomalous: bool = False


class LiveTransactionFeed:
    """Simulated background transaction feed emitting orders at a configurable rate (ticks/sec)."""

    def __init__(self, seed: int = 42, buffer_capacity: int = 1000) -> None:
        self.rng = np.random.default_rng(seed)
        self.buffer: queue.Queue[StreamingTransaction] = queue.Queue(maxsize=buffer_capacity)
        self._tx_counter = 1

    def generate_single_tick(self, inject_anomaly: bool = False) -> StreamingTransaction:
        """Generate a single live transaction event, with optional anomalous spike injection."""
        tx_id = f"STREAM-TX-{self._tx_counter:08d}"
        self._tx_counter += 1

        store_id = f"STR-{self.rng.integers(1, 51):03d}"
        cust_id = f"CUST-{self.rng.integers(1, 10001):06d}"

        if inject_anomaly:
            # Huge anomalous price spike ($2,500 - $10,000)
            amount = float(np.round(self.rng.uniform(2500.0, 10000.0), 2))
            is_anom = True
        else:
            # Regular order amount ($15 - $250)
            amount = float(np.round(self.rng.exponential(scale=45.0) + 15.0, 2))
            is_anom = False

        tx = StreamingTransaction(
            transaction_id=tx_id,
            timestamp=time.time(),
            store_id=store_id,
            customer_id=cust_id,
            total_amount=amount,
            is_anomalous=is_anom,
        )

        if not self.buffer.full():
            self.buffer.put(tx)

        return tx

    def emit_batch(self, count: int = 50, anomaly_rate: float = 0.02) -> list[StreamingTransaction]:
        """Emit a batch of live transactions into the buffer."""
        emitted = []
        for _ in range(count):
            is_anom = self.rng.random() < anomaly_rate
            tx = self.generate_single_tick(inject_anomaly=is_anom)
            emitted.append(tx)
        return emitted
