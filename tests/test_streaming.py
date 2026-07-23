"""Unit tests verifying streaming components and Welford incremental vs batch equivalence."""

import numpy as np
import pytest
from streaming.anomaly import StreamingAnomalyDetector
from streaming.feed import LiveTransactionFeed
from streaming.panel import LiveDataPanel
from streaming.welford import WelfordAccumulator


def test_welford_vs_batch_equivalence() -> None:
    """Assert Welford incremental mean and variance match full batch calculation to within 1e-6 tolerance."""
    rng = np.random.default_rng(42)
    data = rng.normal(loc=150.0, scale=35.0, size=1000)

    accumulator = WelfordAccumulator()
    for val in data:
        accumulator.update(float(val))

    summary = accumulator.get_summary()

    # Batch numpy calculation
    expected_mean = float(np.mean(data))
    expected_var = float(np.var(data, ddof=1))
    expected_std = float(np.std(data, ddof=1))
    expected_min = float(np.min(data))
    expected_max = float(np.max(data))

    assert summary.count == 1000
    assert summary.mean == pytest.approx(expected_mean, abs=1e-6)
    assert summary.variance == pytest.approx(expected_var, abs=1e-6)
    assert summary.std_dev == pytest.approx(expected_std, abs=1e-6)
    assert summary.min_val == pytest.approx(expected_min, abs=1e-6)
    assert summary.max_val == pytest.approx(expected_max, abs=1e-6)


def test_live_transaction_feed() -> None:
    """Validate live transaction feed batch generation and anomaly injection."""
    feed = LiveTransactionFeed(seed=42)
    batch = feed.emit_batch(count=50, anomaly_rate=0.10)

    assert len(batch) == 50
    assert any(tx.is_anomalous for tx in batch)


def test_streaming_anomaly_detector() -> None:
    """Validate EWMA streaming anomaly detector flags large spikes."""
    detector = StreamingAnomalyDetector(alpha=0.10, z_threshold=3.0)
    feed = LiveTransactionFeed(seed=42)

    # Prime EWMA baseline with normal transactions
    for _ in range(50):
        tx_normal = feed.generate_single_tick(inject_anomaly=False)
        detector.process_transaction(tx_normal)

    # Process massive anomaly spike ($5,000)
    tx_spike = feed.generate_single_tick(inject_anomaly=True)
    alert = detector.process_transaction(tx_spike)

    assert alert is not None
    assert alert.z_score > 3.0
    assert alert.severity in ("WARNING", "CRITICAL")


def test_live_data_panel() -> None:
    """Validate LiveDataPanel tick updates and snapshot payload."""
    panel = LiveDataPanel(seed=42)
    snapshot = panel.tick(count=20)

    assert snapshot.summary.count == 20
    assert len(snapshot.recent_transactions) == 20
    assert snapshot.tps == 20.0
