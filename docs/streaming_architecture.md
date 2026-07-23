# Real-Time & Streaming Statistics Architecture

## Scope Note & Production Clarification

> **Honest Scope Clarification**: The streaming statistical engine in `streaming/` is implemented as an **in-memory, near-real-time simulation layer** for demonstration and prototyping purposes. While the mathematical algorithms (Welford's incremental mean/variance, EWMA control charts) are 100% production-grade and exact, a full production deployment at scale requires dedicated distributed streaming infrastructure.

---

## Technical Architecture

### 1. Incremental Online Algorithms vs. Batch Recomputation
Traditional BI dashboards execute heavy $O(N)$ SQL `SELECT AVG(amount), VAR_SAMP(amount) FROM transactions` queries on every tick. At enterprise scale (millions of records), this causes massive database load and latency.

This platform implements **Welford's Algorithm**, an $O(1)$ time and $O(1)$ memory algorithm:
$$\mu_n = \mu_{n-1} + \frac{x_n - \mu_{n-1}}{n}$$
$$M_{2,n} = M_{2,n-1} + (x_n - \mu_{n-1})(x_n - \mu_n)$$
$$s^2_n = \frac{M_{2,n}}{n - 1}$$

This guarantees exact floating-point equivalence to full-batch recomputation without keeping historical raw events in RAM.

### 2. Streaming Anomaly Detection (EWMA Control Chart)
Exponentially Weighted Moving Average (EWMA) tracks recent baseline shifts and flags statistical outliers ($Z \ge 3.0$) in $O(1)$ time:
$$Z_t = \frac{x_t - \mu_{\text{EWMA}}}{\sigma_{\text{EWMA}}}$$

---

## Production Deployment Requirements (What Kafka / Flink Would Add)

In a live enterprise environment at Amazon or Uber, the following components would replace the simulated feed:
1. **Ingestion Message Broker**: **Apache Kafka** or **RabbitMQ** for distributed partitioning and persistent event streaming.
2. **Stream Processing Engine**: **Apache Flink** or **Spark Streaming** for stateful windowed aggregations, exactly-once processing guarantees, and out-of-order event handling via event-time watermarks.
3. **Low-Latency Serving Store**: **Redis** or **ClickHouse** to serve live dashboard panels under $10\text{ms}$ query latency.
