# Enterprise Statistical Business Intelligence Platform (DS-2)

[![CI](https://github.com/rohitlavate97/enterprise-statistical-business-intelligence-platform-DS-2/actions/workflows/ci.yml/badge.svg)](https://github.com/rohitlavate97/enterprise-statistical-business-intelligence-platform-DS-2/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.0--production--release-emerald.svg)](https://github.com/rohitlavate97/enterprise-statistical-business-intelligence-platform-DS-2/tags)

An enterprise-grade, mathematically rigorous Business Intelligence & Statistical Analytics Platform built on **Polars**, **NumPy/SciPy**, **Plotly**, **Dash**, and **FastAPI**.

Designed to replace naive BI query aggregations with rigorous hypothesis testing, sample-size-aware decision making, zero-lookahead time series forecasting, real-time Welford streaming accumulators, and quasi-experimental causal inference.

---

## Key Platform Capabilities

- 📊 **Synthetic Dataset Generator**: Reproducible bit-for-bit relational dataset generator (`core/generator/`) producing 12 interconnected Parquet tables with engineered statistical ground-truth signals (+35% promo lift, weather interactions).
- ⚡ **Polars Arrow Ingestion Engine**: Zero-copy LazyFrame query plan optimization (`scan_parquet`, `explain()`) delivering $5\times$ to $20\times$ performance gains over Pandas (`pipelines/`).
- 📐 **Assumption-Checked Hypothesis Testing**: Sample-size dependent normality routing (Shapiro-Wilk vs D'Agostino-Pearson K2), Levene variance homogeneity, Welch's t, Mann-Whitney U, One-Way ANOVA, Kruskal-Wallis, Chi-Square, and Benjamini-Hochberg FDR correction (`statistics/`).
- 🎯 **Pre-Registration A/B Testing**: Power analysis sample-size calculator, two-proportion Z-tests with 95% confidence intervals, and multi-metric FDR control (`statistics/experiments/`).
- 📈 **Residual-Diagnostic Regression**: OLS linear regression with autocorrelation (Durbin-Watson), heteroskedasticity (Breusch-Pagan), residual normality (Jarque-Bera), VIF multicollinearity checks, and Logistic regression (`statistics/regression/`).
- 🔮 **Zero-Lookahead Forecasting**: Expanding-window walk-forward validation, Classical time series decomposition, ARIMA state-space models, and 95% shaded prediction intervals (`forecasting/`).
- 🌊 **$O(1)$ Real-Time Streaming Statistics**: Welford's algorithm for online incremental mean and variance accumulators, and EWMA control-chart streaming anomaly detection (`streaming/`).
- 💼 **Advanced Business Analytics**: Quantile-binned RFM customer segmentation, 80/15/5 ABC Pareto classification, log-log price elasticity of demand curves, and Difference-in-Differences (DiD) quasi-experimental promotion evaluation (`analytics/`).
- 🖥️ **Interactive Web Dashboard**: 9-module Dash interface styled with enterprise dark mode typography and plain-language chart captions (`visualization/`).
- 🚀 **FastAPI Microservices**: RESTful endpoints (`/analytics/kpis`, `/analytics/experiments/evaluate`, `/forecasting/predict`) with OpenAPI documentation (`services/`).

---

## Directory Architecture

```
.
├── config/                  # Pydantic Settings and environment configuration
├── core/
│   └── generator/           # Seeded RNG & 12-table synthetic dataset generator
├── pipelines/               # Polars LazyFrame loaders, validators, and benchmarks
├── statistics/              # Descriptive, assumption checking, hypothesis tests, A/B framework, regression
├── forecasting/             # Time series decomposition, walk-forward splits, ARIMA, Holt-Winters
├── streaming/               # Welford online accumulator, EWMA streaming anomaly detector
├── analytics/               # KPIs, Bayesian ranking, RFM, Pareto, Price Elasticity, DiD Promotion
├── visualization/           # Enterprise Plotly dark theme, dashboard builders, Dash UI web app
├── services/                # FastAPI REST API application, schemas, and endpoint routers
├── docs/                    # Architectural blueprints, benchmark results, user guides, API docs
├── tests/                   # 69-test pytest suite (100% pass rate)
├── pyproject.toml           # Package build metadata & dependencies
└── Dockerfile               # Production Docker environment configuration
```

---

## Quickstart Guide

### 1. Installation
```bash
git clone https://github.com/rohitlavate97/enterprise-statistical-business-intelligence-platform-DS-2.git
cd enterprise-statistical-business-intelligence-platform-DS-2
pip install -e .[dev]
```

### 2. Generate Synthetic Datasets
```python
from core.generator.main import SyntheticDataGenerator

generator = SyntheticDataGenerator()
paths = generator.generate_and_save()
print("Generated 12 Parquet tables:", paths.keys())
```

### 3. Run Web Dashboard
```bash
python -m visualization.app
# Open browser at http://localhost:8050
```

### 4. Run REST API Services
```bash
uvicorn services.app:app --reload --port 8000
# Open Swagger docs at http://localhost:8000/docs
```

---

## Running Test Suite

Run the full pytest suite (69 tests covering unit, integration, and master E2E pipeline):
```bash
python -m pytest
```

---

## Docker Deployment

Build and run containerized environment via Docker Compose:
```bash
docker-compose up --build
```
