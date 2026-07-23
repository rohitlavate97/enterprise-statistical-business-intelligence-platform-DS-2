# Local Execution Guide — Enterprise Statistical BI Platform

This guide provides step-by-step instructions for installing, generating data, and running the **Enterprise Statistical Business Intelligence Platform (DS-2)** locally on your machine.

---

## 📋 Prerequisites

Ensure your environment meets the following requirements:
- **Python**: Python 3.11 or Python 3.12 (Python 3.14 is also supported)
- **Git**: Installed and configured
- **Virtual Environment Tool**: `venv` (standard library) or `conda` / `poetry`
- **Docker & Docker Compose** *(Optional, for containerized execution)*

---

## 🛠️ Step 1: Clone Repository & Setup Virtual Environment

Open your terminal (PowerShell, Command Prompt, or Bash) and run:

```bash
# Clone the repository
git clone https://github.com/rohitlavate97/enterprise-statistical-business-intelligence-platform-DS-2.git
cd enterprise-statistical-business-intelligence-platform-DS-2

# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# On Windows (CMD):
.\venv\Scripts\activate.bat

# On Linux / macOS:
source venv/bin/activate
```

---

## 📦 Step 2: Install Project Dependencies

Install the platform package in editable mode along with all runtime and development dependencies:

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install project and development dependencies
pip install -e .[dev]
```

---

## 🎲 Step 3: Generate Synthetic Parquet Datasets

Before launching the web dashboard or running analytical queries, generate the 12 relational synthetic Parquet tables (`customers`, `products`, `stores`, `employees`, `orders`, `order_items`, `campaigns`, `discounts`, `returns`, `inventory`, `holidays`, `weather`):

```bash
python -c "from core.generator.main import SyntheticDataGenerator; paths = SyntheticDataGenerator().generate_and_save(); print(f'Successfully generated {len(paths)} Parquet tables!')"
```

The generated Parquet files will be stored in `data/parquet/`.

---

## 🖥️ Step 4: Run the Interactive Web Dashboard UI

Launch the Dash web application:

```bash
python -m visualization.app
```

### Accessing the Dashboard:
- Open your browser and navigate to: **`http://localhost:8050`**
- **Dashboard Features**:
  - 9 Tabbed Modules: *Executive Overview*, *Revenue Analytics*, *Assumption Checking*, *Hypothesis Testing*, *A/B Experimentation*, *Regression Diagnostics*, *Time Series Forecasting*, *Streaming Statistics*, and *Business Analytics*.
  - Global Reactive Filter Panel (*Date Range Picker*, *Region Multi-select*, *Channel Toggles*).
  - Plain-language statistical interpretation captions and prediction interval bands.

---

## 🚀 Step 5: Run REST API Microservices

Launch the FastAPI microservice for programmatic REST API access:

```bash
uvicorn services.app:app --reload --host 0.0.0.0 --port 8000
```

### Accessing API Endpoints & OpenAPI Documentation:
- **Interactive Swagger UI**: **`http://localhost:8000/docs`**
- **ReDoc Documentation**: **`http://localhost:8000/redoc`**
- **Health Check Endpoint**: `GET http://localhost:8000/health`
- **KPI Endpoint**: `POST http://localhost:8000/analytics/kpis`
- **A/B Experiment Endpoint**: `POST http://localhost:8000/analytics/experiments/evaluate`
- **Forecasting Endpoint**: `POST http://localhost:8000/forecasting/predict`

---

## 🌊 Step 6: Test Real-Time Streaming Simulation

To run a standalone simulation tick of Welford's algorithm online accumulator and EWMA control-chart streaming anomaly detector:

```python
from streaming.panel import LiveDataPanel

# Instantiate live data panel
panel = LiveDataPanel(seed=42)

# Advance streaming clock by 50 ticks
snapshot = panel.tick(count=50, anomaly_rate=0.08)

print(f"Total Processed Transactions: {snapshot.summary.count}")
print(f"Running Welford Mean: ${snapshot.summary.mean:.2f}")
print(f"Running Welford Std Dev: ${snapshot.summary.std_dev:.2f}")
print(f"Active EWMA Anomaly Alerts Flagged: {len(snapshot.active_alerts)}")
```

---

## 🧪 Step 7: Run Complete Test Suite

Execute all 69 unit, integration, and master end-to-end (E2E) pipeline tests:

```bash
python -m pytest
```

To run with verbose output and coverage report:
```bash
python -m pytest -v --cov=.
```

---

## 🐳 Option 8: Run via Docker & Docker Compose

If you prefer containerized deployment, run the entire platform using Docker:

```bash
# Build and launch containers in the background
docker-compose up --build -d

# View running logs
docker-compose logs -f
```

- **Dashboard**: `http://localhost:8050`
- **REST API**: `http://localhost:8000/docs`
