# Changelog

All notable changes to this project are documented in this file, in commit order,
grouped by phase branch.

## phase-01-project-setup

### commit 1 — chore: init repo structure & pyproject.toml
- Scaffolded top-level package layout: `config/ core/ analytics/ statistics/ forecasting/ streaming/ visualization/ services/ pipelines/`, with `statistics/` split into `tests/ assumptions/ experiments/` subpackages.
- Added `pyproject.toml` (setuptools build backend, runtime deps: Polars, Plotly, SciPy, Statsmodels, NumPy, Pandas, Pydantic/Pydantic Settings, PyYAML; dev deps: Pytest, Ruff, Black, MyPy, pre-commit).
- Added `.gitignore` excluding generated datasets, `.env`, virtual environments, and build artifacts.
- Added `docs/architecture.md` describing the directory layout.
- Added `tests/test_project_structure.py` as a scaffolding smoke test.

### commit 2 — chore: pre-commit hooks
- Added `.pre-commit-config.yaml` to wire up `ruff`, `black`, and `mypy` to mirror CI.
- Configured hooks for trailing whitespace, end-of-file fixer, yaml checks, and large files.

### commit 3 — ci: GitHub Actions skeleton
- Added `.github/workflows/ci.yml` for CI on push/PR to `main`.
- Configured steps for checkout, python setup, dependency installation (`pip install -e .[dev]`), and running `black`, `ruff`, `mypy`, and `pytest`.

### commit 4 — chore: Dockerfile + docker-compose.yml
- Added `Dockerfile` based on `python:3.12-slim` to provide a reproducible runtime/dev environment.
- Added `docker-compose.yml` to mount the local workspace, expose standard ports (8000, 8050), and run tests by default.

### commit 5 — docs: README + branching convention + CHANGELOG.md init
- Overhauled `README.md` to document the strict `phase-*` branching model and provide Docker setup instructions.
- Formally completed Phase 1 (Project Setup).

## phase-02-synthetic-data-generator

### commit 1 — feat: seeded RNG core + config
- Implemented `config/settings.py` (Pydantic Settings for data volume, dates, output path, seed).
- Added `core/generator/seed.py` (`SeededRNG` wrapper around `numpy.random.default_rng` for bit-for-bit reproducibility).

### commit 2 — feat: dimension tables
- Implemented `core/generator/dimensions.py` for Customers, Products, Stores, Employees with realistic demography, category pricing, and store types.

### commit 3 — feat: calendar tables
- Implemented `core/generator/calendar.py` for Holiday Calendar (national & promo holidays) and Daily Weather (sinusoidal seasonal temperature waves per region).

### commit 4 — feat: transactional tables
- Implemented `core/generator/transactions.py` with engineered ground-truth statistical signals:
  - +35% promo demand lift ($p < 0.001$).
  - Weather temperature interactions (+40% beverage demand when temp > 85°F).
  - Customer segment purchasing power differences.

### commit 5 — feat: remaining tables
- Implemented `core/generator/tables.py` for Marketing Campaigns, Discounts, Returns, Inventory.
- Added main orchestrator `core/generator/main.py` (`SyntheticDataGenerator`) to generate all 12 tables and save as Parquet.

### commit 6 — docs: data-generating process doc
- Added `docs/data_generation_process.md` detailing relational schemas, distributions, parameters, engineered ground-truth relationships, and statistical validation expectations.

### commit 7 — test: generator reproducibility tests
- Added `tests/test_generator.py` testing seed reproducibility, table schema integrity, ground-truth promo lift presence, and Parquet file serialization.

