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

## phase-03-data-pipeline

### commit 1 — feat: Polars LazyFrame loaders
- Implemented `pipelines/loaders.py` (`DataLoader`) supporting `scan_parquet`, query plan optimization inspection (`explain()`), and streaming execution (`collect(streaming=True)`).

### commit 2 — feat: validation & cleaning pipeline
- Implemented `pipelines/validation.py` (`DataValidator`) for key uniqueness, age bounds, monetary constraints.
- Implemented `pipelines/cleaning.py` (`DataCleaner`) for string whitespace trimming, deduplication, and ISO date casting.

### commit 3 — perf: Polars vs Pandas benchmark suite
- Implemented `pipelines/benchmarks.py` (`DataEngineBenchmark`) comparing wall-clock execution time and multithreading behavior between Polars and Pandas.

### commit 4 — docs: benchmark results write-up
- Added `docs/polars_vs_pandas_benchmarks.md` detailing empirical performance advantages of Polars, Arrow memory efficiency, SIMD parallelization, and documenting explicit boundary reasons for Pandas/Statsmodels interop.

### commit 5 — test: pipeline tests
- Added `tests/test_pipelines.py` with 100% pass rate covering loaders, query plans, validator, cleaner, and benchmark suite.

## phase-04-assumption-checking

### commit 1 — feat: descriptive statistics module
- Implemented `statistics/descriptive.py` (`DescriptiveStatistics`) computing mean, std_dev, variance, median, IQR, MAD, skewness, and Fisher kurtosis.

### commit 2 — feat: normality tests
- Implemented `statistics/assumptions/normality.py` (`NormalityChecker`) with sample-size dependent test selection (Shapiro-Wilk for $N \le 5000$, D'Agostino-Pearson K2 for $N > 5000$) returning structured decision results (`is_normal`, recommended path).

### commit 3 — feat: variance homogeneity + correlation selector
- Implemented `statistics/assumptions/homogeneity.py` (`HomogeneityChecker`) executing Levene's test for equal variances across groups.
- Implemented `statistics/assumptions/correlation.py` (`CorrelationSelector`) with automated decision tree choosing Pearson correlation for bivariate normal distributions and Spearman rank correlation for non-normal distributions.

### commit 4 — test: assumption-check validation
- Added `tests/test_assumptions.py` verifying descriptive metrics and assumption test decision branches on known normal, exponential, homoscedastic, and heteroscedastic distributions.

## phase-05-hypothesis-testing-module

### commit 1 — feat: t-test module
- Implemented `statistics/tests/ttest.py` (`TwoSampleTestEngine`) enforcing normality and equal variance checks prior to selecting Student's t, Welch's t, or Mann-Whitney U non-parametric fallback, computing Cohen's d / Rank-Biserial correlation effect sizes.

### commit 2 — feat: ANOVA module
- Implemented `statistics/tests/anova.py` (`ANOVAEngine`) comparing multiple sample groups with One-Way Parametric ANOVA or Kruskal-Wallis non-parametric fallback and post-hoc Tukey HSD pairwise comparisons.

### commit 3 — feat: chi-square module
- Implemented `statistics/tests/chisquare.py` (`ChiSquareEngine`) for 2D contingency tables, checking expected cell counts $\ge 5$, warning when low expected counts occur, and computing Cramér's V.

### commit 4 — feat: multiple-comparison correction
- Implemented `statistics/tests/corrections.py` (`MultipleComparisonCorrector`) executing Bonferroni FWER and Benjamini-Hochberg FDR adjustments.

### commit 5 — test: ground-truth validation
- Added `tests/test_hypothesis_testing.py` verifying ground-truth promotion lift (+35% volume) detection, false positive rate control ($\le 0.05$), ANOVA post-hoc Tukey, Chi-Square expected frequency warnings, and p-value corrections.

## phase-06-ab-testing-framework

### commit 1 — feat: power analysis & sample-size calculator
- Implemented `statistics/experiments/power.py` (`PowerCalculator`) for pre-registration sample size and power calculation on continuous and binary metrics.

### commit 2 — feat: test-selection engine
- Implemented `statistics/experiments/selection.py` (`ExperimentTestSelector`) routing continuous metrics through assumption-checked t-tests/Mann-Whitney U and binary conversion metrics through Two-Proportion Z-tests with confidence intervals.

### commit 3 — feat: experiment reporting
- Implemented `statistics/experiments/reporting.py` (`ExperimentReporter`) executing multi-metric experiment evaluations with Benjamini-Hochberg FDR correction.

### commit 4 — feat: experiment dashboard data layer
- Implemented `statistics/experiments/dashboard_data.py` (`ExperimentDashboardDataLoader`) preparing Polars DataFrames from evaluation reports for Plotly UI rendering.

### commit 5 — test: framework validation
- Added `tests/test_ab_testing.py` verifying sample size calculations, conversion Z-tests, multi-metric FDR correction, and dashboard data layer output.

## phase-07-regression-module

### commit 1 — feat: OLS regression
- Implemented `statistics/regression/ols.py` (`OLSRegressionEngine`) with complete residual diagnostic suite (R², Adjusted R², Durbin-Watson autocorrelation, Breusch-Pagan heteroskedasticity, Jarque-Bera residual normality).

### commit 2 — feat: multiple regression
- Implemented `statistics/regression/multiple.py` (`MultipleRegressionEngine`) calculating feature-level Variance Inflation Factor (VIF) and flagging severe multicollinearity ($VIF > 10.0$).

### commit 3 — feat: logistic regression
- Implemented `statistics/regression/logistic.py` (`LogisticRegressionEngine`) with maximum likelihood estimation, odds ratios, McFadden's Pseudo-R², and classification performance metrics (Accuracy, Precision, Recall).

### commit 4 — test: regression tests
- Added `tests/test_regression.py` verifying slope/intercept recovery on OLS, VIF multicollinearity detection on collinear inputs, and logistic regression accuracy/pseudo-R².

## phase-08-forecasting-module

### commit 1 — feat: decomposition
- Implemented `forecasting/decomposition.py` (`TimeSeriesDecomposer`) extracting trend, seasonal, and residual components.

### commit 2 — feat: chronological split utility
- Implemented `forecasting/split.py` (`ChronologicalSplitter`) providing zero-lookahead-bias chronological splits and expanding-window walk-forward validation folds.

### commit 3 — feat: ARIMA/SARIMA
- Implemented `forecasting/arima.py` (`ARIMAForecaster`) generating out-of-sample point forecasts, prediction intervals, and AIC/BIC model metrics.

### commit 4 — feat: exponential smoothing
- Implemented `forecasting/exponential_smoothing.py` (`HoltWintersForecaster`) for level, trend, and seasonal exponential smoothing predictions.

### commit 5 — feat: evaluation + intervals
- Implemented `forecasting/evaluation.py` (`ForecastEvaluator`) computing out-of-sample MAE, RMSE, MAPE, and multi-model ranking.

### commit 6 — test: lookahead-bias tests
- Added `tests/test_forecasting.py` asserting zero lookahead leakage across walk-forward folds and verifying decomposition, ARIMA, Holt-Winters, and evaluator modules.

## phase-09-streaming-statistics

### commit 1 — feat: simulated live transaction feed
- Implemented `streaming/feed.py` (`LiveTransactionFeed`) emitting real-time order ticks into a queue buffer with anomaly price spike injection.

### commit 2 — feat: online statistics
- Implemented `streaming/welford.py` (`WelfordAccumulator`) executing Welford's algorithm for $O(1)$ single-pass incremental calculation of mean, sample variance, std_dev, min, max, and running count.

### commit 3 — feat: streaming anomaly detection
- Implemented `streaming/anomaly.py` (`StreamingAnomalyDetector`) tracking EWMA control-chart limits and flagging $Z \ge 3.0$ outlier ticks in real time.

### commit 4 — feat: live dashboard data panel
- Implemented `streaming/panel.py` (`LiveDataPanel`) aggregating feed emission, Welford metrics, and active anomaly alerts for Plotly UI snapshot rendering.

### commit 5 — docs: honest scope note
- Added `docs/streaming_architecture.md` clarifying in-memory simulation scope, Welford mathematical equations, and production Kafka / Flink infrastructure requirements.

### commit 6 — test: streaming vs batch equivalence
- Added `tests/test_streaming.py` asserting Welford incremental metrics match full-batch numpy calculations within $10^{-6}$ tolerance and verifying anomaly alert generation.

## phase-10-business-analytics

### commit 1 — feat: core KPIs
- Implemented `analytics/kpis.py` (`BusinessKPICalculator`) computing Total Revenue, Net Profit, Profit Margin %, AOV, Repeat Customer Rate, and Historical CLV with clear documented formulas and caveat notes.

### commit 2 — feat: sample-size-aware ranking
- Implemented `analytics/ranking.py` (`SampleSizeAwareRanker`) executing store and regional ranking with m-estimate Bayesian shrinkage to penalize small-sample variance noise.

### commit 3 — feat: inventory & risk indicators
- Implemented `analytics/inventory_risk.py` (`InventoryRiskAnalyzer`) calculating inventory turnover ratio, SKUs below reorder point, and 5,000-trial Monte Carlo stockout risk simulation.

### commit 4 — test: KPI validation
- Added `tests/test_analytics.py` matching KPI calculations against expected hand-calculated values, testing Bayesian store ranking, and verifying Monte Carlo inventory risk outputs.

## phase-11-advanced-analytics

### commit 1 — feat: RFM & segmentation
- Implemented `analytics/segmentation.py` (`RFMSegmentationEngine`) performing Recency, Frequency, Monetary quantile scoring and segmenting customers into Champions, Loyal, Recent, At Risk, Lost.

### commit 2 — feat: ABC/Pareto analysis
- Implemented `analytics/pareto.py` (`ParetoAnalysisEngine`) classifying product portfolio into Class A (top 80% revenue), Class B (next 15%), and Class C (tail 5%).

### commit 3 — feat: price sensitivity analysis
- Implemented `analytics/price_sensitivity.py` (`PriceSensitivityAnalyzer`) fitting log-log OLS elasticity curves $\ln(Q) = \alpha + \beta \ln(P)$ to evaluate price elasticity of demand.

### commit 4 — feat: promotion impact
- Implemented `analytics/promotion_impact.py` (`PromotionImpactAnalyzer`) conducting quasi-experimental Difference-in-Differences (DiD) evaluation controlling for baseline seasonality trends.

### commit 5 — feat: store performance analysis
- Implemented `analytics/store_performance.py` (`StorePerformanceAnalyzer`) calculating Revenue/SqFt, Profit/Employee, and Rent-to-Revenue operational efficiency ratios.

### commit 6 — test: advanced analytics validation
- Added `tests/test_advanced_analytics.py` validating RFM scoring, ABC Pareto boundaries, price elasticity curve fitting, DiD causal lift, and store performance ratios.

## phase-12-visualization-layer

### commit 1 — feat: Plotly theme & base utilities
- Implemented `visualization/theme.py` with custom Slate enterprise dark theme palette and font styling.

### commit 2 — feat: Executive + Revenue dashboards
- Implemented `visualization/dashboards/executive.py` (4-indicator KPI summary cards and Store Revenue hierarchy Treemap) and `visualization/dashboards/revenue.py` (7-day rolling revenue trend and channel Sunburst).

### commit 3 — feat: Forecast + Statistical dashboards
- Implemented `visualization/dashboards/forecast.py` (shaded prediction interval bands) and `visualization/dashboards/statistical.py` (Residual Q-Q plot and category Violin distribution plot).

### commit 4 — feat: Correlation + Experiment dashboards
- Implemented `visualization/dashboards/correlation.py` (Feature correlation heatmap) and `visualization/dashboards/experiment.py` (A/B experiment FDR-adjusted confidence interval forest plot).

### commit 5 — feat: interactivity + captions
- Implemented `visualization/captions.py` (`ChartCaptionGenerator`) providing mandatory plain-language interpretation captions and common misinterpretation warnings.

### commit 6 — test: chart smoke tests
- Added `tests/test_visualization.py` asserting all 6 dashboard builders return valid `plotly.graph_objects.Figure` instances and verifying caption generator output.

## phase-13-ui-web-app

### commit 1 — feat: Dash app structure
- Implemented `visualization/app.py` (`create_dash_app`) instantiating the top-level Dash web application layout.

### commit 2 — feat: navigation & filters
- Implemented `visualization/components/filters.py` (`build_filter_panel`) creating interactive Date Range, Region, Channel, and Reset controls.

### commit 3 — feat: tabbed views
- Implemented `visualization/components/tabs.py` (`build_tabs_container`) organizing all 9 statistical and business analytical domains.

### commit 4 — feat: interactive callbacks
- Implemented `visualization/callbacks.py` (`register_callbacks`) routing reactive tab view updates and Plotly figures.

### commit 5 — docs: user guide
- Added `docs/dashboard_user_guide.md` providing a comprehensive 9-module tab tour, filter behavior guide, and statistical interpretation instructions.

### commit 6 — test: app layout smoke test
- Added `tests/test_ui.py` asserting Dash app layout initialization and component structural integrity.

## phase-14-api-services

### commit 1 — feat: FastAPI app skeleton
- Implemented `services/app.py` (`create_fastapi_app`) instantiating the FastAPI application, CORS middleware, and `/health` check.

### commit 2 — feat: Pydantic request/response schemas
- Implemented `services/schemas.py` defining type-checked Pydantic request and response models (`ForecastRequest`, `ExperimentEvaluateRequest`, `KPIResponse`).

### commit 3 — feat: API routers
- Implemented `services/routers/analytics.py` (`/analytics/kpis`, `/analytics/experiments/evaluate`) and `services/routers/forecasting.py` (`/forecasting/predict`).

### commit 4 — feat: middleware & error handling
- Implemented `services/middleware.py` (`setup_exception_handlers`) returning structured JSON error payloads for input validation and unhandled exceptions.

### commit 5 — docs: API OpenAPI docs
- Added `docs/api_documentation.md` documenting REST API endpoints, request JSON schemas, response structures, and HTTP status codes.

### commit 6 — test: API test suite
- Added `tests/test_api.py` executing FastAPI `TestClient` integration tests for 200 OK success responses and 422 input validation error handling.

## phase-15-production-hardening

### commit 1 — ci: GitHub Actions complete matrix
- Updated `.github/workflows/ci.yml` matrix testing across Python 3.11 and 3.12 versions.

### commit 2 — test: end-to-end integration suite
- Added `tests/test_e2e.py` executing master end-to-end integration test (Generator -> Loader -> Assumptions -> Hypothesis Test -> OLS Regression -> ARIMA Forecast -> Business KPIs -> Dash Visualization).

### commit 3 — docs: master README overhaul
- Overhauled `README.md` with complete architectural blueprint, mathematical capabilities, quickstart guide, testing instructions, and Docker deployment.

### commit 4 — docs: CHANGELOG final release summary
- Completed final release documentation for all 15 roadmap phases and tagged `v1.0-production-release`.














