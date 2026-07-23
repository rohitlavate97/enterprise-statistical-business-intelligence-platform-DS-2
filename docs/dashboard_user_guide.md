# Interactive Web Dashboard User Guide

## Overview

The **Enterprise Statistical Business Intelligence Platform Web Dashboard** provides an interactive UI built on Dash and Plotly. It unifies high-throughput data processing, rigorous hypothesis testing, time series forecasting, and real-time streaming analytics in a dark-mode interface.

---

## Navigation & Module Tour

The dashboard is structured into 9 analytical tabs:

1. **Executive Overview**: High-level KPI indicator cards (Total Revenue, Net Profit, Margin %, AOV) and regional hierarchy Treemaps.
2. **Revenue Analytics**: Daily revenue trend lines with 7-day moving averages and sales channel/promotional Sunburst charts.
3. **Statistical Assumption Checking**: Distribution histograms, Q-Q plots, Shapiro-Wilk/D'Agostino normality decisions, and Levene variance homogeneity tests.
4. **Hypothesis Testing Engine**: Automated decision-tree routing for Student's t, Welch's t, Mann-Whitney U, One-Way ANOVA, Kruskal-Wallis, and Chi-Square contingency tests.
5. **A/B Experimentation Framework**: Pre-registration power analysis calculator, two-proportion Z-tests, and Benjamini-Hochberg FDR-adjusted forest plots.
6. **Regression Diagnostics**: OLS linear regression, feature VIF multicollinearity checks, and Logistic regression classification metrics.
7. **Time Series Forecasting**: Classical decomposition, ARIMA out-of-sample point forecasts, and 95% shaded prediction interval bands.
8. **Real-Time Streaming Statistics**: Live simulated transaction tick feed, Welford's algorithm $O(1)$ accumulators, and EWMA control-chart anomaly alerts.
9. **Advanced Business Analytics**: Quantile-binned RFM customer segmentation, 80/15/5 ABC Pareto classification, log-log price elasticity curves, and quasi-experimental Difference-in-Differences promotion evaluation.

---

## Global Filter Controls

Located at the top of the dashboard, global filter controls reactively filter data across all tabs:
- **Date Range Picker**: Filter transactional data by start and end dates.
- **Region Dropdown**: Filter metrics by geographical region (North, South, East, West).
- **Sales Channel Checkboxes**: Toggle between In-Store and Online sales channels.
- **Reset Filters Button**: Restore default global filter selections.

---

## How to Interpret Statistical Visualizations

> [!IMPORTANT]
> **Prediction Interval Bands**: Shaded prediction interval bands on forecasting charts show the expected bounds for future individual values given historical volatility. They do NOT represent a single exact prediction.
>
> **FDR-Adjusted P-Values**: In A/B experimentation, p-values are adjusted using the Benjamini-Hochberg procedure to control False Discovery Rate across multiple metric evaluations.
