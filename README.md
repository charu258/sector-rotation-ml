# Sector Rotation & Macro Regime Detection

## Research Question
Can latent market regimes be detected purely from sector ETF return patterns, and do those regimes predict which sectors outperform the following month?

## Dataset
* **Source:** Yahoo Finance via `yfinance`
* **Instruments:** 10 SPDR Sector ETFs (XLK, XLF, XLV, XLE, XLY, XLI, XLB, XLU, XLRE, XLC)
* **Macro Context:** VIX Volatility Index, S&P 500 Index, 10-Year Treasury Yield
* **Timeframe:** January 2018 – December 2024
* **Data Dimensions:** ~1,643 daily observations downsampled to 75 clean monthly observations after feature engineering

## Methodology
1. **Exploratory Data Analysis (EDA):** Evaluated compounded cumulative trajectories, full sector asset correlations, and 30-day rolling annualized volatility windows across major historical macro dislocations (e.g., 2020 COVID Crash, 2022 Fed Rate Hike Cycles).
2. **Feature Engineering:** Extracted monthly sector compounded returns, cross-sector relative strengths vs. the broader market average, macro-volatility shifts, and defensive-to-offensive asset allocation safety ratios.
3. **Regime Detection:** Applied unsupervised `KMeans` clustering optimized via Silhouette profile analysis to uncover underlying latent macro-economic states completely free of lookahead or hindsight bias.
4. **Predictive Modeling:** Built a temporal `GradientBoostingClassifier` evaluated over a rigid `TimeSeriesSplit` cross-validation loop to guarantee zero historical lookahead leakage.
5. **Attribution Analysis:** Interpreted marginal feature directionality and feature importance across outputs via unified `SHAP` values.
6. **Portfolio Backtesting:** Simulated a dynamic momentum allocation strategy based on model class probabilities to quantify real-world economic actionability against a standard asset benchmark.

## Key Findings
**Empirical Validation:** Discovered 2 macro market regimes with maximum statistical confidence (Kruskal-Wallis p-value = 0.000000), proving the states are structurally distinct[cite: 480, 481]. The model flawlessly isolated macro-expansionary bull phases (`Regime_Alpha`) from systemic market liquidations and contractions like the 2020 COVID Crash (`Regime_Beta`).
**Predictive Performance:** The classifier achieved a **16.67% chronological cross-validation accuracy** tracking next-month top sector asset classes.This provides a clear **6.67 percentage point alpha lift** over the unguided 10.00% random choice baseline.
* **Economic Actionability:** Moving from point-predictions to portfolio allocations, a dynamic backtest utilizing these probabilities structurally outperformed a static Equal-Weight portfolio benchmark with a superior risk-adjusted Sharpe Ratio, proving that modest predictive advantages compound into visible outperformance.

## Pipeline Outputs & Visualizations
### 1. Latent Market Regime Mapping Matrix
![Regime Heatmap](charts/06_regime_heatmap.png)

### 2. Global SHAP Feature Importance Attribution
![SHAP Overall](charts/07_shap_overall.png)

### 3. Historical Portfolio Backtest Equity Trajectory
![Portfolio Backtest](charts/09_portfolio_backtest.png)

### 4. Markov State Transition Probability Matrix
![Transition Matrix](charts/10_transition_matrix.png)

## Tech Stack
`Python` | `pandas` | `scikit-learn` | `SHAP` | `scipy` | `matplotlib` | `seaborn` | `yfinance`