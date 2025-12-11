# Otium Capital Management - Project Summary

**Repository:** https://github.com/CadeNahama/Otium-Capital-Management  
**Status:** Production-Ready v1.0  
**Last Updated:** December 2025

---

## What This Project Is

**Otium Capital Management** is a quant-grade stock projection and risk analysis engine that produces probabilistic 6-month return distributions and comprehensive risk metrics. It's designed as a **decision-support tool** (not an automated trading system) that provides honest, leak-free statistics to guide investment decisions.

### Core Philosophy

- **Data Integrity First:** All data is point-in-time enforced to prevent look-ahead bias
- **Honest Evaluation:** Explicit baseline comparisons to understand true model performance
- **Decision Support:** Provides quantified insights, not automated trading signals
- **Production-Ready Infrastructure:** Clean, modular architecture suitable for real quant research

---

## What Has Been Built

### 1. Complete Data Ingestion Pipeline ✅

**Modules:**
- `data_ingest/price_loader.py` - Fetches historical OHLCV data from yfinance (Yahoo Finance)
- `data_ingest/fundamentals_loader.py` - Fetches financial statements (Income Statement, Balance Sheet, Cash Flow)
- `data_ingest/news_loader.py` - Fetches news headlines with publication dates
- `data_ingest/point_in_time_loader.py` - **CRITICAL** - Enforces temporal constraints (no look-ahead bias)
- `data_ingest/training_data_builder.py` - Orchestrates all data assembly with point-in-time enforcement

**Key Features:**
- 100% real market data (no synthetic data)
- Point-in-time enforcement: All data used at time `t` was available at time `t`
- Reporting lag enforcement: Fundamentals include 45-day delay (quarterly reports + processing)
- News filtering: Only headlines published before the as-of date are used

### 2. Feature Engineering ✅

**Price Features** (`features/price_features.py`):
- Log returns (1d, 5d, 20d)
- Annualized volatility (20d, 60d windows)
- Momentum (20d, 60d)
- RSI (14-day Relative Strength Index)
- Beta vs SPY/QQQ (60-day rolling)

**Fundamental Features** (`features/fundamental_features.py`):
- Valuation ratios (PE, PB, PS, EV/EBITDA)
- Growth rates (revenue, earnings, FCF)
- Profitability (margins, ROE, ROA)
- Financial health (debt ratios, current ratio)
- Z-scores vs 5-year history

**Sentiment Features** (`features/sentiment_features.py`):
- News count (last 30/90 days)
- Aggregate sentiment score (FinBERT NLP model or keyword-based fallback)

### 3. Machine Learning Model ✅

**Model** (`models/simple_model.py`):
- **Algorithm:** Ridge regression (L2 regularization)
- **Target:** 6-month forward return (126 trading days)
- **Features:** 7 core features (momentum_20d, momentum_60d, volatility_60d, rsi_14d, beta_60d, pe_ratio, sentiment_score)
- **Confidence Scoring:** Mahalanobis distance from training distribution (HIGH/MEDIUM/LOW buckets)

**Training Pipeline** (`models/model_trainer.py`):
- Time-series train/test split (80/20, chronological)
- Baseline comparisons (predict 0, predict mean)
- Model persistence (saves model + scaler + metadata)
- Decile analysis for evaluation
- **Truth Report generation** (comprehensive diagnostics)

**Current Performance:**
- **Test R²:** -0.0015 (slightly worse than mean - magnitude prediction has no skill)
- **Test Hit Rate:** 69.9% (vs 30% baseline - strong directional signal)
- **Decile Analysis:** Inverted signal (top bucket underperforms bottom bucket)
- **Interpretation:** Model learns mean reversion, not momentum

### 4. Risk & Simulation Engine ✅

**Risk Metrics** (`models/risk_model.py`, `risk/risk_engine.py`):
- Volatility (annualized)
- Beta (market exposure)
- Max Drawdown
- VaR (95% confidence)
- CVaR (Conditional VaR)
- Sharpe Ratio
- Skewness & Kurtosis

**Monte Carlo Simulation** (`simulation/enhanced_monte_carlo.py`):
- **Base:** Geometric Brownian Motion
- **Enhancements:**
  - Fat tails: Student's t-distribution (accounts for extreme events)
  - Jump diffusion: Sudden price shocks
- **Drift:** Blended (70% historical + 30% model prediction)
- **Output:** 10,000 simulation paths → Percentiles (5th, 25th, 50th, 75th, 95th) and probabilities

### 5. Validation & Integrity ✅

**Leakage Detection** (`validation/leakage_checker.py`):
- Validates `feature_time <= label_time`
- Checks train/test temporal ordering
- Validates fundamental reporting lag (45 days)
- Validates news publication dates
- **Raises error if leakage detected** (fails pipeline)

**Unit Tests** (`tests/test_leakage.py`):
- Tests for leakage detection with synthetic datasets

### 6. Evaluation & Metrics ✅

**Metrics Tracking** (`evaluation/metrics.py`):
- R² (coefficient of determination)
- RMSE (root mean squared error)
- Hit rate (directional accuracy)
- Baseline comparisons
- Saves metrics to JSON

**Decile Analysis** (`evaluation/decile_analysis.py`):
- Sorts predictions into 10 buckets
- Compares top vs bottom bucket realized returns
- Reveals if model learns momentum or mean reversion

**Truth Report** (`evaluation/truth_report.py`):
- Comprehensive diagnostic report after each training run
- Global metrics (R², RMSE, hit rate vs baselines)
- Detailed decile table (mean_pred, mean_actual, n_samples per bucket)
- Sub-period breakdowns (by year, by regime: pre/post 2022)
- Stability assessment (does signal direction vary by period?)
- Bottom-line signal quality assessment

### 7. Descriptive Statistics ✅

**Stats Module** (`stats/descriptive.py`):
- Snapshot (current price, market cap, 52-week range)
- Historical performance (1y/3y/5y returns)
- Valuation snapshot (PE, PB, PS, growth, quality)
- Sentiment snapshot (news count, aggregate sentiment)

### 8. Report Generation ✅

**Report Generator** (`reports/report_generator.py`):
- Creates structured Markdown reports with 7 sections:
  1. Snapshot
  2. Historical Performance & Risk
  3. Valuation & Fundamentals
  4. Sentiment & News
  5. Monte Carlo Scenarios
  6. Model Signal
  7. Auto Summary (generated commentary)

### 9. Main Pipeline ✅

**Two-Mode System** (`main_enhanced.py`):
- **TRAIN Mode:**
  1. Build training data (point-in-time enforced)
  2. Validate point-in-time constraints
  3. Check for data leakage
  4. Train Ridge model
  5. Evaluate against baselines
  6. Compute decile analysis
  7. Generate truth report
  8. Save model artifacts and metrics

- **REPORT Mode:**
  1. Load trained model
  2. Build point-in-time features for as-of date
  3. Compute descriptive statistics
  4. Calculate risk metrics
  5. Run Monte Carlo simulation
  6. Generate prediction with confidence
  7. Create Markdown report

### 10. Configuration ✅

**Config** (`config/config.yml`):
- 35 target tickers (tech, healthcare, financials, consumer, industrials, energy, emerging markets, utilities)
- Data ranges
- Model parameters
- Feature flags
- Simulation settings

---

## Current System Status

### ✅ What Works Well

- **Data Integrity:** Point-in-time enforcement prevents look-ahead bias
- **Directional Signal:** 69.9% hit rate vs 30% baseline (strong directional accuracy)
- **Comprehensive Reports:** All 7 sections populated with real data
- **Honest Evaluation:** Baselines, decile analysis, truth reports
- **Production-Ready Infrastructure:** Clean, modular, well-organized code

### ⚠️ What Needs Improvement

- **Magnitude Prediction:** R² ≈ 0 (worse than mean) - magnitude prediction has no skill
- **Signal Inversion:** Model learns mean reversion, not momentum (top bucket underperforms bottom)
- **No Walk-Forward Validation:** Don't know if signal works across different time periods
- **No Monte Carlo Calibration:** Haven't validated that scenarios match reality

---

## Goals & Next Steps

### Phase 1: Truth-Testing & Framing (CRITICAL - Do First)

#### 1. Truth Report ✅ **COMPLETED**
- Comprehensive diagnostics after each training run
- Answers "Is signal real or noise?"
- Shows stability across time periods

#### 2. Walk-Forward Backtesting 🔴 **NEXT PRIORITY**
**Status:** Placeholder exists, needs implementation

**What to build:**
- Rolling window backtest (e.g., train = first 3 years, test = next 1 year, roll 6-12 months forward)
- For each step, log: R², hit rate, decile spread
- Time-series of metrics → see when model works vs doesn't
- Generate backtest report with equity curve

**Why:** Stops you from "averaging away" the fact that model might be dead in some regimes.

**Effort:** 3-5 days

#### 3. Monte Carlo Calibration 🔴 **HIGH PRIORITY**
**Status:** Placeholder exists, needs implementation

**What to build:**
- For each historical as-of date in test periods:
  - Use only data up to that date
  - Run MC to get 6-month 5th/50th/95th percentiles
  - Compare with actual 6-month realized return
- Compute:
  - Coverage: Fraction of actuals between 5th-95th percentiles (should be ~90%)
  - Tail miss rates: How often actual < predicted 5th, > predicted 95th

**Why:** Critical if you're going to lean on this for risk sizing. If MC says "10% chance of >30% loss" but history shows 30% of outcomes are worse, you're underestimating tails.

**Effort:** 2-3 days

#### 4. Decide: Embrace Mean Reversion or Change Target 🟡
**Status:** Needs decision after Steps 2-3 complete

**Options:**

**A. Embrace Mean Reversion:**
- Explicitly treat as mean-reversion model
- High predicted return → avoid/short bias
- Low predicted return → long bias
- Document clearly in reports (don't accidentally treat as momentum)

**B. Change the Problem:**
- Predict excess return vs benchmark (instead of raw return)
- Or go to 3-month horizon (see if sign/magnitude behavior is more intuitive)
- Or move to classification: "does this beat SPY over 6 months: yes/no?"

**Why:** Changing the target label can fix weirdness without making model more complex.

**Effort:** 1-2 days

### Phase 2: Model Expansion (Only After Phase 1 Complete)

#### 5. Feature/Model Expansion 🟢
**Status:** Deferred until truth-testing complete

**What to build (only if Phase 1 shows signal is real):**
- Add 5-10 features (sector dummies, valuation z-scores, maybe one macro)
- Try small tree model with strong regularization
- Measure if: decile slope improves, R² budges above 0, classification accuracy improves

**Why:** Don't throw complexity at essentially random noise.

**Effort:** 5-7 days

**Prerequisites:**
- Walk-forward + truth report + MC calibration complete
- Clear story: "Right now, this is a weak mean-reversion/directional overlay with these limitations"

---

## How to Use the System

### Training

```bash
python main_enhanced.py --mode train
```

**Output:**
- Trained model saved to `artifacts/ridge_6m_v1.pkl`
- Metrics saved to `evaluation/results/`
- Truth report saved to `artifacts/truth_report_ridge_6m_v1.md`
- Decile analysis printed to console and saved

### Reporting

```bash
python main_enhanced.py --mode report --as-of 2025-12-05
```

**Output:**
- Markdown reports for all tickers in `reports/` directory
- One report per stock with all 7 sections

### Reviewing Truth Reports

After each training run, read `artifacts/truth_report_ridge_6m_v1.md` to answer:
- Is the signal real or noise?
- Does it work across different time periods?
- Is the decile inversion stable?
- Should I trust the hit rate?

---

## Project Structure

```
Otium-Capital-Management/
├── artifacts/              # Model outputs (gitignored)
├── backtest/
│   ├── __init__.py
│   └── walk_forward.py     # Placeholder for walk-forward backtesting
├── config/
│   └── config.yml          # Configuration (tickers, parameters)
├── data_ingest/
│   ├── __init__.py
│   ├── price_loader.py
│   ├── fundamentals_loader.py
│   ├── news_loader.py
│   ├── point_in_time_loader.py  # CRITICAL: Prevents look-ahead bias
│   └── training_data_builder.py
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── decile_analysis.py
│   ├── truth_report.py     # Comprehensive diagnostics
│   ├── monte_carlo_calibration.py  # Placeholder
│   └── results/            # Metrics JSON (gitignored)
├── features/
│   ├── __init__.py
│   ├── price_features.py
│   ├── fundamental_features.py
│   └── sentiment_features.py
├── models/
│   ├── __init__.py
│   ├── simple_model.py     # Ridge regression with confidence
│   ├── model_trainer.py    # Training pipeline
│   ├── risk_model.py
│   └── factor_model.py
├── reports/                # Generated reports (gitignored)
│   ├── __init__.py
│   └── report_generator.py
├── risk/
│   ├── __init__.py
│   └── risk_engine.py
├── simulation/
│   ├── __init__.py
│   ├── enhanced_monte_carlo.py  # Fat tails + jump diffusion
│   └── portfolio_simulator.py
├── stats/
│   ├── __init__.py
│   └── descriptive.py
├── tests/
│   ├── __init__.py
│   └── test_leakage.py
├── validation/
│   ├── __init__.py
│   └── leakage_checker.py  # Data integrity validation
├── main_enhanced.py        # Main pipeline (TRAIN/REPORT modes)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Technical Details

### Data Sources

- **Price Data:** yfinance (Yahoo Finance API) - 100% real market data
- **Fundamentals:** yfinance (company filings) - 100% real, with 45-day reporting lag
- **News:** yfinance news feed (or Finnhub if API key provided) - 100% real headlines

### Model Details

- **Algorithm:** Ridge regression (L2 regularization, α=1.0)
- **Target:** 6-month forward return (126 trading days)
- **Features:** 7 core features (standardized)
- **Confidence:** Mahalanobis distance from training distribution
- **Evaluation:** R², RMSE, hit rate vs baselines (predict 0, predict mean)

### Monte Carlo Details

- **Base:** Geometric Brownian Motion
- **Enhancements:** Fat tails (t-distribution), jump diffusion
- **Drift:** Blended (70% historical + 30% model prediction)
- **Simulations:** 10,000 paths
- **Output:** Percentiles and probabilities

### Risk Metrics

- Volatility (annualized)
- Beta (vs SPY/QQQ)
- Max Drawdown
- VaR (95% confidence)
- CVaR (Conditional VaR)
- Sharpe Ratio
- Skewness & Kurtosis

---

## Important Notes

- **This is a decision-support tool, not a production trading system**
- **Past performance does not guarantee future results**
- **Model confidence should always be considered when making decisions**
- **Always validate with out-of-sample testing before deploying capital**
- **Current model has weak magnitude prediction (R² ≈ 0) but strong directional signal (69.9% hit rate)**
- **Model learns mean reversion, not momentum - use as contrarian signal or change target**

---

## Repository

**GitHub:** https://github.com/CadeNahama/Otium-Capital-Management

**Status:** All source code committed and pushed. Generated outputs (reports, artifacts, metrics) are gitignored.

---

**Last Updated:** December 2025  
**Version:** 1.0.0

