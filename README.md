# Otium Capital Management

A quant-grade stock projection and risk analysis engine that produces probabilistic 6-month return distributions and comprehensive risk metrics for decision support.

## What We're Building

This is a **decision-support tool** (not an automated trading system) that provides honest, leak-free statistics to guide investment decisions. The system ingests real market data (prices, fundamentals, news), builds predictive models, and generates comprehensive reports with:

- **Probabilistic return distributions** (5th/50th/95th percentiles)
- **Risk metrics** (volatility, beta, VaR, CVaR, drawdowns)
- **ML predictions** with confidence scoring
- **Monte Carlo scenarios** with fat tails and jump diffusion
- **Structured reports** ready for investment analysis

**Key Philosophy:** We prioritize data integrity and honest evaluation over complex models. All data is point-in-time enforced to prevent look-ahead bias, and we explicitly compare against baselines to understand true model performance.

## Features

- **Point-in-Time Data Integrity**: All data loading enforces strict temporal ordering to prevent look-ahead bias
- **Descriptive Analytics**: Historical performance, risk metrics, valuation snapshots, sentiment analysis
- **Monte Carlo Simulation**: Enhanced simulator with fat tails and jump diffusion for realistic scenarios
- **ML Predictions**: Ridge regression model with confidence scoring and baseline comparisons
- **Risk Metrics**: Volatility, beta, drawdowns, VaR, CVaR, Sharpe ratio, skewness, kurtosis
- **Structured Reports**: Markdown reports with all sections (snapshot, history, valuation, risk, predictions)
- **Walk-Forward Backtesting**: Rolling window validation with proper train/test separation across time periods
- **Monte Carlo Calibration**: Validates that predicted percentiles match realized outcomes

## Installation

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure the project**:
   - Edit `config/config.yml` to set your target tickers and parameters
   - Currently configured for 35 stocks across tech, healthcare, financials, consumer, industrials, energy, and emerging markets

## Usage

The pipeline has four modes: **TRAIN**, **REPORT**, **BACKTEST**, and **CALIBRATION**.

### Train Mode

Train the model on historical data:

```bash
python main_enhanced.py --mode train
```

This will:
1. Build training data (point-in-time enforced)
2. Run leakage checks (fails if leakage detected)
3. Train Ridge regression model
4. Evaluate against baselines (predict 0, predict mean)
5. Save model artifacts and metrics

### Report Mode

Generate reports for specific tickers:

```bash
python main_enhanced.py --mode report --as-of 2025-12-05
```

This will:
1. Load trained model and metrics
2. Build point-in-time features for the as-of date
3. Compute descriptive stats, risk metrics, Monte Carlo scenarios
4. Generate Markdown report for each ticker

Reports are saved to the `reports/` directory.

### Backtest Mode

Run walk-forward backtesting to validate model performance across time periods:

```bash
python main_enhanced.py --mode backtest
```

This will:
1. Create rolling train/test splits (configurable in `config.yml`)
2. Train a model on each training period
3. Evaluate predictions on each test period
4. Generate a comprehensive backtest report with period-by-period metrics

The backtest report includes:
- Overall performance metrics (R², hit rate, decile spread)
- Period-by-period breakdown
- Decile analysis across all periods
- Stability assessment

Backtest reports are saved to `artifacts/backtest_report.md`.

### Calibration Mode

Validate Monte Carlo simulation calibration by comparing predicted percentiles with actual outcomes:

```bash
python main_enhanced.py --mode calibration
```

This will:
1. Sample historical dates (monthly by default)
2. Run Monte Carlo simulation for each date (using only data available at that time)
3. Compare predicted 5th/95th percentiles with actual realized returns
4. Generate calibration statistics and report

The calibration report shows:
- Coverage rates (how often actuals fall within predicted bands)
- Tail miss rates (how often actuals exceed predicted extremes)
- Calibration errors vs expected (5% below 5th, 5% above 95th, 90% within 5-95)
- Assessment of calibration quality

Calibration reports are saved to `artifacts/calibration_report.md`.

## Project Structure

```
/project_root
    /config
        config.yml              # Configuration
    /data_ingest
        price_loader.py         # Price data
        fundamentals_loader.py  # Financial statements
        news_loader.py          # News headlines
        point_in_time_loader.py # Point-in-time data loader
        training_data_builder.py # Training data builder
    /features
        price_features.py       # Price-based features
        fundamental_features.py # Fundamental features
        sentiment_features.py   # Sentiment features
    /models
        simple_model.py         # Ridge regression model
        model_trainer.py        # Model training pipeline
        risk_model.py           # Risk metrics
        factor_model.py         # Factor exposures
    /simulation
        enhanced_monte_carlo.py # Enhanced Monte Carlo
        portfolio_simulator.py  # Portfolio simulation
    /stats
        descriptive.py          # Descriptive statistics
    /risk
        risk_engine.py          # Risk calculations
    /reports
        report_generator.py     # Markdown report generation
    /validation
        leakage_checker.py      # Data leakage detection
    /evaluation
        metrics.py              # Performance metrics
    /backtest
        walk_forward.py         # Walk-forward validation
    /tests
        test_leakage.py         # Leakage detection tests
    main_enhanced.py            # Main pipeline (TRAIN/REPORT modes)
    requirements.txt
    README.md
```

## Configuration

Edit `config/config.yml` to customize:
- **Tickers**: Target stocks
- **Data Range**: Historical data dates
- **Model Settings**: ML enabled, volatility windows
- **Feature Flags**: Fundamentals, sentiment enabled
- **Simulation**: Monte Carlo parameters, fat tails, jump diffusion
- **Backtest**: Walk-forward settings (train/test months, retrain frequency)
- **Calibration**: Number of test dates for MC calibration
- **Output**: Reports directory, artifacts directory

## Technical Details

### Data Integrity

- All data loading goes through `point_in_time_loader.py`
- Leakage checker validates `feature_time <= label_time`
- Fundamentals include reporting lag (quarterly + 45 days)
- News sentiment only uses headlines published before the as-of date

### Model

- **Algorithm**: Ridge regression (L2 regularization)
- **Target**: 6-month forward return (126 trading days)
- **Features**: Momentum, volatility, RSI, beta, valuation, sentiment
- **Confidence**: Mahalanobis distance from training distribution
- **Evaluation**: R², RMSE, directional hit rate vs baselines

### Monte Carlo

- **Base**: Geometric Brownian Motion
- **Enhancements**: Fat tails (t-distribution), jump diffusion
- **Drift**: Blended (70% historical + 30% model prediction)
- **Output**: Percentiles (5th, 25th, 50th, 75th, 95th) and scenario probabilities

### Risk Metrics

- **Volatility**: Annualized rolling standard deviation
- **Beta**: Market exposure (vs SPY/QQQ)
- **Max Drawdown**: Largest peak-to-trough decline
- **VaR/CVaR**: Value at Risk and Conditional VaR (95% confidence)
- **Sharpe Ratio**: Risk-adjusted return
- **Skewness/Kurtosis**: Distribution shape

## Report Structure

Each generated report includes:

1. **Snapshot**: Current price, market cap, 52-week range
2. **Historical Performance & Risk**: Returns, volatility, drawdowns, VaR
3. **Valuation & Fundamentals**: PE, PB, PS, growth, quality metrics
4. **Sentiment & News**: News count, aggregate sentiment (last 30 days)
5. **Monte Carlo Scenarios**: 6-month price distribution and probabilities
6. **Model Signal**: Expected return, confidence level, top drivers
7. **Auto Summary**: Generated commentary

## Notes

- This is a research/decision-support tool, not a production trading system
- Past performance does not guarantee future results
- Model confidence should always be considered when making decisions
- Always validate with out-of-sample testing before deploying capital
