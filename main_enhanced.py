"""
Main pipeline with TRAIN and REPORT modes.
Clean separation: training logic vs reporting logic.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional
import logging
import yaml

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data_ingest.training_data_builder import build_training_data, validate_point_in_time
from validation.leakage_checker import LeakageChecker
from models.model_trainer import train_ridge_model, load_ridge_model_and_metadata
from evaluation.metrics import load_metrics
from reports.report_generator import generate_stock_report
from stats.descriptive import (
    compute_snapshot,
    compute_history_stats,
    compute_valuation_snapshot,
    compute_sentiment_snapshot
)
from risk.risk_engine import compute_risk_stats, run_monte_carlo
from backtest.walk_forward import WalkForwardBacktest
from evaluation.monte_carlo_calibration import (
    run_monte_carlo_calibration,
    save_calibration_results,
    generate_calibration_report
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_train(config: dict) -> None:
    """
    TRAIN MODE: Build data, check leakage, train model, log metrics.
    
    Args:
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("TRAIN MODE: Building training data and training model")
    logger.info("=" * 80)
    
    # 1. Build training data (point-in-time enforced)
    logger.info("Step 1: Building training data (point-in-time)...")
    news_api_config = config.get('apis', {}).get('news_api', {})
    news_api_key = news_api_config.get('key') if news_api_config.get('enabled', False) else None
    news_provider = news_api_config.get('provider', 'finnhub')
    
    features_df, labels_series, metadata = build_training_data(
        tickers=config['tickers']['primary'],
        start_date=config['data']['start_date'],
        end_date=config['data'].get('end_date'),
        horizon_days=int(config['projection']['horizon_months'] * 252 / 12),
        benchmark_tickers=config['tickers'].get('benchmark', []),
        news_api_key=news_api_key,
        news_provider=news_provider
    )
    
    logger.info(f"Built training data: {len(features_df)} samples, {len(features_df.columns)} features")
    
    # 2. Validate point-in-time (logging only)
    logger.info("Step 2: Validating point-in-time data...")
    validate_point_in_time(features_df, labels_series, n_samples=10)
    
    # 3. Check for leakage (will raise if found)
    logger.info("Step 3: Checking for data leakage...")
    leakage_checker = LeakageChecker(fail_on_leakage=True)
    leakage_checker.assert_no_leakage(features_df, labels_series)
    logger.info("✓ No leakage detected")
    
    # 4. Train model
    logger.info("Step 4: Training Ridge model...")
    model_name = config.get('model_name', 'ridge_6m_v1')
    artifacts_dir = config.get('artifacts_dir', 'artifacts')
    
    model, metrics = train_ridge_model(
        features_df,
        labels_series,
        model_name=model_name,
        alpha=config.get('models', {}).get('ridge_alpha', 1.0),
        test_size=0.2,  # 80/20 train/test split
        save_path=f"{artifacts_dir}/{model_name}.pkl"
    )
    
    logger.info("=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Model: {model_name}")
    logger.info(f"Test R²: {metrics.get('test_r2', 0):.4f}")
    logger.info(f"Test Hit Rate: {metrics.get('test_hit_rate', 0)*100:.1f}%")
    logger.info(f"Baseline Hit Rate: {metrics.get('baseline_zero_hit_rate', 0.5)*100:.1f}%")
    logger.info(f"Metrics saved to: {artifacts_dir}/")
    logger.info("=" * 80)


def run_report(config: dict) -> None:
    """
    REPORT MODE: Load model, compute features, generate reports.
    
    Args:
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("REPORT MODE: Generating stock reports")
    logger.info("=" * 80)
    
    # 1. Load model and metrics
    model_name = config.get('model_name', 'ridge_6m_v1')
    artifacts_dir = config.get('artifacts_dir', 'artifacts')
    model_path = f"{artifacts_dir}/{model_name}.pkl"
    reports_dir = config.get('reports_dir', 'reports')
    as_of_date = config.get('as_of_date', None)
    
    if as_of_date is None:
        from datetime import datetime
        as_of_date = datetime.now().strftime('%Y-%m-%d')
    
    logger.info(f"Loading model from {model_path}...")
    try:
        model, model_metadata = load_ridge_model_and_metadata(model_path)
        logger.info(f"✓ Model loaded: {len(model.feature_names)} features")
    except Exception as e:
        logger.error(f"Could not load model: {e}")
        logger.error("Run TRAIN mode first: python main_enhanced.py --mode train")
        return
    
    # Load metrics
    from evaluation.metrics import load_metrics
    model_metrics = load_metrics(model_name=model_name, metrics_dir=artifacts_dir)
    
    if model_metrics is None:
        logger.warning("No metrics found - using defaults")
        model_metrics = {
            'r2': 0.0,
            'hit_rate': 0.5,
            'baseline_hit_rate': 0.5
        }
    
    # 2. Generate report for each ticker
    tickers = config['tickers']['primary']
    horizon_days = int(config['projection']['horizon_months'] * 252 / 12)
    
    for ticker in tickers:
        logger.info(f"\nProcessing {ticker}...")
        
        try:
            # Compute descriptive stats
            snapshot = compute_snapshot(ticker, as_of=as_of_date)
            history_stats = compute_history_stats(ticker, as_of=as_of_date)
            risk_stats = compute_risk_stats(
                ticker,
                as_of=as_of_date,
                benchmark_tickers=config['tickers'].get('benchmark', [])
            )
            valuation_snapshot = compute_valuation_snapshot(ticker, as_of=as_of_date)
            sentiment_snapshot = compute_sentiment_snapshot(ticker, as_of=as_of_date)
            
            # Build features for prediction (point-in-time)
            # Use build_training_data but only take last row
            logger.info(f"  Building point-in-time features for {as_of_date}...")
            news_api_config = config.get('apis', {}).get('news_api', {})
            news_api_key = news_api_config.get('key') if news_api_config.get('enabled', False) else None
            news_provider = news_api_config.get('provider', 'finnhub')
            
            features_df, _, _ = build_training_data(
                tickers=[ticker],
                start_date='2020-01-01',  # Need history for features
                end_date=as_of_date,
                horizon_days=horizon_days,
                benchmark_tickers=config['tickers'].get('benchmark', []),
                news_api_key=news_api_key,
                news_provider=news_provider
            )
            
            if features_df.empty:
                logger.warning(f"  No features for {ticker}, skipping")
                continue
            
            # Get latest row (most recent date <= as_of_date)
            latest_row = features_df.iloc[[-1]]
            
            # Use model's expected feature names (from training)
            model_features = model.feature_names
            latest_row_selected = latest_row[[col for col in model_features if col in latest_row.columns]].copy()
            
            # Add missing features as 0 (model expects all features)
            for feat in model_features:
                if feat not in latest_row_selected.columns:
                    latest_row_selected[feat] = 0.0
            
            # Fill NaN with 0
            latest_row_selected = latest_row_selected.fillna(0.0)
            
            if len(latest_row_selected.columns) < 3:
                logger.warning(f"  Insufficient features for {ticker}, skipping")
                continue
            
            # Predict with confidence
            logger.info(f"  Making prediction...")
            model_output = model.predict_with_confidence(latest_row_selected)
            
            # Format model output (percentile is already 0-100, convert to 0-1)
            model_output_formatted = {
                'expected_return_6m': model_output['prediction'],
                'confidence_level': model_output['confidence'],
                'confidence_percentile': model_output['confidence_percentile'] / 100.0 if model_output['confidence_percentile'] > 1 else model_output['confidence_percentile'],
                'raw_distance': model_output['confidence_distance'],
                'top_features': [
                    {'name': name, 'weight': float(weight)}
                    for name, weight in model_output['top_features']
                ]
            }
            
            # Run Monte Carlo (blended drift)
            logger.info(f"  Running Monte Carlo simulation...")
            monte_carlo_stats = run_monte_carlo(
                ticker=ticker,
                as_of=as_of_date,
                horizon_days=horizon_days,
                drift_source=model_output_formatted,
                n_simulations=config['projection']['monte_carlo']['n_simulations'],
                alpha=config.get('monte_carlo_alpha', 0.7)  # Blend factor
            )
            
            # Generate report
            logger.info(f"  Generating report...")
            markdown_report = generate_stock_report(
                ticker=ticker,
                snapshot=snapshot,
                history_stats=history_stats,
                risk_stats=risk_stats,
                valuation_snapshot=valuation_snapshot,
                sentiment_snapshot=sentiment_snapshot,
                monte_carlo_stats=monte_carlo_stats,
                model_output=model_output_formatted,
                model_metrics=model_metrics
            )
            
            # Save report
            Path(reports_dir).mkdir(parents=True, exist_ok=True)
            report_filename = f"{ticker}_{as_of_date.replace('-', '')}_6m.md"
            report_path = Path(reports_dir) / report_filename
            
            with open(report_path, 'w') as f:
                f.write(markdown_report)
            
            logger.info(f"  ✓ Report saved to {report_path}")
            
        except Exception as e:
            logger.error(f"  Error processing {ticker}: {e}", exc_info=True)
            continue
    
    logger.info("\n" + "=" * 80)
    logger.info("REPORT GENERATION COMPLETE")
    logger.info("=" * 80)


def run_backtest(config: dict) -> None:
    """
    BACKTEST MODE: Run walk-forward backtesting.
    
    Args:
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("BACKTEST MODE: Walk-forward backtesting")
    logger.info("=" * 80)
    
    # Get backtest settings
    backtest_config = config.get('backtest', {})
    walk_forward_config = backtest_config.get('walk_forward', {})
    
    train_months = walk_forward_config.get('train_months', 12)
    test_months = walk_forward_config.get('test_months', 1)
    retrain_frequency = walk_forward_config.get('retrain_frequency', 'monthly')
    
    # Initialize backtester
    backtester = WalkForwardBacktest(
        train_months=train_months,
        test_months=test_months,
        retrain_frequency=retrain_frequency
    )
    
    # Run backtest
    horizon_days = int(config['projection']['horizon_months'] * 252 / 12)
    alpha = config.get('models', {}).get('simple_model', {}).get('alpha', 1.0)
    
    # Get API key from config
    news_api_config = config.get('apis', {}).get('news_api', {})
    news_api_key = news_api_config.get('key') if news_api_config.get('enabled', False) else None
    news_provider = news_api_config.get('provider', 'finnhub')
    
    results = backtester.run_walk_forward_backtest(
        tickers=config['tickers']['primary'],
        start_date=config['data']['start_date'],
        end_date=config['data'].get('end_date'),
        horizon_days=horizon_days,
        benchmark_tickers=config['tickers'].get('benchmark', []),
        alpha=alpha,
        model_name_prefix='backtest',
        news_api_key=news_api_key,
        news_provider=news_provider
    )
    
    if not results:
        logger.error("Backtest failed - no results")
        return
    
    # Generate and save report
    artifacts_dir = config.get('artifacts_dir', 'artifacts')
    report_path = f"{artifacts_dir}/backtest_report.md"
    
    backtester.generate_backtest_report(results, output_path=report_path)
    
    logger.info(f"\nBacktest report saved to {report_path}")
    logger.info("=" * 80)


def run_calibration(config: dict) -> None:
    """
    CALIBRATION MODE: Run Monte Carlo calibration check.
    
    Args:
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("CALIBRATION MODE: Monte Carlo calibration check")
    logger.info("=" * 80)
    
    # Get model path if available
    model_name = config.get('model_name', 'ridge_6m_v1')
    artifacts_dir = config.get('artifacts_dir', 'artifacts')
    model_path = f"{artifacts_dir}/{model_name}.pkl"
    
    # Check if model exists
    if not Path(model_path).exists():
        logger.warning(f"Model not found at {model_path}, using historical drift only")
        model_path = None
    
    # Run calibration
    horizon_days = int(config['projection']['horizon_months'] * 252 / 12)
    alpha = config.get('monte_carlo_alpha', 0.7)
    n_test_dates = config.get('calibration', {}).get('n_test_dates', 20)
    
    # Get API key from config
    news_api_config = config.get('apis', {}).get('news_api', {})
    news_api_key = news_api_config.get('key') if news_api_config.get('enabled', False) else None
    news_provider = news_api_config.get('provider', 'finnhub')
    
    results = run_monte_carlo_calibration(
        tickers=config['tickers']['primary'],
        start_date=config['data']['start_date'],
        end_date=config['data'].get('end_date'),
        horizon_days=horizon_days,
        model_path=model_path,
        n_test_dates=n_test_dates,
        benchmark_tickers=config['tickers'].get('benchmark', []),
        alpha=alpha,
        news_api_key=news_api_key,
        news_provider=news_provider
    )
    
    if not results:
        logger.error("Calibration failed - no results")
        return
    
    # Save results
    results_path = f"{artifacts_dir}/calibration_results.json"
    save_calibration_results(results, results_path)
    
    # Generate and save report
    report_path = f"{artifacts_dir}/calibration_report.md"
    generate_calibration_report(results, output_path=report_path)
    
    logger.info(f"\nCalibration results saved to {results_path}")
    logger.info(f"Calibration report saved to {report_path}")
    logger.info("=" * 80)


def main():
    """Main entry point with CLI."""
    parser = argparse.ArgumentParser(
        description='Quant Pipeline: Train models or generate reports'
    )
    parser.add_argument(
        '--mode',
        choices=['train', 'report', 'backtest', 'calibration'],
        required=True,
        help='Mode: train (build model), report (generate reports), backtest (walk-forward), or calibration (MC calibration)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yml',
        help='Path to config file'
    )
    parser.add_argument(
        '--as-of',
        type=str,
        help='As-of date for reports (YYYY-MM-DD), defaults to today'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        help='Model name (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Load config
    config_path = project_root / args.config
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    config = load_config(str(config_path))
    
    # Override with CLI args
    if args.as_of:
        config['as_of_date'] = args.as_of
    if args.model_name:
        config['model_name'] = args.model_name
    
    # Set defaults (from config file or defaults)
    if 'artifacts_dir' not in config:
        config['artifacts_dir'] = 'artifacts'
    if 'reports_dir' not in config:
        config['reports_dir'] = 'reports'
    if 'monte_carlo_alpha' not in config:
        config['monte_carlo_alpha'] = 0.7  # Blend: alpha * historical + (1-alpha) * model
    if 'ridge_alpha' not in config:
        config['ridge_alpha'] = 1.0
    if 'model_name' not in config:
        config['model_name'] = 'ridge_6m_v1'
    
    # Run appropriate mode
    try:
        if args.mode == 'train':
            run_train(config)
        elif args.mode == 'report':
            run_report(config)
        elif args.mode == 'backtest':
            run_backtest(config)
        elif args.mode == 'calibration':
            run_calibration(config)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
