"""
Monte Carlo Calibration Checker.
Validates that predicted percentiles match realized outcomes.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json
from datetime import datetime, timedelta
import sys

# Add project root for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data_ingest.price_loader import PriceLoader
from risk.risk_engine import run_monte_carlo
from models.model_trainer import load_ridge_model_and_metadata
from data_ingest.training_data_builder import build_training_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_actual_return(
    ticker: str,
    as_of_date: str,
    horizon_days: int = 126
) -> Optional[float]:
    """
    Get actual realized return for a given as-of date.
    
    Args:
        ticker: Stock ticker
        as_of_date: As-of date (YYYY-MM-DD)
        horizon_days: Forward horizon in trading days
        
    Returns:
        Actual return or None if unavailable
    """
    try:
        # Load price data up to as_of_date + horizon
        end_date = (pd.to_datetime(as_of_date) + pd.Timedelta(days=horizon_days + 30)).strftime('%Y-%m-%d')
        loader = PriceLoader(start_date='2020-01-01', end_date=end_date)
        price_data = loader.fetch_ticker_data(ticker)
        
        if price_data.empty:
            return None
        
        # Find price at as_of_date
        as_of_dt = pd.to_datetime(as_of_date)
        price_data.index = pd.to_datetime(price_data.index)
        
        # Get closest price on or before as_of_date
        available_dates = price_data.index[price_data.index <= as_of_dt]
        if len(available_dates) == 0:
            return None
        
        start_price = price_data.loc[available_dates[-1], 'Close']
        
        # Get price horizon_days later (approximately)
        # Use trading days - roughly 5 days per week
        target_date = as_of_dt + pd.Timedelta(days=int(horizon_days * 7 / 5))
        future_dates = price_data.index[price_data.index >= target_date]
        
        if len(future_dates) == 0:
            # Try to get latest available
            future_dates = price_data.index[price_data.index > as_of_dt]
            if len(future_dates) == 0:
                return None
        
        end_price = price_data.loc[future_dates[0], 'Close']
        
        # Calculate return
        actual_return = (end_price / start_price) - 1
        return float(actual_return)
        
    except Exception as e:
        logger.warning(f"Error getting actual return for {ticker} on {as_of_date}: {e}")
        return None


def run_monte_carlo_calibration(
    tickers: List[str],
    start_date: str,
    end_date: Optional[str],
    horizon_days: int = 126,
    model_path: Optional[str] = None,
    n_test_dates: int = 20,
    benchmark_tickers: Optional[List[str]] = None,
    alpha: float = 0.7,
    news_api_key: Optional[str] = None,
    news_provider: str = "finnhub"
) -> Dict:
    """
    Run Monte Carlo calibration check across historical dates.
    
    Args:
        tickers: List of tickers to test
        start_date: Start date for calibration (YYYY-MM-DD)
        end_date: End date (None = today)
        horizon_days: Projection horizon
        model_path: Optional path to trained model (if None, uses historical drift only)
        n_test_dates: Number of test dates to sample
        benchmark_tickers: Optional benchmark tickers
        alpha: Blend factor for drift (if model provided)
        
    Returns:
        Dictionary with calibration statistics
    """
    logger.info("=" * 80)
    logger.info("MONTE CARLO CALIBRATION")
    logger.info("=" * 80)
    logger.info(f"Tickers: {tickers}")
    logger.info(f"Period: {start_date} to {end_date or 'today'}")
    logger.info(f"Horizon: {horizon_days} days")
    logger.info(f"Test dates: {n_test_dates}")
    
    # Load model if provided
    model = None
    if model_path and Path(model_path).exists():
        logger.info(f"Loading model from {model_path}...")
        try:
            model, _ = load_ridge_model_and_metadata(model_path)
            logger.info("✓ Model loaded")
        except Exception as e:
            logger.warning(f"Could not load model: {e}, using historical drift only")
            model = None
    
    # Generate test dates (monthly sampling)
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp.now()
    
    # Sample dates monthly, ensuring we have enough future data
    test_dates = []
    current_date = start_dt
    while current_date < end_dt - pd.Timedelta(days=horizon_days + 30):
        test_dates.append(current_date.strftime('%Y-%m-%d'))
        current_date += pd.DateOffset(months=1)
        if len(test_dates) >= n_test_dates:
            break
    
    logger.info(f"Generated {len(test_dates)} test dates")
    
    # Run calibration for each ticker
    all_results = []
    
    for ticker in tickers:
        logger.info(f"\nProcessing {ticker}...")
        ticker_results = []
        
        for as_of_date in test_dates:
            try:
                logger.info(f"  Testing {as_of_date}...")
                
                # Get predicted percentiles from Monte Carlo
                drift_source = None
                if model:
                    # Build features for this date
                    try:
                        features_df, _, _ = build_training_data(
                            tickers=[ticker],
                            start_date='2020-01-01',
                            end_date=as_of_date,
                            horizon_days=horizon_days,
                            benchmark_tickers=benchmark_tickers,
                            news_api_key=news_api_key,
                            news_provider=news_provider
                        )
                        
                        if not features_df.empty:
                            latest_row = features_df.iloc[[-1]]
                            model_features = model.feature_names
                            latest_row_selected = latest_row[[col for col in model_features if col in latest_row.columns]].copy()
                            
                            # Add missing features
                            for feat in model_features:
                                if feat not in latest_row_selected.columns:
                                    latest_row_selected[feat] = 0.0
                            
                            latest_row_selected = latest_row_selected.fillna(0.0)
                            
                            if len(latest_row_selected.columns) >= 3:
                                model_output = model.predict_with_confidence(latest_row_selected)
                                drift_source = {
                                    'expected_return_6m': model_output['prediction']
                                }
                    except Exception as e:
                        logger.debug(f"    Could not get model prediction: {e}")
                
                # Run Monte Carlo
                mc_results = run_monte_carlo(
                    ticker=ticker,
                    as_of=as_of_date,
                    horizon_days=horizon_days,
                    drift_source=drift_source,
                    alpha=alpha,
                    n_simulations=10000
                )
                
                if not mc_results:
                    continue
                
                # Get actual return
                actual_return = get_actual_return(ticker, as_of_date, horizon_days)
                
                if actual_return is None or np.isnan(actual_return):
                    continue
                
                # Extract percentiles
                p5 = mc_results.get('return_5th')
                p25 = mc_results.get('return_25th')
                p50 = mc_results.get('return_50th')
                p75 = mc_results.get('return_75th')
                p95 = mc_results.get('return_95th')
                
                if p5 is None or p95 is None:
                    continue
                
                # Determine which band actual falls into
                if actual_return < p5:
                    band = "below_5th"
                elif actual_return < p25:
                    band = "5th_to_25th"
                elif actual_return < p50:
                    band = "25th_to_50th"
                elif actual_return < p75:
                    band = "50th_to_75th"
                elif actual_return < p95:
                    band = "75th_to_95th"
                else:
                    band = "above_95th"
                
                ticker_results.append({
                    'ticker': ticker,
                    'as_of_date': as_of_date,
                    'predicted_p5': float(p5),
                    'predicted_p25': float(p25) if p25 else None,
                    'predicted_p50': float(p50) if p50 else None,
                    'predicted_p75': float(p75) if p75 else None,
                    'predicted_p95': float(p95),
                    'actual_return': float(actual_return),
                    'band': band
                })
                
            except Exception as e:
                logger.warning(f"    Error processing {as_of_date}: {e}")
                continue
        
        if ticker_results:
            all_results.extend(ticker_results)
    
    if len(all_results) == 0:
        logger.warning("No calibration results computed")
        return {}
    
    # Compute calibration statistics
    df = pd.DataFrame(all_results)
    
    # Overall statistics
    below_5th_pct = (df['actual_return'] < df['predicted_p5']).mean() * 100
    above_95th_pct = (df['actual_return'] > df['predicted_p95']).mean() * 100
    within_5_95_pct = ((df['actual_return'] >= df['predicted_p5']) & 
                       (df['actual_return'] <= df['predicted_p95'])).mean() * 100
    
    # By ticker
    ticker_stats = {}
    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker]
        ticker_stats[ticker] = {
            'n_tests': len(ticker_df),
            'below_5th_pct': (ticker_df['actual_return'] < ticker_df['predicted_p5']).mean() * 100,
            'above_95th_pct': (ticker_df['actual_return'] > ticker_df['predicted_p95']).mean() * 100,
            'within_5_95_pct': ((ticker_df['actual_return'] >= ticker_df['predicted_p5']) & 
                               (ticker_df['actual_return'] <= ticker_df['predicted_p95'])).mean() * 100
        }
    
    calibration_stats = {
        'n_tests': len(df),
        'n_tickers': len(df['ticker'].unique()),
        'horizon_days': horizon_days,
        'overall_below_5th_pct': float(below_5th_pct),
        'overall_above_95th_pct': float(above_95th_pct),
        'overall_within_5_95_pct': float(within_5_95_pct),
        'expected_below_5th': 5.0,
        'expected_above_95th': 5.0,
        'expected_within_5_95': 90.0,
        'calibration_error_5th': float(abs(below_5th_pct - 5.0)),
        'calibration_error_95th': float(abs(above_95th_pct - 5.0)),
        'calibration_error_5_95': float(abs(within_5_95_pct - 90.0)),
        'ticker_stats': ticker_stats,
        'results': all_results
    }
    
    # Print summary
    print_calibration_summary(calibration_stats)
    
    return calibration_stats


def check_monte_carlo_calibration(
    historical_as_of_dates: List[str],
    ticker: str,
    horizon_days: int = 126,
    monte_carlo_func=None,
    actual_returns_func=None
) -> Dict:
    """
    Check Monte Carlo calibration by comparing predicted vs realized outcomes.
    
    For each historical as-of date:
    1. Run Monte Carlo to get predicted percentiles
    2. Get actual realized return over next horizon_days
    3. Check if actual falls within predicted bands
    
    Args:
        historical_as_of_dates: List of dates to test (YYYY-MM-DD)
        ticker: Stock ticker
        horizon_days: Projection horizon (default 126 = 6 months)
        monte_carlo_func: Function that takes (ticker, as_of_date) and returns percentiles dict
        actual_returns_func: Function that takes (ticker, as_of_date, horizon_days) and returns actual return
        
    Returns:
        Dictionary with calibration statistics
    """
    if monte_carlo_func is None or actual_returns_func is None:
        logger.error("monte_carlo_func and actual_returns_func must be provided")
        return {}
    
    results = []
    
    for as_of_date in historical_as_of_dates:
        try:
            # Get predicted percentiles
            percentiles = monte_carlo_func(ticker, as_of_date)
            if not percentiles:
                continue
            
            # Get actual realized return
            actual_return = actual_returns_func(ticker, as_of_date, horizon_days)
            if actual_return is None or np.isnan(actual_return):
                continue
            
            # Check which percentile band the actual falls into
            p5 = percentiles.get('p5', None)
            p25 = percentiles.get('p25', None)
            p50 = percentiles.get('p50', None)
            p75 = percentiles.get('p75', None)
            p95 = percentiles.get('p95', None)
            
            if p5 is None or p95 is None:
                continue
            
            # Determine band
            if actual_return < p5:
                band = "below_5th"
            elif actual_return < p25:
                band = "5th_to_25th"
            elif actual_return < p50:
                band = "25th_to_50th"
            elif actual_return < p75:
                band = "50th_to_75th"
            elif actual_return < p95:
                band = "75th_to_95th"
            else:
                band = "above_95th"
            
            results.append({
                'as_of_date': as_of_date,
                'predicted_p5': float(p5),
                'predicted_p25': float(p25) if p25 else None,
                'predicted_p50': float(p50) if p50 else None,
                'predicted_p75': float(p75) if p75 else None,
                'predicted_p95': float(p95),
                'actual_return': float(actual_return),
                'band': band
            })
            
        except Exception as e:
            logger.warning(f"Error processing {as_of_date}: {e}")
            continue
    
    if len(results) == 0:
        logger.warning("No calibration results computed")
        return {}
    
    # Compute calibration statistics
    df = pd.DataFrame(results)
    
    # Count by band
    band_counts = df['band'].value_counts().to_dict()
    total = len(df)
    
    # Expected vs actual
    below_5th_pct = (df['actual_return'] < df['predicted_p5']).mean() * 100
    above_95th_pct = (df['actual_return'] > df['predicted_p95']).mean() * 100
    within_5_95_pct = ((df['actual_return'] >= df['predicted_p5']) & 
                       (df['actual_return'] <= df['predicted_p95'])).mean() * 100
    
    calibration_stats = {
        'ticker': ticker,
        'horizon_days': horizon_days,
        'n_tests': total,
        'band_distribution': {k: float(v) for k, v in band_counts.items()},
        'below_5th_pct': float(below_5th_pct),
        'above_95th_pct': float(above_95th_pct),
        'within_5_95_pct': float(within_5_95_pct),
        'expected_below_5th': 5.0,
        'expected_above_95th': 5.0,
        'expected_within_5_95': 90.0,
        'calibration_error_5th': float(abs(below_5th_pct - 5.0)),
        'calibration_error_95th': float(abs(above_95th_pct - 5.0)),
        'calibration_error_5_95': float(abs(within_5_95_pct - 90.0)),
        'results': results
    }
    
    return calibration_stats


def print_calibration_summary(stats: Dict) -> None:
    """Print a readable summary of calibration results."""
    if not stats or 'n_tests' not in stats:
        logger.warning("No calibration statistics to print")
        return
    
    print("\n" + "=" * 80)
    print(f"MONTE CARLO CALIBRATION: {stats['ticker']}")
    print("=" * 80)
    print(f"Tests run: {stats['n_tests']}")
    print(f"Horizon: {stats['horizon_days']} days")
    
    print("\nPercentile Band Distribution:")
    print("-" * 80)
    for band, count in sorted(stats['band_distribution'].items()):
        pct = (count / stats['n_tests']) * 100
        print(f"  {band:<20} {count:>4} ({pct:>5.1f}%)")
    
    print("\nCalibration Check:")
    print("-" * 80)
    print(f"Below 5th percentile:  {stats['below_5th_pct']:>5.1f}% (expected: 5.0%)")
    print(f"Above 95th percentile: {stats['above_95th_pct']:>5.1f}% (expected: 5.0%)")
    print(f"Within 5-95 band:       {stats['within_5_95_pct']:>5.1f}% (expected: 90.0%)")
    
    print("\nCalibration Errors:")
    print("-" * 80)
    print(f"5th percentile error:   {stats['calibration_error_5th']:>5.1f}%")
    print(f"95th percentile error:   {stats['calibration_error_95th']:>5.1f}%")
    print(f"5-95 band error:        {stats['calibration_error_5_95']:>5.1f}%")
    
    # Overall assessment
    max_error = max(
        stats['calibration_error_5th'],
        stats['calibration_error_95th'],
        stats['calibration_error_5_95']
    )
    
    print("\nAssessment:")
    if max_error < 5:
        print("  ✓ Well calibrated (errors < 5%)")
    elif max_error < 10:
        print("  ⚠ Moderately calibrated (errors 5-10%)")
    else:
        print("  ✗ Poorly calibrated (errors > 10%)")
        print("    Consider adjusting volatility estimates or drift assumptions")
    
    print("=" * 80)


def save_calibration_results(
    stats: Dict,
    output_path: str
) -> str:
    """Save calibration results to JSON file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        'timestamp': pd.Timestamp.now().isoformat(),
        **stats
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2, default=str)
    
    logger.info(f"Calibration results saved to {output_file}")
    return str(output_file)


def generate_calibration_report(
    stats: Dict,
    output_path: Optional[str] = None
) -> str:
    """
    Generate markdown report from calibration results.
    
    Args:
        stats: Dictionary from run_monte_carlo_calibration
        output_path: Optional path to save report
        
    Returns:
        Path to saved report or report text
    """
    if not stats or 'n_tests' not in stats:
        logger.warning("No calibration statistics to report")
        return ""
    
    report_lines = []
    report_lines.append("# Monte Carlo Calibration Report")
    report_lines.append("")
    report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")
    
    # Summary
    report_lines.append("## Summary")
    report_lines.append("")
    report_lines.append(f"- **Tests Run:** {stats['n_tests']}")
    report_lines.append(f"- **Tickers Tested:** {stats['n_tickers']}")
    report_lines.append(f"- **Horizon:** {stats['horizon_days']} days")
    report_lines.append("")
    
    # Overall calibration
    report_lines.append("### Overall Calibration")
    report_lines.append("")
    report_lines.append(f"- **Below 5th percentile:** {stats['overall_below_5th_pct']:.1f}% (expected: 5.0%)")
    report_lines.append(f"- **Above 95th percentile:** {stats['overall_above_95th_pct']:.1f}% (expected: 5.0%)")
    report_lines.append(f"- **Within 5-95 band:** {stats['overall_within_5_95_pct']:.1f}% (expected: 90.0%)")
    report_lines.append("")
    report_lines.append("### Calibration Errors")
    report_lines.append("")
    report_lines.append(f"- **5th percentile error:** {stats['calibration_error_5th']:.1f}%")
    report_lines.append(f"- **95th percentile error:** {stats['calibration_error_95th']:.1f}%")
    report_lines.append(f"- **5-95 band error:** {stats['calibration_error_5_95']:.1f}%")
    report_lines.append("")
    
    # Assessment
    max_error = max(
        stats['calibration_error_5th'],
        stats['calibration_error_95th'],
        stats['calibration_error_5_95']
    )
    
    report_lines.append("### Assessment")
    report_lines.append("")
    if max_error < 5:
        report_lines.append("✓ **Well calibrated** (errors < 5%)")
    elif max_error < 10:
        report_lines.append("⚠ **Moderately calibrated** (errors 5-10%)")
        report_lines.append("")
        report_lines.append("Consider minor adjustments to volatility estimates or drift assumptions.")
    else:
        report_lines.append("✗ **Poorly calibrated** (errors > 10%)")
        report_lines.append("")
        report_lines.append("**Recommendation:** Adjust volatility estimates or drift assumptions. The Monte Carlo simulation may be underestimating tail risk.")
    report_lines.append("")
    
    # By ticker
    if stats.get('ticker_stats'):
        report_lines.append("## By Ticker")
        report_lines.append("")
        report_lines.append("| Ticker | N Tests | Below 5th % | Above 95th % | Within 5-95 % |")
        report_lines.append("|--------|---------|-------------|--------------|---------------|")
        
        for ticker, ticker_stat in stats['ticker_stats'].items():
            report_lines.append(
                f"| {ticker} | {ticker_stat['n_tests']} | "
                f"{ticker_stat['below_5th_pct']:.1f}% | "
                f"{ticker_stat['above_95th_pct']:.1f}% | "
                f"{ticker_stat['within_5_95_pct']:.1f}% |"
            )
        
        report_lines.append("")
    
    report_text = "\n".join(report_lines)
    
    # Save if path provided
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            f.write(report_text)
        logger.info(f"Calibration report saved to {output_file}")
        return str(output_file)
    
    return report_text

