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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
        json.dump(output_data, f, indent=2)
    
    logger.info(f"Calibration results saved to {output_file}")
    return str(output_file)

