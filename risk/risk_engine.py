"""
Risk computation and Monte Carlo simulation.
Separate from prediction - pure risk/scenario analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import datetime
import logging
from pathlib import Path
import sys

# Add project root for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data_ingest.price_loader import PriceLoader
from features.price_features import PriceFeatures
from models.risk_model import RiskModel
from simulation.enhanced_monte_carlo import EnhancedMonteCarlo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_risk_stats(
    ticker: str,
    as_of: Optional[str] = None,
    benchmark_tickers: Optional[list] = None
) -> Dict:
    """
    Compute risk statistics (descriptive).
    
    Args:
        ticker: Stock ticker
        as_of: Date string or None for today
        benchmark_tickers: Optional benchmarks for beta calculation
        
    Returns:
        Dictionary with risk metrics
    """
    if as_of is None:
        as_of = datetime.now().strftime('%Y-%m-%d')
    
    loader = PriceLoader(start_date='2020-01-01', end_date=as_of)
    price_data = loader.fetch_ticker_data(ticker)
    
    if price_data.empty:
        return {}
    
    feature_calc = PriceFeatures()
    features = feature_calc.extract_features(price_data)
    returns = features['returns_1d'].dropna()
    prices = price_data['Close']
    
    # Get benchmark returns for beta
    benchmark_returns = None
    if benchmark_tickers:
        benchmark_data = loader.fetch_multiple_tickers(benchmark_tickers)
        if benchmark_data:
            for bench_ticker, bench_df in benchmark_data.items():
                if not bench_df.empty:
                    bench_features = feature_calc.extract_features(bench_df)
                    benchmark_returns = bench_features['returns_1d'].dropna()
                    break
    
    # Calculate risk metrics
    risk_model = RiskModel()
    risk_metrics = risk_model.calculate_all_metrics(
        prices, returns, benchmark_returns=benchmark_returns, window=60
    )
    
    return risk_metrics


def run_monte_carlo(
    ticker: str,
    as_of: Optional[str] = None,
    horizon_days: int = 126,
    drift_source: Optional[Dict] = None,
    n_simulations: int = 10000,
    alpha: float = 0.7
) -> Dict:
    """
    Run Monte Carlo simulation.
    
    Args:
        ticker: Stock ticker
        as_of: Date string or None for today
        horizon_days: Projection horizon
        drift_source: Optional dict with 'expected_return_6m' from model
        n_simulations: Number of simulations
        alpha: Blend factor for drift (alpha * historical + (1-alpha) * model)
        
    Returns:
        Dictionary with Monte Carlo results
    """
    if as_of is None:
        as_of = datetime.now().strftime('%Y-%m-%d')
    
    loader = PriceLoader(start_date='2020-01-01', end_date=as_of)
    price_data = loader.fetch_ticker_data(ticker)
    
    if price_data.empty:
        return {}
    
    feature_calc = PriceFeatures()
    features = feature_calc.extract_features(price_data)
    returns = features['returns_1d'].dropna()
    current_price = price_data['Close'].iloc[-1]
    
    # Calculate historical drift
    historical_drift = returns.mean() * 252  # Annualized
    
    # Blend with model prediction if available
    if drift_source and 'expected_return_6m' in drift_source:
        model_drift = drift_source['expected_return_6m'] * 2  # Convert 6m to annual
        blended_drift = alpha * historical_drift + (1 - alpha) * model_drift
    else:
        blended_drift = historical_drift
    
    # Run simulation
    simulator = EnhancedMonteCarlo(
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        use_fat_tails=True,
        use_jump_diffusion=True,
        random_seed=42
    )
    
    sim_results = simulator.simulate_enhanced(
        current_price, returns, ml_prediction=blended_drift
    )
    
    # Calculate percentiles and probabilities
    percentiles = simulator.calculate_percentiles(sim_results['final_prices'])
    probabilities = simulator.calculate_probabilities(sim_results['final_prices'], current_price)
    
    # Convert to return format
    median_return = (percentiles[50] / current_price) - 1
    return_5th = (percentiles[5] / current_price) - 1
    return_95th = (percentiles[95] / current_price) - 1
    
    return {
        'median_return': median_return,
        'return_5th': return_5th,
        'return_25th': (percentiles[25] / current_price) - 1,
        'return_50th': median_return,
        'return_75th': (percentiles[75] / current_price) - 1,
        'return_95th': return_95th,
        'prob_lt_neg20pct': probabilities.get('prob_lt_neg20pct', 0.0),
        'prob_gt_30pct': probabilities.get('prob_gt_30pct', 0.0),
        'prob_positive': probabilities.get('prob_positive', 0.0),
        'drift_used': blended_drift,
        'historical_drift': historical_drift
    }

