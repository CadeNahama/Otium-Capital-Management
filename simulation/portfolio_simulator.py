"""
Portfolio-level simulation module.
Simulates multiple stocks with correlation and diversification effects.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from scipy.linalg import cholesky

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PortfolioSimulator:
    """Simulate portfolio-level risk and returns."""
    
    def __init__(
        self,
        horizon_days: int = 126,
        n_simulations: int = 10000,
        trading_days_per_year: int = 252,
        random_seed: Optional[int] = None
    ):
        """
        Initialize portfolio simulator.
        
        Args:
            horizon_days: Projection horizon
            n_simulations: Number of simulations
            trading_days_per_year: Trading days per year
            random_seed: Random seed
        """
        self.horizon_days = horizon_days
        self.n_simulations = n_simulations
        self.trading_days_per_year = trading_days_per_year
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        logger.info(f"PortfolioSimulator initialized")
    
    def calculate_correlation_matrix(self, returns_dict: Dict[str, pd.Series]) -> pd.DataFrame:
        """
        Calculate correlation matrix for portfolio.
        
        Args:
            returns_dict: Dictionary of ticker -> returns series
            
        Returns:
            Correlation matrix DataFrame
        """
        # Align all returns
        returns_df = pd.DataFrame(returns_dict)
        returns_df = returns_df.dropna()
        
        if len(returns_df) < 60:
            logger.warning("Insufficient data for correlation matrix")
            return pd.DataFrame()
        
        corr_matrix = returns_df.corr()
        return corr_matrix
    
    def simulate_portfolio(
        self,
        tickers: List[str],
        current_prices: Dict[str, float],
        drifts: Dict[str, float],
        volatilities: Dict[str, float],
        correlation_matrix: pd.DataFrame,
        weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Simulate correlated portfolio returns.
        
        Args:
            tickers: List of ticker symbols
            current_prices: Dictionary of current prices
            drifts: Dictionary of expected returns (annualized)
            volatilities: Dictionary of volatilities (annualized)
            correlation_matrix: Correlation matrix
            weights: Optional portfolio weights (default: equal weight)
            
        Returns:
            Dictionary with portfolio simulation results
        """
        n_assets = len(tickers)
        
        # Default to equal weights
        if weights is None:
            weights = {ticker: 1.0 / n_assets for ticker in tickers}
        
        # Ensure weights sum to 1
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # Convert correlation to covariance
        vol_array = np.array([volatilities[t] for t in tickers])
        corr_array = correlation_matrix.loc[tickers, tickers].values
        cov_matrix = np.outer(vol_array, vol_array) * corr_array
        
        # Cholesky decomposition for correlated random numbers
        try:
            L = cholesky(cov_matrix, lower=True)
        except:
            logger.warning("Cholesky decomposition failed, using diagonal")
            L = np.diag(vol_array)
        
        dt = 1.0 / self.trading_days_per_year
        
        # Simulate paths
        portfolio_values = np.zeros((self.n_simulations, self.horizon_days + 1))
        asset_paths = {}
        
        for ticker in tickers:
            asset_paths[ticker] = np.zeros((self.n_simulations, self.horizon_days + 1))
            asset_paths[ticker][:, 0] = current_prices[ticker]
        
        # Initial portfolio value
        initial_value = sum(current_prices[t] * weights[t] for t in tickers)
        portfolio_values[:, 0] = initial_value
        
        # Simulate
        for t in range(1, self.horizon_days + 1):
            # Generate correlated random shocks
            z = np.random.normal(0, 1, (self.n_simulations, n_assets))
            correlated_shocks = z @ L.T
            
            # Update each asset
            for i, ticker in enumerate(tickers):
                drift_daily = drifts[ticker] * dt
                vol_daily = volatilities[ticker] * np.sqrt(dt)
                
                asset_paths[ticker][:, t] = asset_paths[ticker][:, t-1] * np.exp(
                    drift_daily - 0.5 * vol_daily**2 + vol_daily * correlated_shocks[:, i]
                )
            
            # Portfolio value
            portfolio_values[:, t] = sum(
                asset_paths[ticker][:, t] * weights[ticker] for ticker in tickers
            )
        
        # Calculate portfolio returns
        portfolio_returns = (portfolio_values[:, -1] / initial_value) - 1
        
        return {
            'portfolio_values': portfolio_values,
            'portfolio_returns': portfolio_returns,
            'asset_paths': asset_paths,
            'initial_value': initial_value,
            'final_values': portfolio_values[:, -1]
        }
    
    def calculate_portfolio_metrics(
        self,
        portfolio_returns: np.ndarray,
        individual_returns: Dict[str, np.ndarray],
        weights: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Calculate portfolio risk metrics.
        
        Args:
            portfolio_returns: Portfolio return distribution
            individual_returns: Dictionary of individual asset returns
            weights: Portfolio weights
            
        Returns:
            Dictionary of portfolio metrics
        """
        metrics = {}
        
        # Portfolio statistics
        metrics['expected_return'] = np.mean(portfolio_returns)
        metrics['volatility'] = np.std(portfolio_returns)
        metrics['sharpe_ratio'] = metrics['expected_return'] / metrics['volatility'] if metrics['volatility'] > 0 else 0.0
        
        # Percentiles
        metrics['return_5th'] = np.percentile(portfolio_returns, 5)
        metrics['return_50th'] = np.percentile(portfolio_returns, 50)
        metrics['return_95th'] = np.percentile(portfolio_returns, 95)
        
        # Diversification benefit
        weighted_vol = sum(weights[t] * np.std(individual_returns[t]) for t in weights.keys())
        diversification_ratio = weighted_vol / metrics['volatility'] if metrics['volatility'] > 0 else 1.0
        metrics['diversification_benefit'] = 1 - (1 / diversification_ratio) if diversification_ratio > 0 else 0.0
        
        # VaR
        metrics['var_5pct'] = np.percentile(portfolio_returns, 5)
        metrics['cvar_5pct'] = portfolio_returns[portfolio_returns <= metrics['var_5pct']].mean()
        
        return metrics

