"""
Risk model module.
Calculates risk metrics: volatility, beta, drawdowns, VaR, etc.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskModel:
    """Calculate risk metrics for stocks."""
    
    def __init__(self, trading_days_per_year: int = 252):
        """
        Initialize risk model.
        
        Args:
            trading_days_per_year: Trading days per year for annualization
        """
        self.trading_days_per_year = trading_days_per_year
    
    def calculate_volatility(self, returns: pd.Series, window: int = 60, annualized: bool = True) -> pd.Series:
        """
        Calculate rolling volatility.
        
        Args:
            returns: Returns series
            window: Rolling window size
            annualized: If True, annualize volatility
            
        Returns:
            Series of volatility values
        """
        vol = returns.rolling(window=window).std()
        if annualized:
            vol = vol * np.sqrt(self.trading_days_per_year)
        return vol
    
    def calculate_beta(self, returns: pd.Series, benchmark_returns: pd.Series, window: int = 60) -> pd.Series:
        """
        Calculate rolling beta vs benchmark.
        
        Args:
            returns: Stock returns
            benchmark_returns: Benchmark returns
            window: Rolling window size
            
        Returns:
            Series of beta values
        """
        aligned = pd.DataFrame({'stock': returns, 'benchmark': benchmark_returns}).dropna()
        
        if len(aligned) < window:
            return pd.Series(index=returns.index, dtype=float)
        
        beta = aligned['stock'].rolling(window=window).cov(aligned['benchmark']) / \
               aligned['benchmark'].rolling(window=window).var()
        
        return beta.reindex(returns.index)
    
    def calculate_drawdown(self, prices: pd.Series) -> pd.Series:
        """
        Calculate drawdown series.
        
        Args:
            prices: Price series
            
        Returns:
            Series of drawdown values (negative = drawdown)
        """
        cumulative_max = prices.expanding().max()
        drawdown = (prices - cumulative_max) / cumulative_max
        return drawdown
    
    def calculate_max_drawdown(self, prices: pd.Series) -> float:
        """
        Calculate maximum drawdown.
        
        Args:
            prices: Price series
            
        Returns:
            Maximum drawdown (negative value)
        """
        drawdown = self.calculate_drawdown(prices)
        return drawdown.min()
    
    def calculate_var(self, returns: pd.Series, confidence: float = 0.05) -> float:
        """
        Calculate Value at Risk (VaR) at given confidence level.
        
        Args:
            returns: Returns series
            confidence: Confidence level (e.g., 0.05 for 5% VaR)
            
        Returns:
            VaR value (negative = loss)
        """
        returns_clean = returns.dropna()
        if len(returns_clean) == 0:
            return np.nan
        return np.percentile(returns_clean, confidence * 100)
    
    def calculate_cvar(self, returns: pd.Series, confidence: float = 0.05) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).
        
        Args:
            returns: Returns series
            confidence: Confidence level
            
        Returns:
            CVaR value
        """
        returns_clean = returns.dropna()
        if len(returns_clean) == 0:
            return np.nan
        var = self.calculate_var(returns, confidence)
        return returns_clean[returns_clean <= var].mean()
    
    def calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.0, annualized: bool = True) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Returns series
            risk_free_rate: Risk-free rate (annualized)
            annualized: If True, annualize the ratio
            
        Returns:
            Sharpe ratio
        """
        returns_clean = returns.dropna()
        if len(returns_clean) == 0:
            return np.nan
        
        mean_return = returns_clean.mean()
        std_return = returns_clean.std()
        
        if std_return == 0:
            return np.nan
        
        # Daily Sharpe
        sharpe = (mean_return - risk_free_rate / self.trading_days_per_year) / std_return
        
        if annualized:
            sharpe = sharpe * np.sqrt(self.trading_days_per_year)
        
        return sharpe
    
    def calculate_skewness(self, returns: pd.Series) -> float:
        """
        Calculate return skewness.
        
        Args:
            returns: Returns series
            
        Returns:
            Skewness value
        """
        returns_clean = returns.dropna()
        if len(returns_clean) == 0:
            return np.nan
        return returns_clean.skew()
    
    def calculate_kurtosis(self, returns: pd.Series) -> float:
        """
        Calculate return kurtosis.
        
        Args:
            returns: Returns series
            
        Returns:
            Kurtosis value
        """
        returns_clean = returns.dropna()
        if len(returns_clean) == 0:
            return np.nan
        return returns_clean.kurtosis()
    
    def calculate_all_metrics(
        self,
        prices: pd.Series,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        window: int = 60
    ) -> Dict[str, float]:
        """
        Calculate comprehensive risk metrics.
        
        Args:
            prices: Price series
            returns: Returns series
            benchmark_returns: Optional benchmark returns for beta
            window: Window for rolling calculations
            
        Returns:
            Dictionary of risk metrics
        """
        metrics = {}
        
        # Volatility
        vol_series = self.calculate_volatility(returns, window=window)
        metrics['volatility_annualized'] = vol_series.iloc[-1] if not vol_series.empty else np.nan
        
        # Beta
        if benchmark_returns is not None:
            beta_series = self.calculate_beta(returns, benchmark_returns, window=window)
            metrics['beta'] = beta_series.iloc[-1] if not beta_series.empty else np.nan
        
        # Drawdown
        metrics['max_drawdown'] = self.calculate_max_drawdown(prices)
        
        # VaR and CVaR
        metrics['var_5pct'] = self.calculate_var(returns, confidence=0.05)
        metrics['cvar_5pct'] = self.calculate_cvar(returns, confidence=0.05)
        
        # Sharpe ratio
        metrics['sharpe_ratio'] = self.calculate_sharpe_ratio(returns)
        
        # Distribution metrics
        metrics['skewness'] = self.calculate_skewness(returns)
        metrics['kurtosis'] = self.calculate_kurtosis(returns)
        
        # Return statistics
        returns_clean = returns.dropna()
        if len(returns_clean) > 0:
            metrics['mean_return_daily'] = returns_clean.mean()
            metrics['mean_return_annualized'] = returns_clean.mean() * self.trading_days_per_year
            metrics['std_return_daily'] = returns_clean.std()
        
        return metrics


if __name__ == "__main__":
    # Test risk model
    from data_ingest.price_loader import PriceLoader
    from features.price_features import PriceFeatures
    
    loader = PriceLoader(start_date="2020-01-01")
    price_data = loader.fetch_ticker_data("NVO")
    
    if not price_data.empty:
        feature_calc = PriceFeatures()
        features = feature_calc.extract_features(price_data)
        returns = features['returns_1d'].dropna()
        prices = price_data['Close']
        
        risk_model = RiskModel()
        metrics = risk_model.calculate_all_metrics(prices, returns)
        
        print("\nRisk Metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

