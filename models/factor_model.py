"""
Factor model module.
Calculates market, sector, and region factor exposures.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging
from sklearn.linear_model import LinearRegression

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FactorModel:
    """Factor model for market/sector/region exposures."""
    
    def __init__(self, window: int = 252):
        """
        Initialize factor model.
        
        Args:
            window: Rolling window size for factor regression
        """
        self.window = window
        logger.info(f"FactorModel initialized with window={window}")
    
    def calculate_market_beta(
        self,
        returns: pd.Series,
        market_returns: pd.Series,
        window: Optional[int] = None
    ) -> Tuple[float, float]:
        """
        Calculate CAPM beta and alpha.
        
        Args:
            returns: Stock returns
            market_returns: Market returns (e.g., SPY)
            window: Optional window size (None = use all data)
            
        Returns:
            Tuple of (beta, alpha)
        """
        # Align data
        aligned = pd.DataFrame({'stock': returns, 'market': market_returns}).dropna()
        
        if len(aligned) < 60:
            return np.nan, np.nan
        
        if window is not None:
            aligned = aligned.tail(window)
        
        if len(aligned) < 20:
            return np.nan, np.nan
        
        # Linear regression: stock_return = alpha + beta * market_return
        X = aligned['market'].values.reshape(-1, 1)
        y = aligned['stock'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        beta = model.coef_[0]
        alpha = model.intercept_
        
        return beta, alpha
    
    def calculate_multi_factor_exposures(
        self,
        returns: pd.Series,
        factor_returns: Dict[str, pd.Series],
        window: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Calculate exposures to multiple factors.
        
        Args:
            returns: Stock returns
            factor_returns: Dictionary of factor name -> factor returns
            window: Optional window size
            
        Returns:
            Dictionary of factor exposures (betas)
        """
        # Align all data
        data = {'stock': returns}
        data.update(factor_returns)
        aligned = pd.DataFrame(data).dropna()
        
        if len(aligned) < 60:
            return {factor: np.nan for factor in factor_returns.keys()}
        
        if window is not None:
            aligned = aligned.tail(window)
        
        if len(aligned) < 20:
            return {factor: np.nan for factor in factor_returns.keys()}
        
        # Multi-factor regression
        X = aligned[[col for col in aligned.columns if col != 'stock']].values
        y = aligned['stock'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        exposures = {}
        factor_names = [col for col in aligned.columns if col != 'stock']
        for i, factor in enumerate(factor_names):
            exposures[factor] = model.coef_[i]
        
        exposures['alpha'] = model.intercept_
        
        return exposures
    
    def calculate_factor_volatility(
        self,
        returns: pd.Series,
        factor_returns: Dict[str, pd.Series],
        window: int = 60
    ) -> Dict[str, float]:
        """
        Calculate volatility decomposition by factors.
        
        Args:
            returns: Stock returns
            factor_returns: Dictionary of factor returns
            window: Rolling window size
            
        Returns:
            Dictionary of factor contributions to volatility
        """
        exposures = self.calculate_multi_factor_exposures(returns, factor_returns, window=window)
        
        # Calculate factor volatilities
        factor_vols = {}
        for factor_name, factor_ret in factor_returns.items():
            if factor_name in exposures and not np.isnan(exposures[factor_name]):
                factor_vol = factor_ret.rolling(window=window).std().iloc[-1] * np.sqrt(252)
                factor_vols[f'{factor_name}_vol'] = factor_vol * abs(exposures[factor_name])
            else:
                factor_vols[f'{factor_name}_vol'] = np.nan
        
        return factor_vols
    
    def estimate_factor_drift(
        self,
        current_beta: float,
        market_expected_return: float = 0.08,
        alpha: float = 0.0
    ) -> float:
        """
        Estimate expected return using factor model.
        
        Args:
            current_beta: Current market beta
            market_expected_return: Expected market return (annualized)
            alpha: Stock-specific alpha
            
        Returns:
            Expected return (annualized)
        """
        if np.isnan(current_beta):
            return np.nan
        
        expected_return = alpha + current_beta * market_expected_return
        return expected_return
    
    def calculate_all_factor_metrics(
        self,
        returns: pd.Series,
        market_returns: pd.Series,
        sector_returns: Optional[pd.Series] = None,
        region_returns: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive factor metrics.
        
        Args:
            returns: Stock returns
            market_returns: Market returns
            sector_returns: Optional sector returns
            region_returns: Optional region returns
            
        Returns:
            Dictionary of factor metrics
        """
        metrics = {}
        
        # Market factor (CAPM)
        beta, alpha = self.calculate_market_beta(returns, market_returns, window=self.window)
        metrics['market_beta'] = beta
        metrics['alpha'] = alpha
        
        # Multi-factor if additional factors provided
        factor_returns = {'market': market_returns}
        if sector_returns is not None:
            factor_returns['sector'] = sector_returns
        if region_returns is not None:
            factor_returns['region'] = region_returns
        
        if len(factor_returns) > 1:
            exposures = self.calculate_multi_factor_exposures(returns, factor_returns, window=self.window)
            metrics.update(exposures)
        
        # Factor-based expected return
        if not np.isnan(beta):
            metrics['factor_expected_return'] = self.estimate_factor_drift(beta, alpha=alpha)
        else:
            metrics['factor_expected_return'] = np.nan
        
        return metrics
