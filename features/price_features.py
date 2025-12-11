"""
Price-based feature engineering module.
Computes returns, volatility, momentum, and other technical indicators.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PriceFeatures:
    """Generate price-based features for modeling."""
    
    def __init__(self, trading_days_per_year: int = 252):
        """
        Initialize feature calculator.
        
        Args:
            trading_days_per_year: Number of trading days per year (default 252)
        """
        self.trading_days_per_year = trading_days_per_year
    
    def calculate_returns(self, prices: pd.Series, periods: int = 1) -> pd.Series:
        """
        Calculate log returns.
        
        Args:
            prices: Price series (typically Close or Adj Close)
            periods: Number of periods to shift
            
        Returns:
            Series of log returns
        """
        return np.log(prices / prices.shift(periods))
    
    def calculate_volatility(self, returns: pd.Series, window: int = 60, annualized: bool = True) -> pd.Series:
        """
        Calculate rolling volatility.
        
        Args:
            returns: Returns series
            window: Rolling window size in days
            annualized: If True, annualize the volatility
            
        Returns:
            Series of rolling volatility
        """
        vol = returns.rolling(window=window).std()
        if annualized:
            vol = vol * np.sqrt(self.trading_days_per_year)
        return vol
    
    def calculate_momentum(self, prices: pd.Series, window: int = 20) -> pd.Series:
        """
        Calculate momentum (price change over window).
        
        Args:
            prices: Price series
            window: Lookback window in days
            
        Returns:
            Series of momentum values
        """
        return (prices / prices.shift(window)) - 1
    
    def calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI).
        
        Args:
            prices: Price series
            window: RSI window size
            
        Returns:
            Series of RSI values (0-100)
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_beta(self, returns: pd.Series, benchmark_returns: pd.Series, window: int = 60) -> pd.Series:
        """
        Calculate rolling beta vs benchmark.
        
        Args:
            returns: Stock returns
            benchmark_returns: Benchmark returns (e.g., SPY)
            window: Rolling window size
            
        Returns:
            Series of beta values
        """
        # Align indices
        aligned = pd.DataFrame({'stock': returns, 'benchmark': benchmark_returns}).dropna()
        
        if len(aligned) < window:
            return pd.Series(index=returns.index, dtype=float)
        
        beta = aligned['stock'].rolling(window=window).cov(aligned['benchmark']) / \
               aligned['benchmark'].rolling(window=window).var()
        
        return beta.reindex(returns.index)
    
    def extract_features(self, price_df: pd.DataFrame, benchmark_returns: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Extract all price features from a price DataFrame.
        
        Args:
            price_df: DataFrame with price data (must have 'Close' or 'Adj_Close')
            benchmark_returns: Optional benchmark returns for beta calculation
            
        Returns:
            DataFrame with feature columns
        """
        # Use Adj Close if available, otherwise Close
        price_col = 'Adj_Close' if 'Adj_Close' in price_df.columns else 'Close'
        prices = price_df[price_col]
        
        features = pd.DataFrame(index=price_df.index)
        
        # Returns
        features['returns_1d'] = self.calculate_returns(prices, periods=1)
        features['returns_5d'] = self.calculate_returns(prices, periods=5)
        features['returns_20d'] = self.calculate_returns(prices, periods=20)
        
        # Volatility
        features['volatility_60d'] = self.calculate_volatility(
            features['returns_1d'], window=60, annualized=True
        )
        features['volatility_20d'] = self.calculate_volatility(
            features['returns_1d'], window=20, annualized=True
        )
        
        # Momentum
        features['momentum_20d'] = self.calculate_momentum(prices, window=20)
        features['momentum_60d'] = self.calculate_momentum(prices, window=60)
        
        # RSI
        features['rsi_14d'] = self.calculate_rsi(prices, window=14)
        
        # Beta (if benchmark provided)
        if benchmark_returns is not None:
            features['beta_60d'] = self.calculate_beta(
                features['returns_1d'], benchmark_returns, window=60
            )
        
        # Current price (for reference)
        features['price'] = prices
        
        # Drop rows with all NaN
        features = features.dropna(how='all')
        
        logger.info(f"Extracted {len(features.columns)} features from {len(features)} days of data")
        
        return features
    
    def get_latest_features(self, features_df: pd.DataFrame) -> Dict[str, float]:
        """
        Get the most recent feature values.
        
        Args:
            features_df: DataFrame with features
            
        Returns:
            Dictionary of latest feature values
        """
        if features_df.empty:
            return {}
        
        latest = features_df.iloc[-1]
        return latest.to_dict()


if __name__ == "__main__":
    # Test feature extraction
    from data_ingest.price_loader import PriceLoader
    
    loader = PriceLoader(start_date="2020-01-01")
    price_data = loader.fetch_ticker_data("NVO")
    
    if not price_data.empty:
        feature_calc = PriceFeatures()
        features = feature_calc.extract_features(price_data)
        
        print("\nSample features:")
        print(features.tail(10))
        print("\nLatest features:")
        print(feature_calc.get_latest_features(features))

