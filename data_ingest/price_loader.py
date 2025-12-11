"""
Price data loader module.
Uses yfinance as primary source (works out of the box).
Can be extended to use Qlib's data collectors.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PriceLoader:
    """Load historical price data for tickers."""
    
    def __init__(self, start_date: str, end_date: Optional[str] = None):
        """
        Initialize price loader.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (None = today)
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date) if end_date else pd.Timestamp.now()
        logger.info(f"PriceLoader initialized: {self.start_date} to {self.end_date}")
    
    def fetch_ticker_data(self, ticker: str) -> pd.DataFrame:
        """
        Fetch historical price data for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume, Adj Close
        """
        try:
            logger.info(f"Fetching data for {ticker}...")
            stock = yf.Ticker(ticker)
            df = stock.history(start=self.start_date, end=self.end_date)
            
            if df.empty:
                logger.warning(f"No data returned for {ticker}")
                return pd.DataFrame()
            
            # Standardize column names
            df = df.reset_index()
            df.columns = [col.replace(' ', '_') for col in df.columns]
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
            
            logger.info(f"Fetched {len(df)} days of data for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {e}")
            return pd.DataFrame()
    
    def fetch_multiple_tickers(self, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple tickers.
        
        Args:
            tickers: List of ticker symbols
            
        Returns:
            Dictionary mapping ticker -> DataFrame
        """
        data = {}
        for ticker in tickers:
            data[ticker] = self.fetch_ticker_data(ticker)
        return data
    
    def get_latest_price(self, ticker: str) -> float:
        """
        Get the most recent closing price for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Latest adjusted close price
        """
        df = self.fetch_ticker_data(ticker)
        if df.empty:
            return np.nan
        return df['Close'].iloc[-1] if 'Close' in df.columns else df['Adj_Close'].iloc[-1]
    
    def validate_data(self, df: pd.DataFrame, ticker: str) -> bool:
        """
        Validate that data has required columns and sufficient history.
        
        Args:
            df: Price DataFrame
            ticker: Ticker symbol for logging
            
        Returns:
            True if valid, False otherwise
        """
        if df.empty:
            logger.warning(f"{ticker}: Empty DataFrame")
            return False
        
        # Need at least Close column (Adj_Close is optional)
        if 'Close' not in df.columns:
            logger.warning(f"{ticker}: Missing required column 'Close'")
            return False
        
        if len(df) < 60:  # Need at least 60 days
            logger.warning(f"{ticker}: Insufficient data ({len(df)} days)")
            return False
        
        return True


if __name__ == "__main__":
    # Test the loader
    loader = PriceLoader(start_date="2020-01-01")
    
    test_tickers = ["NVO", "GRAB", "SPY"]
    data = loader.fetch_multiple_tickers(test_tickers)
    
    for ticker, df in data.items():
        print(f"\n{ticker}:")
        print(f"  Rows: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        if not df.empty:
            print(f"  Latest close: ${df['Close'].iloc[-1]:.2f}")
            print(f"  Date range: {df.index[0]} to {df.index[-1]}")

