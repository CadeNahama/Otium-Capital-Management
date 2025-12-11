"""
Fundamental data loader module.
Fetches financial statements and fundamental metrics.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import Dict, Optional, List
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FundamentalsLoader:
    """Load fundamental data (revenue, EPS, margins, etc.)."""
    
    def __init__(self):
        """Initialize fundamentals loader."""
        logger.info("FundamentalsLoader initialized")
    
    def fetch_financials(self, ticker: str) -> Dict[str, pd.DataFrame]:
        """
        Fetch financial statements for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary with 'income_statement', 'balance_sheet', 'cashflow'
        """
        try:
            stock = yf.Ticker(ticker)
            
            financials = {
                'income_statement': pd.DataFrame(),
                'balance_sheet': pd.DataFrame(),
                'cashflow': pd.DataFrame()
            }
            
            # Fetch financial statements
            try:
                financials['income_statement'] = stock.financials
                financials['balance_sheet'] = stock.balance_sheet
                financials['cashflow'] = stock.cashflow
            except Exception as e:
                logger.warning(f"Error fetching financials for {ticker}: {e}")
            
            return financials
            
        except Exception as e:
            logger.error(f"Error in fetch_financials for {ticker}: {e}")
            return {
                'income_statement': pd.DataFrame(),
                'balance_sheet': pd.DataFrame(),
                'cashflow': pd.DataFrame()
            }
    
    def fetch_key_metrics(self, ticker: str) -> Dict[str, float]:
        """
        Fetch key fundamental metrics.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary of key metrics
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            metrics = {}
            
            # Valuation metrics
            metrics['market_cap'] = info.get('marketCap', np.nan)
            metrics['enterprise_value'] = info.get('enterpriseValue', np.nan)
            metrics['pe_ratio'] = info.get('trailingPE', np.nan)
            metrics['forward_pe'] = info.get('forwardPE', np.nan)
            metrics['peg_ratio'] = info.get('pegRatio', np.nan)
            metrics['price_to_book'] = info.get('priceToBook', np.nan)
            metrics['price_to_sales'] = info.get('priceToSalesTrailing12Months', np.nan)
            metrics['ev_to_revenue'] = info.get('enterpriseToRevenue', np.nan)
            metrics['ev_to_ebitda'] = info.get('enterpriseToEbitda', np.nan)
            
            # Profitability
            metrics['profit_margin'] = info.get('profitMargins', np.nan)
            metrics['operating_margin'] = info.get('operatingMargins', np.nan)
            metrics['gross_margin'] = info.get('grossMargins', np.nan)
            metrics['ebitda_margin'] = info.get('ebitdaMargins', np.nan)
            
            # Growth
            metrics['revenue_growth'] = info.get('revenueGrowth', np.nan)
            metrics['earnings_growth'] = info.get('earningsGrowth', np.nan)
            metrics['earnings_quarterly_growth'] = info.get('earningsQuarterlyGrowth', np.nan)
            
            # Financial health
            metrics['debt_to_equity'] = info.get('debtToEquity', np.nan)
            metrics['current_ratio'] = info.get('currentRatio', np.nan)
            metrics['quick_ratio'] = info.get('quickRatio', np.nan)
            metrics['return_on_equity'] = info.get('returnOnEquity', np.nan)
            metrics['return_on_assets'] = info.get('returnOnAssets', np.nan)
            
            # Cash flow
            metrics['operating_cashflow'] = info.get('operatingCashflow', np.nan)
            metrics['free_cashflow'] = info.get('freeCashflow', np.nan)
            
            # Dividends
            metrics['dividend_yield'] = info.get('dividendYield', np.nan)
            metrics['payout_ratio'] = info.get('payoutRatio', np.nan)
            
            # Remove None values
            metrics = {k: v for k, v in metrics.items() if v is not None}
            
            logger.info(f"Fetched {len(metrics)} metrics for {ticker}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error fetching metrics for {ticker}: {e}")
            return {}
    
    def fetch_historical_fundamentals(self, ticker: str, years: int = 5) -> pd.DataFrame:
        """
        Fetch historical fundamental data (quarterly/annual).
        
        Args:
            ticker: Stock ticker symbol
            years: Number of years of history
            
        Returns:
            DataFrame with historical fundamental metrics
        """
        try:
            stock = yf.Ticker(ticker)
            
            # Get quarterly data
            quarterly_income = stock.quarterly_financials
            quarterly_balance = stock.quarterly_balance_sheet
            quarterly_cashflow = stock.quarterly_cashflow
            
            # Combine into historical fundamentals
            historical = pd.DataFrame()
            
            if not quarterly_income.empty:
                # Key income statement items
                if 'Total Revenue' in quarterly_income.index:
                    historical['revenue'] = quarterly_income.loc['Total Revenue']
                if 'Net Income' in quarterly_income.index:
                    historical['net_income'] = quarterly_income.loc['Net Income']
                if 'EBITDA' in quarterly_income.index:
                    historical['ebitda'] = quarterly_income.loc['EBITDA']
            
            if not quarterly_balance.empty:
                if 'Total Stockholder Equity' in quarterly_balance.index:
                    historical['equity'] = quarterly_balance.loc['Total Stockholder Equity']
                if 'Total Debt' in quarterly_balance.index:
                    historical['debt'] = quarterly_balance.loc['Total Debt']
            
            if not quarterly_cashflow.empty:
                if 'Operating Cash Flow' in quarterly_cashflow.index:
                    historical['operating_cashflow'] = quarterly_cashflow.loc['Operating Cash Flow']
                if 'Free Cash Flow' in quarterly_cashflow.index:
                    historical['free_cashflow'] = quarterly_cashflow.loc['Free Cash Flow']
            
            # Calculate derived metrics
            if 'revenue' in historical.columns and 'net_income' in historical.columns:
                historical['profit_margin'] = historical['net_income'] / historical['revenue']
            
            if 'debt' in historical.columns and 'equity' in historical.columns:
                historical['debt_to_equity'] = historical['debt'] / historical['equity'].replace(0, np.nan)
            
            historical = historical.T  # Transpose so dates are index
            historical.index = pd.to_datetime(historical.index)
            
            return historical
            
        except Exception as e:
            logger.error(f"Error fetching historical fundamentals for {ticker}: {e}")
            return pd.DataFrame()
    
    def get_latest_fundamentals(self, ticker: str) -> Dict[str, float]:
        """
        Get the most recent fundamental metrics.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary of latest fundamental values
        """
        return self.fetch_key_metrics(ticker)


if __name__ == "__main__":
    # Test fundamentals loader
    loader = FundamentalsLoader()
    
    test_ticker = "NVO"
    metrics = loader.fetch_key_metrics(test_ticker)
    print(f"\nKey metrics for {test_ticker}:")
    for key, value in list(metrics.items())[:10]:
        print(f"  {key}: {value}")
