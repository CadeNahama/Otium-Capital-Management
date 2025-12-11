"""
Descriptive statistics computation.
Pure stats - no prediction, no ML.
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
from data_ingest.fundamentals_loader import FundamentalsLoader
from data_ingest.news_loader import NewsLoader
from features.price_features import PriceFeatures
from features.fundamental_features import FundamentalFeatures
from features.sentiment_features import SentimentFeatures
from data_ingest.point_in_time_loader import PointInTimeLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_snapshot(ticker: str, as_of: Optional[str] = None) -> Dict:
    """
    Compute current snapshot for a ticker.
    
    Args:
        ticker: Stock ticker
        as_of: Date string (YYYY-MM-DD) or None for today
        
    Returns:
        Dictionary with snapshot data
    """
    if as_of is None:
        as_of = datetime.now().strftime('%Y-%m-%d')
    
    loader = PriceLoader(start_date='2020-01-01', end_date=as_of)
    price_data = loader.fetch_ticker_data(ticker)
    
    if price_data.empty:
        return {}
    
    current_price = price_data['Close'].iloc[-1]
    prices = price_data['Close']
    
    # 52-week range
    if len(prices) >= 252:
        year_prices = prices.tail(252)
        week_52_low = year_prices.min()
        week_52_high = year_prices.max()
    else:
        week_52_low = prices.min()
        week_52_high = prices.max()
    
    # Market cap (from fundamentals if available)
    fund_loader = FundamentalsLoader()
    try:
        metrics = fund_loader.fetch_key_metrics(ticker)
        market_cap = metrics.get('market_cap', np.nan)
    except:
        market_cap = np.nan
    
    return {
        'ticker': ticker,
        'current_price': float(current_price),
        'market_cap': float(market_cap) if not np.isnan(market_cap) else None,
        '52w_low': float(week_52_low),
        '52w_high': float(week_52_high),
        'as_of': as_of
    }


def compute_history_stats(ticker: str, as_of: Optional[str] = None) -> Dict:
    """
    Compute historical performance statistics.
    
    Args:
        ticker: Stock ticker
        as_of: Date string or None for today
        
    Returns:
        Dictionary with historical stats
    """
    if as_of is None:
        as_of = datetime.now().strftime('%Y-%m-%d')
    
    loader = PriceLoader(start_date='2020-01-01', end_date=as_of)
    price_data = loader.fetch_ticker_data(ticker)
    
    if price_data.empty:
        return {}
    
    prices = price_data['Close']
    feature_calc = PriceFeatures()
    features = feature_calc.extract_features(price_data)
    returns = features['returns_1d'].dropna()
    
    stats = {}
    
    # Annualized returns for different periods
    trading_days_per_year = 252
    
    if len(returns) >= trading_days_per_year:
        stats['return_1y'] = returns.tail(trading_days_per_year).sum()
    else:
        stats['return_1y'] = returns.sum() * (trading_days_per_year / len(returns))
    
    if len(returns) >= 3 * trading_days_per_year:
        stats['return_3y'] = returns.tail(3 * trading_days_per_year).sum() / 3
    else:
        stats['return_3y'] = returns.sum() * (trading_days_per_year / len(returns))
    
    if len(returns) >= 5 * trading_days_per_year:
        stats['return_5y'] = returns.tail(5 * trading_days_per_year).sum() / 5
    else:
        stats['return_5y'] = returns.sum() * (trading_days_per_year / len(returns))
    
    # Momentum
    if 'momentum_60d' in features.columns:
        stats['momentum_60d'] = float(features['momentum_60d'].iloc[-1])
    
    return stats


def compute_valuation_snapshot(ticker: str, as_of: Optional[str] = None) -> Dict:
    """
    Compute valuation snapshot (descriptive only).
    
    Args:
        ticker: Stock ticker
        as_of: Date string or None for today
        
    Returns:
        Dictionary with valuation data
    """
    fund_loader = FundamentalsLoader()
    fund_features = FundamentalFeatures()
    
    try:
        metrics = fund_loader.fetch_key_metrics(ticker)
        
        # Get current price for valuation features
        loader = PriceLoader(start_date='2020-01-01', end_date=as_of)
        price_data = loader.fetch_ticker_data(ticker)
        current_price = price_data['Close'].iloc[-1] if not price_data.empty else 100.0
        
        valuation_features = fund_features.calculate_valuation_features(current_price, metrics)
        
        # Add z-score vs history (simplified - would need historical fundamentals for real z-score)
        snapshot = {
            'pe_ratio': metrics.get('pe_ratio'),
            'forward_pe': metrics.get('forward_pe'),
            'price_to_book': metrics.get('price_to_book'),
            'price_to_sales': metrics.get('price_to_sales'),
            'ev_to_ebitda': metrics.get('ev_to_ebitda'),
            'pe_zscore_vs_history': None  # Would need historical data
        }
        
        return snapshot
        
    except Exception as e:
        logger.warning(f"Could not compute valuation for {ticker}: {e}")
        return {}


def compute_sentiment_snapshot(ticker: str, as_of: Optional[str] = None) -> Dict:
    """
    Compute sentiment snapshot (point-in-time).
    
    Args:
        ticker: Stock ticker
        as_of: Date string or None for today
        
    Returns:
        Dictionary with sentiment data
    """
    if as_of is None:
        as_of = datetime.now().strftime('%Y-%m-%d')
    
    as_of_date = pd.to_datetime(as_of)
    
    news_loader = NewsLoader()
    point_in_time = PointInTimeLoader()
    sentiment_calc = SentimentFeatures()
    
    try:
        # Get all news, then filter point-in-time
        all_news = news_loader.fetch_news(ticker, days_back=365, max_items=100)
        
        # Get news available at as_of_date
        news_at_date = point_in_time.get_news_before_date(
            all_news, as_of_date, lookback_days=30
        )
        
        # Calculate sentiment
        sentiment = sentiment_calc.calculate_news_sentiment(news_at_date)
        
        return {
            'news_count': sentiment.get('news_count', 0),
            'sentiment_score': sentiment.get('sentiment_score', 0.0),
            'sentiment_positive': sentiment.get('sentiment_positive', 0.33),
            'sentiment_negative': sentiment.get('sentiment_negative', 0.33),
            'sentiment_neutral': sentiment.get('sentiment_neutral', 0.34)
        }
        
    except Exception as e:
        logger.warning(f"Could not compute sentiment for {ticker}: {e}")
        return {
            'news_count': 0,
            'sentiment_score': 0.0,
            'sentiment_positive': 0.33,
            'sentiment_negative': 0.33,
            'sentiment_neutral': 0.34
        }

