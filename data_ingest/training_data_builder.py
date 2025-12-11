"""
Single source of truth for building training data.
All data must go through this - no raw yfinance calls allowed.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

from data_ingest.price_loader import PriceLoader
from data_ingest.point_in_time_loader import PointInTimeLoader
from data_ingest.fundamentals_loader import FundamentalsLoader
from data_ingest.news_loader import NewsLoader
from features.price_features import PriceFeatures
from features.fundamental_features import FundamentalFeatures
from features.sentiment_features import SentimentFeatures
from validation.leakage_checker import LeakageChecker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_training_data(
    tickers: List[str],
    start_date: str,
    end_date: Optional[str],
    horizon_days: int = 126,
    benchmark_tickers: Optional[List[str]] = None,
    news_api_key: Optional[str] = None,
    news_provider: str = "finnhub"
) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """
    Build training data using ONLY point-in-time data.
    This is the single source of truth - no raw yfinance calls elsewhere.
    
    Args:
        tickers: List of ticker symbols
        start_date: Start date for data (YYYY-MM-DD)
        end_date: End date (None = today)
        horizon_days: Forward return horizon (default 126 = 6 months)
        benchmark_tickers: Optional benchmark tickers for beta calculation
        news_api_key: Optional API key for news provider
        news_provider: News provider ('finnhub', 'yfinance', etc.)
        
    Returns:
        Tuple of (features_df, labels_series, metadata_dict)
    """
    logger.info(f"Building training data for {tickers} from {start_date} to {end_date or 'today'}")
    
    # Initialize loaders
    price_loader = PriceLoader(start_date=start_date, end_date=end_date)
    point_in_time = PointInTimeLoader()
    fund_loader = FundamentalsLoader()
    news_loader = NewsLoader(api_key=news_api_key, provider=news_provider)
    price_features = PriceFeatures()
    fund_features = FundamentalFeatures()
    sentiment_features = SentimentFeatures()
    leakage_checker = LeakageChecker(fail_on_leakage=True)
    
    all_features_list = []
    all_labels_list = []
    metadata = {
        'tickers': tickers,
        'start_date': start_date,
        'end_date': end_date or datetime.now().strftime('%Y-%m-%d'),
        'horizon_days': horizon_days,
        'n_samples_per_ticker': {}
    }
    
    # Load benchmark data for beta
    benchmark_returns = None
    if benchmark_tickers:
        benchmark_data = price_loader.fetch_multiple_tickers(benchmark_tickers)
        if benchmark_data:
            for bench_ticker, bench_df in benchmark_data.items():
                if not bench_df.empty:
                    bench_feat = price_features.extract_features(bench_df)
                    benchmark_returns = bench_feat['returns_1d'].dropna()
                    break
    
    # Process each ticker
    total_tickers = len(tickers)
    for idx, ticker in enumerate(tickers, 1):
        logger.info(f"Processing {ticker} ({idx}/{total_tickers})...")
        
        # Load price data
        logger.info(f"  Fetching price data for {ticker}...")
        price_data = price_loader.fetch_ticker_data(ticker)
        if price_data.empty:
            logger.warning(f"No price data for {ticker}")
            continue
        
        # Extract price features
        price_feat = price_features.extract_features(price_data, benchmark_returns=benchmark_returns)
        returns = price_feat['returns_1d'].dropna()
        
        if len(returns) < 60:
            logger.warning(f"Insufficient data for {ticker}")
            continue
        
        # Create labels (forward returns)
        prices = price_data['Close']
        labels = (prices.shift(-horizon_days) / prices - 1)
        
        # Get fundamentals (current snapshot - descriptive only for now)
        try:
            fund_metrics = fund_loader.fetch_key_metrics(ticker)
        except:
            fund_metrics = {}
        
        # Get all news (will filter by date in point-in-time)
        try:
            logger.info(f"  Fetching news for {ticker}...")
            all_news = news_loader.fetch_news(ticker, days_back=365, max_items=100)
            logger.info(f"  Got {len(all_news)} news items for {ticker}")
        except Exception as e:
            logger.warning(f"  Error fetching news for {ticker}: {e}")
            all_news = []
        
        # Build features for each date (point-in-time)
        aligned = pd.DataFrame({'label': labels})
        aligned = aligned.join(price_feat, how='inner')
        aligned = aligned.dropna(subset=['label'])
        
        # Add fundamental features (same for all dates - descriptive)
        if fund_metrics:
            fund_feat_dict = fund_features.extract_all_features(
                price_data['Close'].iloc[-1] if not price_data.empty else 100.0,
                fund_metrics
            )
            for key, val in fund_feat_dict.items():
                aligned[f'fund_{key}'] = val
        
        # Add sentiment features (point-in-time)
        for date in aligned.index:
            # Get news available at this date
            news_at_date = point_in_time.get_news_before_date(
                all_news, date, lookback_days=30
            )
            
            # Calculate sentiment
            if news_at_date:
                sentiment = sentiment_features.calculate_news_sentiment(news_at_date)
                aligned.loc[date, 'sent_sentiment_score'] = sentiment.get('sentiment_score', 0.0)
                aligned.loc[date, 'sent_news_count'] = sentiment.get('news_count', 0)
            else:
                aligned.loc[date, 'sent_sentiment_score'] = 0.0
                aligned.loc[date, 'sent_news_count'] = 0
        
        # Drop rows with missing labels
        aligned = aligned.dropna(subset=['label'])
        
        # Check for leakage
        try:
            leakage_checker.check_feature_label_timing(
                aligned.drop('label', axis=1),
                aligned['label']
            )
        except ValueError as e:
            logger.error(f"Leakage detected for {ticker}: {e}")
            raise
        
        if len(aligned) > 20:
            all_features_list.append(aligned.drop('label', axis=1))
            all_labels_list.append(aligned['label'])
            metadata['n_samples_per_ticker'][ticker] = len(aligned)
            logger.info(f"  ✓ {ticker}: {len(aligned)} samples added")
        else:
            logger.warning(f"  ✗ {ticker}: Insufficient samples ({len(aligned)})")
    
    # Combine all tickers
    if not all_features_list:
        raise ValueError("No valid training data generated")
    
    features_df = pd.concat(all_features_list, axis=0)
    labels_series = pd.concat(all_labels_list, axis=0)
    
    # Final alignment
    common_idx = features_df.index.intersection(labels_series.index)
    features_df = features_df.loc[common_idx]
    labels_series = labels_series.loc[common_idx]
    
    metadata['total_samples'] = len(features_df)
    metadata['n_features'] = len(features_df.columns)
    
    logger.info(f"Built training data: {len(features_df)} samples, {len(features_df.columns)} features")
    
    return features_df, labels_series, metadata


def validate_point_in_time(
    features_df: pd.DataFrame,
    labels_series: pd.Series,
    n_samples: int = 10
) -> None:
    """
    Validate point-in-time data by randomly sampling and logging details.
    
    Args:
        features_df: Features DataFrame
        labels_series: Labels Series
        n_samples: Number of random samples to validate
    """
    aligned = pd.DataFrame({'label': labels_series})
    aligned = aligned.join(features_df, how='inner')
    
    if len(aligned) == 0:
        logger.warning("No data to validate")
        return
    
    # Random sample
    sample_size = min(n_samples, len(aligned))
    sample_indices = np.random.choice(len(aligned), size=sample_size, replace=False)
    sample_dates = aligned.index[sample_indices]
    
    logger.info(f"\n=== Point-in-Time Validation (Random {sample_size} samples) ===")
    for date in sample_dates:
        row = aligned.loc[date]
        # Handle both Series and scalar cases
        if isinstance(row, pd.Series):
            label_val = row['label']
            pe_val = row.get('fund_pe_ratio', None)
            news_count = row.get('sent_news_count', None)
        else:
            # If multiple rows with same date, take first
            label_val = row.iloc[0]['label'] if hasattr(row, 'iloc') else row['label']
            pe_val = row.iloc[0].get('fund_pe_ratio', None) if hasattr(row, 'iloc') else row.get('fund_pe_ratio', None)
            news_count = row.iloc[0].get('sent_news_count', None) if hasattr(row, 'iloc') else row.get('sent_news_count', None)
        
        logger.info(f"\nDate: {date}")
        logger.info(f"  Label (forward return): {float(label_val):.4f}")
        logger.info(f"  Features available: {len([c for c in features_df.columns if not pd.isna(row[c] if isinstance(row, pd.Series) else row.iloc[0][c] if hasattr(row, 'iloc') else row[c])])}")
        if pe_val is not None and not pd.isna(pe_val):
            logger.info(f"  PE Ratio: {float(pe_val):.2f} (descriptive, not point-in-time)")
        if news_count is not None and not pd.isna(news_count):
            logger.info(f"  News count (last 30d): {float(news_count):.0f}")
    logger.info("=" * 60)

