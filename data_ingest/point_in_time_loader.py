"""
Point-in-time data loader.
Ensures all data used for features at time t was available at time t.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PointInTimeLoader:
    """Load data with point-in-time constraints."""
    
    def __init__(self):
        """Initialize point-in-time loader."""
        logger.info("PointInTimeLoader initialized")
    
    def get_news_before_date(
        self,
        all_news: List[Dict],
        cutoff_date: pd.Timestamp,
        lookback_days: int = 30
    ) -> List[Dict]:
        """
        Get news that was published before cutoff_date (point-in-time).
        
        Args:
            all_news: All available news items
            cutoff_date: Maximum date for news (exclusive)
            lookback_days: Maximum days to look back
            
        Returns:
            List of news items published before cutoff_date
        """
        # Normalize cutoff_date to timezone-naive
        if cutoff_date.tz is not None:
            cutoff_date = cutoff_date.tz_localize(None)
        
        start_date = cutoff_date - pd.Timedelta(days=lookback_days)
        
        valid_news = []
        for news_item in all_news:
            pub_date = news_item.get('published_date')
            if pub_date is None:
                continue
            
            # Convert to pandas Timestamp if needed
            if isinstance(pub_date, str):
                pub_date = pd.to_datetime(pub_date)
            elif isinstance(pub_date, datetime):
                pub_date = pd.Timestamp(pub_date)
            
            # Normalize to timezone-naive
            if hasattr(pub_date, 'tz') and pub_date.tz is not None:
                pub_date = pub_date.tz_localize(None)
            elif isinstance(pub_date, pd.Timestamp) and pub_date.tz is not None:
                pub_date = pub_date.tz_localize(None)
            
            # News must be before cutoff_date and after start_date
            if start_date <= pub_date < cutoff_date:
                valid_news.append(news_item)
        
        return valid_news
    
    def get_fundamentals_at_date(
        self,
        historical_fundamentals: pd.DataFrame,
        target_date: pd.Timestamp,
        reporting_lag_days: int = 45
    ) -> Optional[Dict[str, float]]:
        """
        Get fundamental data that would have been available at target_date.
        
        Args:
            historical_fundamentals: DataFrame with fundamental history
            target_date: Date for which to get fundamentals
            reporting_lag_days: Lag between quarter end and report availability
            
        Returns:
            Dictionary of fundamental metrics available at target_date, or None
        """
        if historical_fundamentals.empty:
            return None
        
        # Find most recent quarter end before target_date - lag
        available_date = target_date - pd.Timedelta(days=reporting_lag_days)
        
        # Get fundamentals from quarters ending before available_date
        available_fundamentals = historical_fundamentals[
            historical_fundamentals.index <= available_date
        ]
        
        if available_fundamentals.empty:
            return None
        
        # Return most recent available fundamentals
        latest = available_fundamentals.iloc[-1]
        return latest.to_dict()
    
    def create_point_in_time_features(
        self,
        price_data: pd.DataFrame,
        all_news: List[Dict],
        historical_fundamentals: Optional[pd.DataFrame],
        target_date: pd.Timestamp,
        lookback_days: int = 30,
        reporting_lag_days: int = 45
    ) -> Dict:
        """
        Create features using only data available at target_date.
        
        Args:
            price_data: Historical price data
            all_news: All available news
            historical_fundamentals: Historical fundamental data
            target_date: Date for which to create features
            lookback_days: Days to look back for news
            reporting_lag_days: Lag for fundamentals
            
        Returns:
            Dictionary of features available at target_date
        """
        # Only use price data up to target_date
        price_subset = price_data[price_data.index <= target_date]
        
        if len(price_subset) < 60:
            return {}
        
        # Get point-in-time news
        news_at_date = self.get_news_before_date(
            all_news, target_date, lookback_days
        )
        
        # Get point-in-time fundamentals
        fundamentals_at_date = None
        if historical_fundamentals is not None:
            fundamentals_at_date = self.get_fundamentals_at_date(
                historical_fundamentals, target_date, reporting_lag_days
            )
        
        return {
            'price_data': price_subset,
            'news': news_at_date,
            'fundamentals': fundamentals_at_date,
            'target_date': target_date
        }


if __name__ == "__main__":
    # Test point-in-time loader
    loader = PointInTimeLoader()
    
    # Simulate news data
    test_news = [
        {'published_date': pd.Timestamp('2024-01-01'), 'title': 'News 1'},
        {'published_date': pd.Timestamp('2024-01-15'), 'title': 'News 2'},
        {'published_date': pd.Timestamp('2024-02-01'), 'title': 'News 3'},
    ]
    
    cutoff = pd.Timestamp('2024-01-20')
    valid_news = loader.get_news_before_date(test_news, cutoff, lookback_days=30)
    print(f"News before {cutoff}: {len(valid_news)} items")
    for news in valid_news:
        print(f"  - {news['published_date']}: {news['title']}")

