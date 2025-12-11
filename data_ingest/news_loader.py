"""
News data loader module.
Fetches news headlines and articles for sentiment analysis.
"""

import pandas as pd
import numpy as np
import requests
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsLoader:
    """Load news headlines and articles for sentiment analysis."""
    
    def __init__(self, api_key: Optional[str] = None, provider: str = "finnhub"):
        """
        Initialize news loader.
        
        Args:
            api_key: API key for news provider
            provider: Provider name ('finnhub', 'newsapi', or 'yfinance')
        """
        self.api_key = api_key
        self.provider = provider
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum 1 second between requests (60/min = 1/sec)
        logger.info(f"NewsLoader initialized with provider={provider}")
    
    def fetch_yfinance_news(self, ticker: str, max_items: int = 50) -> List[Dict]:
        """
        Fetch news from yfinance (free, no API key needed).
        
        Args:
            ticker: Stock ticker symbol
            max_items: Maximum number of news items to fetch
            
        Returns:
            List of news dictionaries
        """
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            news = stock.news
            
            if not news:
                return []
            
            # Format news items
            formatted_news = []
            for item in news[:max_items]:
                # Convert timestamp to timezone-naive datetime
                pub_timestamp = item.get('providerPublishTime', 0)
                if pub_timestamp:
                    pub_date = pd.Timestamp.fromtimestamp(pub_timestamp).tz_localize(None)
                else:
                    pub_date = pd.Timestamp.now().normalize()  # Use today if no timestamp
                
                formatted_news.append({
                    'title': item.get('title', ''),
                    'publisher': item.get('publisher', ''),
                    'link': item.get('link', ''),
                    'published_date': pub_date,
                    'ticker': ticker
                })
            
            logger.info(f"Fetched {len(formatted_news)} news items for {ticker}")
            return formatted_news
            
        except Exception as e:
            logger.error(f"Error fetching yfinance news for {ticker}: {e}")
            return []
    
    def fetch_finnhub_news(self, ticker: str, days_back: int = 30) -> List[Dict]:
        """
        Fetch news from Finnhub API.
        
        Args:
            ticker: Stock ticker symbol
            days_back: Number of days to look back
            
        Returns:
            List of news dictionaries
        """
        if not self.api_key:
            logger.warning("Finnhub API key not provided, falling back to yfinance")
            return self.fetch_yfinance_news(ticker)
        
        try:
            # Rate limiting: ensure at least 1 second between requests
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.min_request_interval:
                sleep_time = self.min_request_interval - time_since_last
                time.sleep(sleep_time)
            
            url = "https://finnhub.io/api/v1/company-news"
            params = {
                'symbol': ticker,
                'from': (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d'),
                'to': datetime.now().strftime('%Y-%m-%d'),
                'token': self.api_key
            }
            
            logger.info(f"Fetching Finnhub news for {ticker}...")
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            news_data = response.json()
            self.last_request_time = time.time()
            
            formatted_news = []
            for item in news_data:
                # Convert timestamp to timezone-naive datetime
                pub_timestamp = item.get('datetime', 0)
                if pub_timestamp:
                    pub_date = pd.Timestamp.fromtimestamp(pub_timestamp).tz_localize(None)
                else:
                    pub_date = pd.Timestamp.now().normalize()  # Use today if no timestamp
                
                formatted_news.append({
                    'title': item.get('headline', ''),
                    'summary': item.get('summary', ''),
                    'publisher': item.get('source', ''),
                    'link': item.get('url', ''),
                    'published_date': pub_date,
                    'ticker': ticker
                })
            
            logger.info(f"Fetched {len(formatted_news)} news items from Finnhub for {ticker}")
            return formatted_news
            
        except Exception as e:
            logger.error(f"Error fetching Finnhub news for {ticker}: {e}")
            return []
    
    def fetch_news(self, ticker: str, days_back: int = 30, max_items: int = 50) -> List[Dict]:
        """
        Fetch news for a ticker using configured provider.
        
        Args:
            ticker: Stock ticker symbol
            days_back: Number of days to look back
            max_items: Maximum items to return
            
        Returns:
            List of news dictionaries
        """
        if self.provider == "finnhub":
            return self.fetch_finnhub_news(ticker, days_back)[:max_items]
        else:
            # Default to yfinance
            return self.fetch_yfinance_news(ticker, max_items)
    
    def get_recent_news(self, ticker: str, days: int = 7) -> pd.DataFrame:
        """
        Get recent news as DataFrame.
        
        Args:
            ticker: Stock ticker symbol
            days: Number of days to look back
            
        Returns:
            DataFrame with news data
        """
        news_list = self.fetch_news(ticker, days_back=days)
        
        if not news_list:
            return pd.DataFrame()
        
        df = pd.DataFrame(news_list)
        if 'published_date' in df.columns:
            df['published_date'] = pd.to_datetime(df['published_date'])
            df = df.sort_values('published_date', ascending=False)
        
        return df


if __name__ == "__main__":
    # Test news loader
    loader = NewsLoader()  # Will use yfinance by default
    news = loader.fetch_news("NVO", days_back=7, max_items=10)
    print(f"\nFetched {len(news)} news items")
    if news:
        print(f"Latest: {news[0]['title']}")
