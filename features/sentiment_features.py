"""
Sentiment feature engineering module.
Uses FinBERT or similar models to compute sentiment scores from news.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentFeatures:
    """Generate sentiment-based features from news."""
    
    def __init__(self, model_name: str = "yiyanghkust/finbert-tone"):
        """
        Initialize sentiment analyzer.
        
        Args:
            model_name: HuggingFace model name for FinBERT
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self._load_model()
        logger.info(f"SentimentFeatures initialized with model={model_name}")
    
    def _load_model(self):
        """Load FinBERT model and tokenizer."""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            logger.info("Loading FinBERT model...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()
            
            # Use GPU if available
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info("Using GPU for sentiment analysis")
            else:
                logger.info("Using CPU for sentiment analysis")
                
        except Exception as e:
            logger.warning(f"Could not load FinBERT model: {e}. Using simple keyword-based sentiment.")
            self.model = None
            self.tokenizer = None
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of a text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        if self.model is None:
            # Fallback to simple keyword-based sentiment
            return self._simple_sentiment(text)
        
        try:
            import torch
            
            # Tokenize
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            # Move to GPU if available
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
            
            # FinBERT labels: positive, negative, neutral
            labels = ['positive', 'negative', 'neutral']
            scores = {label: float(probs[0][i]) for i, label in enumerate(labels)}
            
            return scores
            
        except Exception as e:
            logger.warning(f"Error in sentiment analysis: {e}. Using fallback.")
            return self._simple_sentiment(text)
    
    def _simple_sentiment(self, text: str) -> Dict[str, float]:
        """Simple keyword-based sentiment fallback."""
        text_lower = text.lower()
        
        positive_words = ['up', 'gain', 'rise', 'surge', 'beat', 'strong', 'growth', 'profit', 'positive']
        negative_words = ['down', 'fall', 'drop', 'loss', 'miss', 'weak', 'decline', 'negative', 'warn']
        
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        total = pos_count + neg_count
        if total == 0:
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
        
        pos_score = pos_count / total
        neg_score = neg_count / total
        neutral_score = 1 - pos_score - neg_score
        
        return {
            'positive': pos_score,
            'negative': neg_score,
            'neutral': max(neutral_score, 0.0)
        }
    
    def calculate_news_sentiment(self, news_list: List[Dict], decay_factor: float = 0.95) -> Dict[str, float]:
        """
        Calculate aggregated sentiment from news list with time decay.
        
        Args:
            news_list: List of news dictionaries with 'title' and 'published_date'
            decay_factor: Decay factor for older news (0-1)
            
        Returns:
            Dictionary of sentiment metrics
        """
        if not news_list:
            return {
                'sentiment_score': 0.0,
                'sentiment_positive': 0.33,
                'sentiment_negative': 0.33,
                'sentiment_neutral': 0.34,
                'news_count': 0
            }
        
        now = datetime.now()
        weighted_scores = {'positive': 0.0, 'negative': 0.0, 'neutral': 0.0}
        total_weight = 0.0
        
        for news_item in news_list:
            title = news_item.get('title', '')
            if not title:
                continue
            
            # Calculate time decay
            pub_date = news_item.get('published_date', now)
            if isinstance(pub_date, str):
                pub_date = pd.to_datetime(pub_date)
            
            days_ago = (now - pub_date).days
            weight = decay_factor ** days_ago
            
            # Analyze sentiment
            sentiment = self.analyze_sentiment(title)
            
            # Weighted sum
            for key in ['positive', 'negative', 'neutral']:
                weighted_scores[key] += sentiment.get(key, 0.0) * weight
            
            total_weight += weight
        
        # Normalize
        if total_weight > 0:
            for key in weighted_scores:
                weighted_scores[key] /= total_weight
        else:
            weighted_scores = {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
        
        # Calculate overall sentiment score (-1 to 1)
        sentiment_score = weighted_scores['positive'] - weighted_scores['negative']
        
        return {
            'sentiment_score': sentiment_score,
            'sentiment_positive': weighted_scores['positive'],
            'sentiment_negative': weighted_scores['negative'],
            'sentiment_neutral': weighted_scores['neutral'],
            'news_count': len(news_list)
        }
    
    def extract_sentiment_features(self, news_list: List[Dict]) -> Dict[str, float]:
        """
        Extract all sentiment features.
        
        Args:
            news_list: List of news dictionaries
            
        Returns:
            Dictionary of sentiment features
        """
        return self.calculate_news_sentiment(news_list)
