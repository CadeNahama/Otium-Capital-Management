"""
Fundamental feature engineering module.
Computes valuation, growth, quality, and profitability features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FundamentalFeatures:
    """Generate fundamental-based features."""
    
    def __init__(self):
        """Initialize fundamental feature calculator."""
        logger.info("FundamentalFeatures initialized")
    
    def calculate_valuation_features(self, price: float, metrics: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate valuation-based features.
        
        Args:
            price: Current stock price
            metrics: Dictionary of fundamental metrics
            
        Returns:
            Dictionary of valuation features
        """
        features = {}
        
        # PE-based
        features['pe_ratio'] = metrics.get('pe_ratio', np.nan)
        features['forward_pe'] = metrics.get('forward_pe', np.nan)
        features['peg_ratio'] = metrics.get('peg_ratio', np.nan)
        
        # Price ratios
        features['price_to_book'] = metrics.get('price_to_book', np.nan)
        features['price_to_sales'] = metrics.get('price_to_sales', np.nan)
        features['ev_to_revenue'] = metrics.get('ev_to_revenue', np.nan)
        features['ev_to_ebitda'] = metrics.get('ev_to_ebitda', np.nan)
        
        # Valuation score (lower is better, normalized)
        valuation_metrics = [
            metrics.get('pe_ratio', np.nan),
            metrics.get('price_to_book', np.nan),
            metrics.get('price_to_sales', np.nan)
        ]
        valid_metrics = [m for m in valuation_metrics if not np.isnan(m) and m > 0]
        if valid_metrics:
            features['valuation_score'] = np.mean(valid_metrics)
        else:
            features['valuation_score'] = np.nan
        
        return features
    
    def calculate_growth_features(self, metrics: Dict[str, float], historical: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Calculate growth-based features.
        
        Args:
            metrics: Dictionary of fundamental metrics
            historical: Optional historical fundamental data
            
        Returns:
            Dictionary of growth features
        """
        features = {}
        
        # Revenue growth
        features['revenue_growth'] = metrics.get('revenue_growth', np.nan)
        features['earnings_growth'] = metrics.get('earnings_growth', np.nan)
        features['earnings_quarterly_growth'] = metrics.get('earnings_quarterly_growth', np.nan)
        
        # Historical growth rates if available
        if historical is not None and 'revenue' in historical.columns:
            revenue_series = historical['revenue'].dropna()
            if len(revenue_series) >= 4:
                # YoY growth
                latest = revenue_series.iloc[-1]
                year_ago = revenue_series.iloc[-4] if len(revenue_series) >= 4 else revenue_series.iloc[0]
                if year_ago > 0:
                    features['revenue_yoy_growth'] = (latest / year_ago) - 1
                else:
                    features['revenue_yoy_growth'] = np.nan
        
        if historical is not None and 'net_income' in historical.columns:
            income_series = historical['net_income'].dropna()
            if len(income_series) >= 4:
                latest = income_series.iloc[-1]
                year_ago = income_series.iloc[-4] if len(income_series) >= 4 else income_series.iloc[0]
                if year_ago > 0:
                    features['earnings_yoy_growth'] = (latest / year_ago) - 1
                else:
                    features['earnings_yoy_growth'] = np.nan
        
        return features
    
    def calculate_quality_features(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate quality/profitability features.
        
        Args:
            metrics: Dictionary of fundamental metrics
            
        Returns:
            Dictionary of quality features
        """
        features = {}
        
        # Profitability margins
        features['profit_margin'] = metrics.get('profit_margin', np.nan)
        features['operating_margin'] = metrics.get('operating_margin', np.nan)
        features['gross_margin'] = metrics.get('gross_margin', np.nan)
        features['ebitda_margin'] = metrics.get('ebitda_margin', np.nan)
        
        # Returns
        features['roe'] = metrics.get('return_on_equity', np.nan)
        features['roa'] = metrics.get('return_on_assets', np.nan)
        
        # Financial health
        features['debt_to_equity'] = metrics.get('debt_to_equity', np.nan)
        features['current_ratio'] = metrics.get('current_ratio', np.nan)
        features['quick_ratio'] = metrics.get('quick_ratio', np.nan)
        
        # Quality score (higher is better)
        quality_metrics = [
            metrics.get('return_on_equity', np.nan),
            metrics.get('profit_margin', np.nan),
            metrics.get('operating_margin', np.nan)
        ]
        valid_metrics = [m for m in quality_metrics if not np.isnan(m)]
        if valid_metrics:
            features['quality_score'] = np.mean(valid_metrics)
        else:
            features['quality_score'] = np.nan
        
        return features
    
    def calculate_cashflow_features(self, metrics: Dict[str, float], historical: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Calculate cash flow features.
        
        Args:
            metrics: Dictionary of fundamental metrics
            historical: Optional historical fundamental data
            
        Returns:
            Dictionary of cash flow features
        """
        features = {}
        
        features['operating_cashflow'] = metrics.get('operating_cashflow', np.nan)
        features['free_cashflow'] = metrics.get('free_cashflow', np.nan)
        
        # Cash flow growth if historical available
        if historical is not None and 'free_cashflow' in historical.columns:
            fcf_series = historical['free_cashflow'].dropna()
            if len(fcf_series) >= 4:
                latest = fcf_series.iloc[-1]
                year_ago = fcf_series.iloc[-4] if len(fcf_series) >= 4 else fcf_series.iloc[0]
                if year_ago != 0:
                    features['fcf_yoy_growth'] = (latest / abs(year_ago)) - 1 if year_ago != 0 else np.nan
                else:
                    features['fcf_yoy_growth'] = np.nan
        
        return features
    
    def extract_all_features(
        self,
        price: float,
        metrics: Dict[str, float],
        historical: Optional[pd.DataFrame] = None
    ) -> Dict[str, float]:
        """
        Extract all fundamental features.
        
        Args:
            price: Current stock price
            metrics: Dictionary of fundamental metrics
            historical: Optional historical fundamental data
            
        Returns:
            Dictionary of all fundamental features
        """
        all_features = {}
        
        # Valuation
        all_features.update(self.calculate_valuation_features(price, metrics))
        
        # Growth
        all_features.update(self.calculate_growth_features(metrics, historical))
        
        # Quality
        all_features.update(self.calculate_quality_features(metrics))
        
        # Cash flow
        all_features.update(self.calculate_cashflow_features(metrics, historical))
        
        logger.info(f"Extracted {len(all_features)} fundamental features")
        
        return all_features
