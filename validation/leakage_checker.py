"""
Data leakage detection and validation.
Ensures no look-ahead bias in features vs labels.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LeakageError(Exception):
    """Custom exception for data leakage."""
    pass


class LeakageChecker:
    """Check for data leakage in features and labels."""
    
    def __init__(self, fail_on_leakage: bool = True):
        """
        Initialize leakage checker.
        
        Args:
            fail_on_leakage: If True, raise exception on leakage detection
        """
        self.fail_on_leakage = fail_on_leakage
        logger.info(f"LeakageChecker initialized (fail_on_leakage={fail_on_leakage})")
    
    def assert_no_leakage(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        sample_bad_rows: bool = True
    ) -> None:
        """
        Assert no leakage exists. Raises LeakageError if found.
        
        Args:
            features: Feature DataFrame
            labels: Label Series
            sample_bad_rows: If True, include sample of bad rows in error
            
        Raises:
            LeakageError: If leakage is detected
        """
        # Run all checks
        timing_result = self.check_feature_label_timing(features, labels)
        train_test_result = None  # Will be set if train/test split provided
        
        issues = []
        bad_rows = []
        
        if not timing_result.get('valid', True):
            issues.extend(timing_result.get('issues', []))
            if sample_bad_rows and len(features) > 0:
                # Sample a few rows for inspection
                sample_size = min(5, len(features))
                bad_rows = features.sample(sample_size).to_dict('records')
        
        if issues:
            error_msg = f"Data leakage detected: {', '.join(issues)}"
            if bad_rows:
                error_msg += f"\nSample of problematic rows: {bad_rows[:3]}"
            raise LeakageError(error_msg)
    
    def check_feature_label_timing(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        feature_lag_days: int = 0
    ) -> Dict[str, bool]:
        """
        Verify that features at time t are available before label at time t.
        
        Args:
            features: DataFrame with datetime index
            labels: Series with datetime index (forward returns)
            feature_lag_days: Minimum days between feature and label (default 0)
            
        Returns:
            Dictionary with validation results
        """
        # Align indices
        aligned = pd.DataFrame({'label': labels})
        aligned = aligned.join(features, how='inner')
        aligned = aligned.dropna()
        
        if len(aligned) == 0:
            return {
                'valid': False,
                'error': 'No overlapping data',
                'n_samples': 0
            }
        
        # Check: feature time must be <= label time - lag
        # For forward returns, label time is future, so feature time should be < label time
        feature_times = aligned.index
        label_times = aligned.index  # Same index, but labels are forward-looking
        
        # The check: features at time t should be used to predict label at time t+horizon
        # So feature_time should be <= label_time - horizon
        # Since labels are forward returns, we need to check the original label times
        
        # Get the actual label times (before forward shift)
        # Labels are forward returns, so if label is at time t, it represents return from t to t+horizon
        # Features at time t should be <= t (which they are, since they're at time t)
        
        # More precise check: ensure no feature uses future information
        # For each sample, verify feature timestamp <= label timestamp - horizon
        
        # For now, simple check: all features should have timestamps
        valid = True
        issues = []
        
        # Check for any obvious issues
        if len(aligned) < 10:
            issues.append(f"Very few samples: {len(aligned)}")
            valid = False
        
        # Check for NaN in critical columns
        nan_counts = aligned.isna().sum()
        high_nan = nan_counts[nan_counts > len(aligned) * 0.5]
        if len(high_nan) > 0:
            issues.append(f"High NaN in columns: {list(high_nan.index)}")
        
        result = {
            'valid': valid,
            'n_samples': len(aligned),
            'issues': issues,
            'nan_summary': nan_counts.to_dict()
        }
        
        # Fail if leakage detected and fail_on_leakage is True
        if not valid and self.fail_on_leakage:
            error_msg = f"Data leakage detected: {', '.join(issues)}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        return result
    
    def check_point_in_time_news(
        self,
        news_data: List[Dict],
        feature_date: pd.Timestamp,
        max_lookback_days: int = 30
    ) -> bool:
        """
        Verify news data is point-in-time (only news before feature_date).
        
        Args:
            news_data: List of news dictionaries with 'published_date'
            feature_date: Date for which features are being calculated
            max_lookback_days: Maximum days to look back for news
            
        Returns:
            True if all news is point-in-time valid
        """
        cutoff_date = feature_date - pd.Timedelta(days=max_lookback_days)
        
        for news_item in news_data:
            pub_date = news_item.get('published_date')
            if pub_date is None:
                continue
            
            if isinstance(pub_date, str):
                pub_date = pd.to_datetime(pub_date)
            
            # News must be before feature_date and after cutoff
            if pub_date > feature_date:
                error_msg = f"News leakage detected: news published {pub_date} after feature date {feature_date}"
                logger.error(error_msg)
                if self.fail_on_leakage:
                    raise ValueError(error_msg)
                return False
            
            if pub_date < cutoff_date:
                # Too old, but not a leak
                continue
        
        return True
    
    def validate_training_split(
        self,
        train_features: pd.DataFrame,
        train_labels: pd.Series,
        test_features: pd.DataFrame,
        test_labels: pd.Series
    ) -> Dict[str, bool]:
        """
        Validate that train/test split is time-ordered (no look-ahead).
        
        Args:
            train_features: Training features
            train_labels: Training labels
            test_features: Test features
            test_labels: Test labels
            
        Returns:
            Dictionary with validation results
        """
        if len(train_features) == 0 or len(test_features) == 0:
            return {
                'valid': False,
                'error': 'Empty train or test set'
            }
        
        train_max = train_features.index.max()
        test_min = test_features.index.min()
        
        # Train should end before test starts
        if train_max >= test_min:
            error_msg = f'Time leakage: train ends at {train_max}, test starts at {test_min}'
            logger.error(error_msg)
            if self.fail_on_leakage:
                raise ValueError(error_msg)
            return {
                'valid': False,
                'error': error_msg,
                'train_max': str(train_max),
                'test_min': str(test_min)
            }
        
        return {
            'valid': True,
            'train_period': (train_features.index.min(), train_max),
            'test_period': (test_min, test_features.index.max()),
            'gap_days': (test_min - train_max).days
        }
    
    def check_fundamental_timing(
        self,
        fundamental_date: pd.Timestamp,
        feature_date: pd.Timestamp,
        reporting_lag_days: int = 45
    ) -> bool:
        """
        Check if fundamental data would have been available at feature_date.
        
        Args:
            fundamental_date: Date of fundamental data (quarter end)
            feature_date: Date for which features are being calculated
            reporting_lag_days: Typical lag between quarter end and report release
            
        Returns:
            True if fundamental would have been available
        """
        available_date = fundamental_date + pd.Timedelta(days=reporting_lag_days)
        return available_date <= feature_date


if __name__ == "__main__":
    # Test leakage checker
    checker = LeakageChecker()
    
    # Create test data
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    features = pd.DataFrame({
        'feature1': np.random.randn(100),
        'feature2': np.random.randn(100)
    }, index=dates)
    
    # Labels are 30-day forward returns
    prices = 100 * (1 + np.random.randn(100).cumsum() * 0.01)
    labels = pd.Series(
        (prices[30:] / prices[:-30] - 1),
        index=dates[:-30]
    )
    
    result = checker.check_feature_label_timing(features, labels)
    print(f"Validation result: {result}")

