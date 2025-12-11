"""
Walk-forward backtesting and validation module.
Tests model predictions against actual outcomes.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WalkForwardBacktest:
    """Walk-forward cross-validation and backtesting."""
    
    def __init__(
        self,
        train_months: int = 12,
        test_months: int = 1,
        retrain_frequency: str = "monthly"
    ):
        """
        Initialize walk-forward backtest.
        
        Args:
            train_months: Training period in months
            test_months: Test period in months
            retrain_frequency: 'monthly' or 'quarterly'
        """
        self.train_months = train_months
        self.test_months = test_months
        self.retrain_frequency = retrain_frequency
        logger.info(f"WalkForwardBacktest: train={train_months}mo, test={test_months}mo")
    
    def create_splits(
        self,
        data: pd.DataFrame,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Create walk-forward train/test splits.
        
        Args:
            data: Full dataset with datetime index
            start_date: Start date for backtest
            end_date: End date for backtest
            
        Returns:
            List of (train, test) DataFrame tuples
        """
        if start_date is None:
            start_date = data.index.min()
        if end_date is None:
            end_date = data.index.max()
        
        splits = []
        current_date = start_date
        
        while current_date < end_date:
            # Training period
            train_end = current_date + pd.DateOffset(months=self.train_months)
            train_data = data[(data.index >= current_date) & (data.index < train_end)]
            
            # Test period
            test_start = train_end
            test_end = test_start + pd.DateOffset(months=self.test_months)
            test_data = data[(data.index >= test_start) & (data.index < test_end)]
            
            if len(train_data) > 60 and len(test_data) > 0:
                splits.append((train_data, test_data))
            
            # Move forward
            if self.retrain_frequency == "monthly":
                current_date += pd.DateOffset(months=1)
            else:
                current_date += pd.DateOffset(months=3)
            
            if current_date >= end_date:
                break
        
        logger.info(f"Created {len(splits)} walk-forward splits")
        return splits
    
    def evaluate_predictions(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate prediction accuracy.
        
        Args:
            predictions: Predicted returns
            actuals: Actual returns
            
        Returns:
            Dictionary of evaluation metrics
        """
        if len(predictions) != len(actuals):
            logger.warning("Mismatch in prediction/actual lengths")
            return {}
        
        # Remove NaN
        mask = ~(np.isnan(predictions) | np.isnan(actuals))
        pred_clean = predictions[mask]
        actual_clean = actuals[mask]
        
        if len(pred_clean) == 0:
            return {}
        
        metrics = {}
        
        # R²
        ss_res = np.sum((actual_clean - pred_clean) ** 2)
        ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
        metrics['r2'] = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        # RMSE
        metrics['rmse'] = np.sqrt(np.mean((actual_clean - pred_clean) ** 2))
        
        # MAE
        metrics['mae'] = np.mean(np.abs(actual_clean - pred_clean))
        
        # Hit rate (correct direction)
        metrics['hit_rate'] = np.mean((actual_clean > 0) == (pred_clean > 0))
        
        # Calibration (percentile accuracy)
        # Check if predictions are well-calibrated
        pred_percentiles = np.percentile(pred_clean, [10, 25, 50, 75, 90])
        actual_percentiles = np.percentile(actual_clean, [10, 25, 50, 75, 90])
        metrics['calibration_error'] = np.mean(np.abs(pred_percentiles - actual_percentiles))
        
        # Correlation
        if len(pred_clean) > 1:
            metrics['correlation'] = np.corrcoef(pred_clean, actual_clean)[0, 1]
        else:
            metrics['correlation'] = 0.0
        
        return metrics
    
    def backtest_model(
        self,
        prices: pd.Series,
        predictions: pd.Series,
        horizon_days: int = 126
    ) -> Dict[str, float]:
        """
        Backtest model predictions against actual outcomes.
        
        Args:
            prices: Historical prices
            predictions: Historical predictions (aligned with prices)
            horizon_days: Prediction horizon
            
        Returns:
            Dictionary of backtest metrics
        """
        # Calculate actual forward returns
        actual_returns = (prices.shift(-horizon_days) / prices - 1)
        
        # Align predictions and actuals
        aligned = pd.DataFrame({
            'prediction': predictions,
            'actual': actual_returns
        }).dropna()
        
        if len(aligned) < 10:
            logger.warning("Insufficient data for backtest")
            return {}
        
        metrics = self.evaluate_predictions(
            aligned['prediction'].values,
            aligned['actual'].values
        )
        
        # Additional metrics
        metrics['n_predictions'] = len(aligned)
        metrics['mean_prediction'] = aligned['prediction'].mean()
        metrics['mean_actual'] = aligned['actual'].mean()
        metrics['prediction_std'] = aligned['prediction'].std()
        metrics['actual_std'] = aligned['actual'].std()
        
        return metrics
    
    def generate_backtest_report(
        self,
        backtest_results: List[Dict[str, float]]
    ) -> pd.DataFrame:
        """
        Generate summary report from backtest results.
        
        Args:
            backtest_results: List of backtest metric dictionaries
            
        Returns:
            Summary DataFrame
        """
        if not backtest_results:
            return pd.DataFrame()
        
        df = pd.DataFrame(backtest_results)
        
        summary = {
            'mean_r2': df['r2'].mean() if 'r2' in df.columns else np.nan,
            'mean_hit_rate': df['hit_rate'].mean() if 'hit_rate' in df.columns else np.nan,
            'mean_rmse': df['rmse'].mean() if 'rmse' in df.columns else np.nan,
            'mean_correlation': df['correlation'].mean() if 'correlation' in df.columns else np.nan,
            'n_periods': len(df)
        }
        
        return pd.DataFrame([summary])
