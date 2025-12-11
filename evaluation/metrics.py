"""
Evaluation metrics tracking and storage.
Saves honest performance metrics for model comparison.
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsTracker:
    """Track and store model evaluation metrics."""
    
    def __init__(self, metrics_dir: str = "evaluation/results"):
        """
        Initialize metrics tracker.
        
        Args:
            metrics_dir: Directory to save metrics JSON files
        """
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"MetricsTracker initialized: {metrics_dir}")
    
    def calculate_baseline_metrics(
        self,
        y_test: np.ndarray,
        baseline_type: str = "zero"
    ) -> Dict[str, float]:
        """
        Calculate baseline model metrics.
        
        Args:
            y_test: Actual test labels
            baseline_type: "zero" (predict 0) or "mean" (predict historical mean)
            
        Returns:
            Dictionary of baseline metrics
        """
        if baseline_type == "zero":
            y_pred = np.zeros_like(y_test)
        elif baseline_type == "mean":
            y_pred = np.full_like(y_test, np.mean(y_test))
        else:
            raise ValueError(f"Unknown baseline type: {baseline_type}")
        
        return self.calculate_metrics(y_test, y_pred, model_name=f"baseline_{baseline_type}")
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: Actual labels
            y_pred: Predicted labels
            model_name: Name of model
            
        Returns:
            Dictionary of metrics
        """
        # Remove NaN
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {}
        
        # R²
        ss_res = np.sum((y_true_clean - y_pred_clean) ** 2)
        ss_tot = np.sum((y_true_clean - np.mean(y_true_clean)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        # RMSE
        rmse = np.sqrt(np.mean((y_true_clean - y_pred_clean) ** 2))
        
        # MAE
        mae = np.mean(np.abs(y_true_clean - y_pred_clean))
        
        # Hit rate (directional accuracy)
        hit_rate = np.mean((y_true_clean > 0) == (y_pred_clean > 0))
        
        # Correlation
        if len(y_true_clean) > 1:
            correlation = np.corrcoef(y_true_clean, y_pred_clean)[0, 1]
        else:
            correlation = 0.0
        
        # Top vs bottom bucket test
        # Sort predictions, compare top tercile vs bottom tercile realized returns
        sorted_indices = np.argsort(y_pred_clean)
        n = len(sorted_indices)
        top_third = sorted_indices[-n//3:]
        bottom_third = sorted_indices[:n//3]
        
        top_return = np.mean(y_true_clean[top_third])
        bottom_return = np.mean(y_true_clean[bottom_third])
        spread = top_return - bottom_return
        
        metrics = {
            'model_name': model_name,
            'r2': float(r2),
            'rmse': float(rmse),
            'mae': float(mae),
            'hit_rate': float(hit_rate),
            'correlation': float(correlation),
            'top_tercile_return': float(top_return),
            'bottom_tercile_return': float(bottom_return),
            'spread': float(spread),
            'n_samples': int(len(y_true_clean))
        }
        
        return metrics
    
    def save_metrics(
        self,
        metrics: Dict,
        horizon_days: int = 126,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        version: Optional[str] = None
    ) -> str:
        """
        Save metrics to JSON file.
        
        Args:
            metrics: Dictionary of metrics
            horizon_days: Prediction horizon
            test_start: Test period start date
            test_end: Test period end date
            version: Model version identifier
            
        Returns:
            Path to saved metrics file
        """
        # Add metadata
        full_metrics = {
            **metrics,
            'horizon_days': horizon_days,
            'test_start': test_start or datetime.now().strftime('%Y-%m-%d'),
            'test_end': test_end or datetime.now().strftime('%Y-%m-%d'),
            'evaluation_date': datetime.now().isoformat(),
            'version': version or 'v1'
        }
        
        # Generate filename
        model_name = metrics.get('model_name', 'model')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_{timestamp}.json"
        filepath = self.metrics_dir / filename
        
        # Save
        with open(filepath, 'w') as f:
            json.dump(full_metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {filepath}")
        return str(filepath)
    
    def load_latest_metrics(self, model_name: str) -> Optional[Dict]:
        """
        Load latest metrics for a model.
        
        Args:
            model_name: Name of model
            
        Returns:
            Latest metrics dictionary or None
        """
        pattern = f"{model_name}_*.json"
        files = list(self.metrics_dir.glob(pattern))
        
        if not files:
            return None
        
        # Get most recent
        latest_file = max(files, key=lambda p: p.stat().st_mtime)
        
        with open(latest_file, 'r') as f:
            return json.load(f)
    
    def compare_models(self, model_names: List[str]) -> pd.DataFrame:
        """
        Compare multiple models' metrics.
        
        Args:
            model_names: List of model names to compare
            
        Returns:
            DataFrame with comparison
        """
        all_metrics = []
        
        for model_name in model_names:
            metrics = self.load_latest_metrics(model_name)
            if metrics:
                all_metrics.append(metrics)
        
        if not all_metrics:
            return pd.DataFrame()
        
        return pd.DataFrame(all_metrics)


def load_metrics(metrics_path: Optional[str] = None, model_name: Optional[str] = None, metrics_dir: str = "artifacts") -> Optional[Dict]:
    """
    Load metrics from JSON file.
    
    Args:
        metrics_path: Direct path to metrics JSON file (if provided)
        model_name: Model name to load latest metrics (if metrics_path not provided)
        metrics_dir: Directory to search for metrics
        
    Returns:
        Metrics dictionary or None
    """
    if metrics_path:
        try:
            with open(metrics_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load metrics from {metrics_path}: {e}")
            return None
    elif model_name:
        tracker = MetricsTracker(metrics_dir=metrics_dir)
        return tracker.load_latest_metrics(model_name)
    else:
        return None


if __name__ == "__main__":
    # Test metrics tracker
    tracker = MetricsTracker()
    
    # Simulate test results
    y_true = np.random.randn(100) * 0.1
    y_pred = y_true + np.random.randn(100) * 0.05
    
    metrics = tracker.calculate_metrics(y_true, y_pred, model_name="test_model")
    print(f"Metrics: {metrics}")
    
    # Save
    filepath = tracker.save_metrics(metrics, horizon_days=126)
    print(f"Saved to: {filepath}")

