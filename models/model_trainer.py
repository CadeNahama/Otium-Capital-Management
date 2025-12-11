"""
Standardized model training pipeline.
Ridge regression with fixed target and features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import logging
import joblib
from pathlib import Path

from models.simple_model import SimpleModel
from evaluation.metrics import MetricsTracker
from evaluation.decile_analysis import compute_decile_analysis, print_decile_summary, save_decile_analysis
from evaluation.truth_report import generate_truth_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# FROZEN: Target and core features - DO NOT CHANGE
TARGET_HORIZON_DAYS = 126  # 6 months
CORE_FEATURES = [
    'momentum_20d',
    'momentum_60d',
    'volatility_60d',
    'rsi_14d',
    'beta_60d',
    'pe_ratio',  # Will be prefixed with 'fund_' if from fundamentals
    'sentiment_score'  # Will be prefixed with 'sent_' if from sentiment
]


def train_ridge_model(
    features_df: pd.DataFrame,
    labels_series: pd.Series,
    model_name: str = "ridge_6m_v1",
    alpha: float = 1.0,
    test_size: float = 0.2,
    save_path: Optional[str] = None
) -> Tuple[SimpleModel, Dict]:
    """
    Train Ridge model with standardized pipeline.
    
    Args:
        features_df: Feature DataFrame
        labels_series: Target labels (6-month forward returns)
        model_name: Model identifier
        alpha: Ridge regularization strength
        test_size: Test set proportion
        save_path: Optional path to save model
        
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    logger.info(f"Training {model_name} with alpha={alpha}")
    
    # Select core features (with prefix handling)
    selected_features = []
    for feat in CORE_FEATURES:
        # Try exact match first
        if feat in features_df.columns:
            selected_features.append(feat)
        # Try with prefixes
        elif f'fund_{feat}' in features_df.columns:
            selected_features.append(f'fund_{feat}')
        elif f'sent_{feat}' in features_df.columns:
            selected_features.append(f'sent_{feat}')
    
    if len(selected_features) < 3:
        raise ValueError(f"Insufficient core features. Found: {selected_features}")
    
    # Select features
    X = features_df[selected_features].copy()
    y = labels_series.copy()
    
    # Align
    common_idx = X.index.intersection(y.index)
    X = X.loc[common_idx]
    y = y.loc[common_idx]
    
    # Drop NaN
    mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[mask]
    y = y[mask]
    
    if len(X) < 50:
        raise ValueError(f"Insufficient data after cleaning: {len(X)} samples")
    
    logger.info(f"Using {len(selected_features)} features: {selected_features}")
    logger.info(f"Training on {len(X)} samples")
    
    # Initialize model
    model = SimpleModel(alpha=alpha)
    
    # Train
    train_metrics = model.train(X, y, test_size=test_size)
    
    # Calculate baseline metrics
    metrics_tracker = MetricsTracker()
    
    # Split for baseline calculation
    split_idx = int(len(X) * (1 - test_size))
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]
    
    # Baseline 1: Predict 0
    baseline_zero = metrics_tracker.calculate_baseline_metrics(y_test.values, baseline_type="zero")
    
    # Baseline 2: Predict historical mean
    y_train = y.iloc[:split_idx]
    baseline_mean = metrics_tracker.calculate_baseline_metrics(y_test.values, baseline_type="mean")
    baseline_mean['baseline_mean_value'] = float(y_train.mean())
    
    # Get test predictions for comparison
    X_test_scaled = model.scaler.transform(X_test)
    y_test_pred = model.model.predict(X_test_scaled)
    
    # Calculate test metrics
    test_metrics = metrics_tracker.calculate_metrics(
        y_test.values, y_test_pred, model_name=model_name
    )
    
    # Combine all metrics
    full_metrics = {
        **train_metrics,
        **test_metrics,
        'baseline_zero_r2': baseline_zero.get('r2', 0.0),
        'baseline_zero_hit_rate': baseline_zero.get('hit_rate', 0.5),
        'baseline_mean_r2': baseline_mean.get('r2', 0.0),
        'baseline_mean_hit_rate': baseline_mean.get('hit_rate', 0.5),
        'baseline_mean_value': baseline_mean.get('baseline_mean_value', 0.0),
        'model_name': model_name,
        'alpha': alpha,
        'features_used': selected_features
    }
    
    # Save model
    if save_path is None:
        save_path = f"models/{model_name}.pkl"
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    logger.info(f"Model saved to {save_path}")
    
    # Save metrics
    metrics_tracker = MetricsTracker()
    metrics_file = metrics_tracker.save_metrics(
        full_metrics,
        horizon_days=TARGET_HORIZON_DAYS,
        version=model_name
    )
    logger.info(f"Metrics saved to {metrics_file}")
    
    # Compute decile analysis
    logger.info("Computing decile analysis...")
    decile_results = compute_decile_analysis(
        y_test_pred,
        y_test.values,
        n_buckets=10,
        bucket_type="decile"
    )
    
    if decile_results:
        print_decile_summary(decile_results)
        
        # Save decile analysis
        decile_file = Path(save_path).parent / f"{model_name}_decile_analysis.json"
        save_decile_analysis(decile_results, str(decile_file), model_name=model_name)
        full_metrics['decile_analysis_file'] = str(decile_file)
    
    # Generate truth report
    logger.info("Generating truth report...")
    try:
        # Extract dates from test set index if available
        if isinstance(X_test.index, pd.DatetimeIndex):
            test_dates = pd.Series(X_test.index)
        else:
            test_dates = pd.Series([None] * len(X_test))
        
        # Get date range info
        if isinstance(X.index, pd.DatetimeIndex):
            train_start = str(X.index[0]) if len(X) > 0 else None
            train_end = str(X.index[split_idx-1]) if split_idx > 0 and len(X) > split_idx else None
        else:
            train_start = None
            train_end = None
            
        if isinstance(X_test.index, pd.DatetimeIndex):
            test_start = str(X_test.index[0]) if len(X_test) > 0 else None
            test_end = str(X_test.index[-1]) if len(X_test) > 0 else None
        else:
            test_start = None
            test_end = None
        
        truth_report_path = generate_truth_report(
            y_test_pred,
            y_test.values,
            test_dates,
            model_name=model_name,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            output_path=str(Path(save_path).parent / f"truth_report_{model_name}.md")
        )
        full_metrics['truth_report_file'] = truth_report_path
        logger.info(f"Truth report saved to {truth_report_path}")
    except Exception as e:
        logger.warning(f"Could not generate truth report: {e}")
        full_metrics['truth_report_file'] = None
    
    return model, full_metrics


def evaluate_and_log_metrics(
    model: SimpleModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "ridge_6m_v1"
) -> Dict:
    """
    Evaluate model and log metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Model identifier
        
    Returns:
        Dictionary of metrics
    """
    metrics_tracker = MetricsTracker()
    
    # Predict
    X_test_scaled = model.scaler.transform(X_test)
    y_pred = model.model.predict(X_test_scaled)
    
    # Calculate metrics
    metrics = metrics_tracker.calculate_metrics(y_test.values, y_pred, model_name=model_name)
    
    # Baselines
    baseline_zero = metrics_tracker.calculate_baseline_metrics(y_test.values, "zero")
    baseline_mean = metrics_tracker.calculate_baseline_metrics(y_test.values, "mean")
    
    full_metrics = {
        **metrics,
        'baseline_zero_r2': baseline_zero.get('r2', 0.0),
        'baseline_zero_hit_rate': baseline_zero.get('hit_rate', 0.5),
        'baseline_mean_r2': baseline_mean.get('r2', 0.0),
        'baseline_mean_hit_rate': baseline_mean.get('hit_rate', 0.5)
    }
    
    return full_metrics


def load_ridge_model_and_metadata(model_path: str) -> Tuple[SimpleModel, Dict]:
    """
    Load trained Ridge model and return with metadata.
    
    Args:
        model_path: Path to saved model (.pkl file)
        
    Returns:
        Tuple of (model, metadata_dict)
    """
    logger.info(f"Loading model from {model_path}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load model
    model = SimpleModel()
    model.load(model_path)
    
    # Build metadata
    metadata = {
        'model_path': model_path,
        'feature_names': model.feature_names if hasattr(model, 'feature_names') else [],
        'alpha': model.alpha if hasattr(model, 'alpha') else None
    }
    
    logger.info(f"Model loaded: {len(metadata['feature_names'])} features")
    
    return model, metadata

