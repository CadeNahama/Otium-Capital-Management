"""
Simple, interpretable ML model with confidence scoring.
Ridge regression with core features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import mahalanobis
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleModel:
    """Simple, interpretable model with confidence scoring."""
    
    def __init__(self, alpha: float = 1.0):
        """
        Initialize simple model.
        
        Args:
            alpha: Ridge regularization strength
        """
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, random_state=42)
        self.scaler = StandardScaler()
        self.feature_names = None
        self.training_data_mean = None
        self.training_data_cov = None
        self.training_distances = None  # For quantile-based confidence
        logger.info(f"SimpleModel initialized with alpha={alpha}")
    
    def select_core_features(
        self,
        price_features: pd.DataFrame,
        fundamental_features: Optional[Dict[str, float]] = None,
        sentiment_features: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Select 5-10 core features for simple model.
        
        Args:
            price_features: Price-based features
            fundamental_features: Optional fundamental features
            sentiment_features: Optional sentiment features
            
        Returns:
            DataFrame with selected core features
        """
        core_features = pd.DataFrame(index=price_features.index)
        
        # Price features (always available)
        if 'momentum_60d' in price_features.columns:
            core_features['momentum_60d'] = price_features['momentum_60d']
        if 'momentum_20d' in price_features.columns:
            core_features['momentum_20d'] = price_features['momentum_20d']
        if 'volatility_60d' in price_features.columns:
            core_features['volatility_60d'] = price_features['volatility_60d']
        if 'rsi_14d' in price_features.columns:
            core_features['rsi_14d'] = price_features['rsi_14d']
        if 'beta_60d' in price_features.columns:
            core_features['beta_60d'] = price_features['beta_60d']
        
        # Fundamental features (if available)
        if fundamental_features:
            # Valuation z-score (if we have historical data)
            if 'pe_ratio' in fundamental_features and not np.isnan(fundamental_features['pe_ratio']):
                core_features['pe_ratio'] = fundamental_features['pe_ratio']
            if 'profit_margin' in fundamental_features and not np.isnan(fundamental_features['profit_margin']):
                core_features['profit_margin'] = fundamental_features['profit_margin']
        
        # Sentiment (if available)
        if sentiment_features:
            if 'sentiment_score' in sentiment_features:
                core_features['sentiment_score'] = sentiment_features['sentiment_score']
        
        return core_features
    
    def calculate_confidence(
        self,
        features: np.ndarray,
        training_mean: np.ndarray,
        training_cov: np.ndarray,
        training_distances: Optional[np.ndarray] = None
    ) -> Tuple[str, float, float]:
        """
        Calculate prediction confidence based on distance from training distribution.
        Uses quantile-based buckets from training set distribution.
        
        Args:
            features: Feature vector to evaluate
            training_mean: Mean of training features
            training_cov: Covariance matrix of training features
            training_distances: Pre-computed Mahalanobis distances from training set
            
        Returns:
            Tuple of (confidence_level, distance_score, percentile)
        """
        try:
            # Mahalanobis distance from training distribution
            inv_cov = np.linalg.pinv(training_cov)
            distance = mahalanobis(features, training_mean, inv_cov)
            
            # Use quantile-based buckets if training distances provided
            if training_distances is not None and len(training_distances) > 0:
                percentile = (training_distances <= distance).mean() * 100
                
                # Quantile-based buckets
                if percentile <= 80:
                    confidence = "HIGH"  # In-distribution
                elif percentile <= 95:
                    confidence = "MEDIUM"  # Somewhat unusual
                else:
                    confidence = "LOW"  # Very unusual / out-of-distribution
            else:
                # Fallback to hardcoded thresholds
                if distance < 2.0:
                    confidence = "HIGH"
                    percentile = 50.0  # Estimate
                elif distance < 4.0:
                    confidence = "MEDIUM"
                    percentile = 90.0  # Estimate
                else:
                    confidence = "LOW"
                    percentile = 98.0  # Estimate
            
            return confidence, float(distance), float(percentile)
            
        except Exception as e:
            logger.warning(f"Confidence calculation failed: {e}")
            return "LOW", 999.0, 99.0
    
    def train(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        test_size: float = 0.2
    ) -> Dict[str, float]:
        """
        Train the simple model.
        
        Args:
            features: Feature DataFrame
            labels: Target labels (forward returns)
            test_size: Test set proportion
            
        Returns:
            Dictionary of training metrics
        """
        # Align data
        aligned = pd.DataFrame({'label': labels})
        aligned = aligned.join(features, how='inner')
        aligned = aligned.dropna()
        
        if len(aligned) < 50:
            logger.warning(f"Insufficient data: {len(aligned)} samples")
            return {}
        
        X = aligned.drop('label', axis=1)
        y = aligned['label']
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Time-series split
        split_idx = int(len(aligned) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store training distribution for confidence
        self.training_data_mean = np.mean(X_train_scaled, axis=0)
        self.training_data_cov = np.cov(X_train_scaled.T)
        
        # Calculate Mahalanobis distances for all training samples (for quantile-based confidence)
        try:
            inv_cov = np.linalg.pinv(self.training_data_cov)
            self.training_distances = np.array([
                mahalanobis(X_train_scaled[i], self.training_data_mean, inv_cov)
                for i in range(len(X_train_scaled))
            ])
        except Exception as e:
            logger.warning(f"Could not compute training distances: {e}")
            self.training_distances = None
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        train_r2 = 1 - np.sum((y_train - train_pred) ** 2) / np.sum((y_train - np.mean(y_train)) ** 2)
        test_r2 = 1 - np.sum((y_test - test_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)
        
        train_rmse = np.sqrt(np.mean((y_train - train_pred) ** 2))
        test_rmse = np.sqrt(np.mean((y_test - test_pred) ** 2))
        
        train_hit = np.mean((y_train > 0) == (train_pred > 0))
        test_hit = np.mean((y_test > 0) == (test_pred > 0))
        
        metrics = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_hit_rate': train_hit,
            'test_hit_rate': test_hit,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(self.feature_names)
        }
        
        logger.info(f"Simple model trained: Test R²={test_r2:.3f}, Hit Rate={test_hit:.3f}")
        
        return metrics
    
    def predict_with_confidence(
        self,
        features: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Make prediction with confidence score.
        
        Args:
            features: Feature DataFrame
            
        Returns:
            Dictionary with prediction and confidence
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        # Ensure same features
        if self.feature_names:
            features = features[[col for col in self.feature_names if col in features.columns]]
            # Add missing features as zeros
            for col in self.feature_names:
                if col not in features.columns:
                    features[col] = 0.0
        
        X_scaled = self.scaler.transform(features)
        
        # Predict
        prediction = self.model.predict(X_scaled)[0]
        
        # Calculate confidence (with quantile-based buckets)
        confidence_level, distance, percentile = self.calculate_confidence(
            X_scaled[0],
            self.training_data_mean,
            self.training_data_cov,
            self.training_distances
        )
        
        # Get feature importance (coefficients)
        feature_importance = dict(zip(self.feature_names, self.model.coef_))
        top_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:3]
        
        return {
            'prediction': float(prediction),
            'confidence': confidence_level,
            'confidence_distance': float(distance),
            'confidence_percentile': float(percentile),
            'top_features': top_features
        }
    
    def get_feature_importance(self) -> pd.Series:
        """Get feature importance (coefficients)."""
        if self.model is None:
            return pd.Series()
        
        return pd.Series(self.model.coef_, index=self.feature_names)
    
    def save(self, filepath: str):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'training_mean': self.training_data_mean,
            'training_cov': self.training_data_cov,
            'training_distances': self.training_distances,
            'alpha': self.alpha
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.training_data_mean = data['training_mean']
        self.training_data_cov = data['training_cov']
        self.training_distances = data.get('training_distances', None)
        self.alpha = data['alpha']
        logger.info(f"Model loaded from {filepath}")

