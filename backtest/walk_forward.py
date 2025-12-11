"""
Walk-forward backtesting and validation module.
Tests model predictions against actual outcomes.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add project root for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data_ingest.training_data_builder import build_training_data
from models.model_trainer import train_ridge_model
from evaluation.decile_analysis import compute_decile_analysis
from validation.leakage_checker import LeakageChecker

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
        
        # Ensure all dates are timezone-naive for comparison
        if hasattr(start_date, 'tz') and start_date.tz is not None:
            start_date = start_date.tz_localize(None)
        if hasattr(end_date, 'tz') and end_date.tz is not None:
            end_date = end_date.tz_localize(None)
        
        # Convert to pandas Timestamp if needed
        start_date = pd.Timestamp(start_date)
        end_date = pd.Timestamp(end_date)
        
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
    
    def run_walk_forward_backtest(
        self,
        tickers: List[str],
        start_date: str,
        end_date: Optional[str],
        horizon_days: int = 126,
        benchmark_tickers: Optional[List[str]] = None,
        alpha: float = 1.0,
        model_name_prefix: str = "walk_forward",
        news_api_key: Optional[str] = None,
        news_provider: str = "finnhub"
    ) -> Dict:
        """
        Run full walk-forward backtest with model training.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date for backtest (YYYY-MM-DD)
            end_date: End date (None = today)
            horizon_days: Forward return horizon
            benchmark_tickers: Optional benchmark tickers
            alpha: Ridge regularization strength
            model_name_prefix: Prefix for model names
            
        Returns:
            Dictionary with backtest results
        """
        logger.info("=" * 80)
        logger.info("WALK-FORWARD BACKTEST")
        logger.info("=" * 80)
        logger.info(f"Tickers: {len(tickers)} tickers ({', '.join(tickers[:5])}{'...' if len(tickers) > 5 else ''})")
        logger.info(f"Period: {start_date} to {end_date or 'today'}")
        logger.info(f"Train: {self.train_months} months, Test: {self.test_months} months")
        logger.info("")
        logger.info("NOTE: This may take several minutes to fetch data for all tickers...")
        logger.info("=" * 80)
        
        # Build full dataset first
        logger.info("Step 1/3: Building full dataset (fetching price & news data)...")
        features_df, labels_series, _ = build_training_data(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            horizon_days=horizon_days,
            benchmark_tickers=benchmark_tickers,
            news_api_key=news_api_key,
            news_provider=news_provider
        )
        
        if features_df.empty:
            logger.error("No data available for backtest")
            return {}
        
        # Ensure datetime index (timezone-naive)
        if not isinstance(features_df.index, pd.DatetimeIndex):
            logger.warning("Features index is not datetime, attempting conversion...")
            try:
                features_df.index = pd.to_datetime(features_df.index)
                labels_series.index = pd.to_datetime(labels_series.index)
            except:
                logger.error("Could not convert index to datetime")
                return {}
        
        # Ensure all timestamps are timezone-naive
        if features_df.index.tz is not None:
            features_df.index = features_df.index.tz_localize(None)
        if labels_series.index.tz is not None:
            labels_series.index = labels_series.index.tz_localize(None)
        
        # Create splits
        logger.info("")
        logger.info("Step 2/3: Creating walk-forward splits...")
        # Convert dates to timezone-naive timestamps
        start_dt = pd.to_datetime(start_date)
        if start_dt.tz is not None:
            start_dt = start_dt.tz_localize(None)
        
        end_dt = None
        if end_date:
            end_dt = pd.to_datetime(end_date)
            if end_dt.tz is not None:
                end_dt = end_dt.tz_localize(None)
        
        splits = self.create_splits(
            features_df,
            start_date=start_dt,
            end_date=end_dt
        )
        
        if not splits:
            logger.error("No valid splits created")
            return {}
        
        logger.info(f"Created {len(splits)} walk-forward periods")
        logger.info("")
        logger.info("Step 3/3: Running backtest for each period...")
        logger.info("=" * 80)
        
        # Run backtest for each split
        all_results = []
        all_predictions = []
        all_actuals = []
        all_dates = []
        
        for i, (train_data, test_data) in enumerate(splits):
            logger.info(f"\n--- Period {i+1}/{len(splits)} ---")
            logger.info(f"Train: {train_data.index[0]} to {train_data.index[-1]} ({len(train_data)} samples)")
            logger.info(f"Test: {test_data.index[0]} to {test_data.index[-1]} ({len(test_data)} samples)")
            
            try:
                # Align train data
                train_features = train_data.copy()
                train_labels = labels_series.loc[train_data.index]
                
                # Remove NaN - ensure mask aligns with DataFrame index
                train_mask = ~(train_features.isna().any(axis=1) | train_labels.isna())
                train_features = train_features.loc[train_mask]
                train_labels = train_labels.loc[train_mask]
                
                if len(train_features) < 50:
                    logger.warning(f"  Insufficient training data ({len(train_features)} samples), skipping")
                    continue
                
                # Train model
                model_name = f"{model_name_prefix}_period_{i+1}"
                logger.info(f"  Training model...")
                
                model, train_metrics = train_ridge_model(
                    train_features,
                    train_labels,
                    model_name=model_name,
                    alpha=alpha,
                    test_size=0.0,  # No internal test split - we use walk-forward test
                    save_path=None  # Don't save intermediate models
                )
                
                # Align test data
                test_features = test_data.copy()
                test_labels = labels_series.loc[test_data.index]
                
                # Remove NaN - ensure mask aligns with DataFrame index
                test_mask = ~(test_features.isna().any(axis=1) | test_labels.isna())
                test_features = test_features.loc[test_mask]
                test_labels = test_labels.loc[test_mask]
                
                if len(test_features) == 0:
                    logger.warning(f"  No valid test data, skipping")
                    continue
                
                # Predict on test set
                logger.info(f"  Making predictions on {len(test_features)} test samples...")
                # Use model's scaler and predict method for batch predictions
                test_features_selected = test_features[[col for col in model.feature_names if col in test_features.columns]].copy()
                for feat in model.feature_names:
                    if feat not in test_features_selected.columns:
                        test_features_selected[feat] = 0.0
                test_features_selected = test_features_selected.fillna(0.0)
                
                X_test_scaled = model.scaler.transform(test_features_selected)
                test_predictions = model.model.predict(X_test_scaled)
                
                # Evaluate
                period_metrics = self.evaluate_predictions(
                    test_predictions,
                    test_labels.values
                )
                
                # Decile analysis
                decile_results = compute_decile_analysis(
                    test_predictions,
                    test_labels.values,
                    n_buckets=10
                )
                
                # Calculate decile spread (top bucket - bottom bucket)
                if decile_results and len(decile_results) >= 10:
                    top_bucket = decile_results[-1]  # Highest predictions
                    bottom_bucket = decile_results[0]  # Lowest predictions
                    decile_spread = top_bucket['mean_actual'] - bottom_bucket['mean_actual']
                else:
                    decile_spread = np.nan
                
                period_result = {
                    'period': i + 1,
                    'train_start': str(train_data.index[0]),
                    'train_end': str(train_data.index[-1]),
                    'test_start': str(test_data.index[0]),
                    'test_end': str(test_data.index[-1]),
                    'n_train': len(train_features),
                    'n_test': len(test_features),
                    **period_metrics,
                    'decile_spread': decile_spread
                }
                
                all_results.append(period_result)
                all_predictions.extend(test_predictions)
                all_actuals.extend(test_labels.values)
                all_dates.extend(test_features.index.tolist())
                
                logger.info(f"  R²: {period_metrics.get('r2', 0):.4f}, Hit Rate: {period_metrics.get('hit_rate', 0)*100:.1f}%")
                
            except Exception as e:
                logger.error(f"  Error in period {i+1}: {e}", exc_info=True)
                continue
        
        if not all_results:
            logger.error("No successful backtest periods")
            return {}
        
        # Aggregate results
        results_df = pd.DataFrame(all_results)
        
        # Overall metrics
        overall_metrics = self.evaluate_predictions(
            np.array(all_predictions),
            np.array(all_actuals)
        )
        
        # Overall decile analysis
        overall_decile = compute_decile_analysis(
            np.array(all_predictions),
            np.array(all_actuals),
            n_buckets=10
        )
        
        if overall_decile and len(overall_decile) >= 10:
            overall_decile_spread = overall_decile[-1]['mean_actual'] - overall_decile[0]['mean_actual']
        else:
            overall_decile_spread = np.nan
        
        # Summary statistics
        summary = {
            'n_periods': len(all_results),
            'total_test_samples': len(all_predictions),
            'overall_r2': overall_metrics.get('r2', 0.0),
            'overall_hit_rate': overall_metrics.get('hit_rate', 0.0),
            'overall_rmse': overall_metrics.get('rmse', 0.0),
            'overall_correlation': overall_metrics.get('correlation', 0.0),
            'overall_decile_spread': overall_decile_spread,
            'mean_period_r2': results_df['r2'].mean(),
            'mean_period_hit_rate': results_df['hit_rate'].mean(),
            'mean_period_decile_spread': results_df['decile_spread'].mean(),
            'std_period_r2': results_df['r2'].std(),
            'std_period_hit_rate': results_df['hit_rate'].std(),
            'period_results': all_results,
            'overall_decile_analysis': overall_decile
        }
        
        logger.info("\n" + "=" * 80)
        logger.info("BACKTEST SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Periods: {summary['n_periods']}")
        logger.info(f"Total test samples: {summary['total_test_samples']}")
        logger.info(f"Overall R²: {summary['overall_r2']:.4f}")
        logger.info(f"Overall Hit Rate: {summary['overall_hit_rate']*100:.1f}%")
        logger.info(f"Overall Decile Spread: {summary['overall_decile_spread']:.4f}")
        logger.info(f"Mean Period R²: {summary['mean_period_r2']:.4f} ± {summary['std_period_r2']:.4f}")
        logger.info(f"Mean Period Hit Rate: {summary['mean_period_hit_rate']*100:.1f}% ± {summary['std_period_hit_rate']*100:.1f}%")
        logger.info("=" * 80)
        
        return summary
    
    def generate_backtest_report(
        self,
        backtest_results: Dict,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate markdown report from walk-forward backtest results.
        
        Args:
            backtest_results: Dictionary from run_walk_forward_backtest
            output_path: Optional path to save report
            
        Returns:
            Path to saved report
        """
        if not backtest_results or 'n_periods' not in backtest_results:
            logger.warning("No backtest results to report")
            return ""
        
        report_lines = []
        report_lines.append("# Walk-Forward Backtest Report")
        report_lines.append("")
        report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
        
        # Summary
        report_lines.append("## Summary")
        report_lines.append("")
        report_lines.append(f"- **Periods Tested:** {backtest_results['n_periods']}")
        report_lines.append(f"- **Total Test Samples:** {backtest_results['total_test_samples']}")
        report_lines.append("")
        report_lines.append("### Overall Performance")
        report_lines.append("")
        report_lines.append(f"- **R²:** {backtest_results['overall_r2']:.4f}")
        report_lines.append(f"- **Hit Rate:** {backtest_results['overall_hit_rate']*100:.1f}%")
        report_lines.append(f"- **RMSE:** {backtest_results['overall_rmse']:.4f}")
        report_lines.append(f"- **Correlation:** {backtest_results['overall_correlation']:.4f}")
        report_lines.append(f"- **Decile Spread:** {backtest_results['overall_decile_spread']:.4f}")
        report_lines.append("")
        report_lines.append("### Period Statistics")
        report_lines.append("")
        report_lines.append(f"- **Mean Period R²:** {backtest_results['mean_period_r2']:.4f} ± {backtest_results['std_period_r2']:.4f}")
        report_lines.append(f"- **Mean Period Hit Rate:** {backtest_results['mean_period_hit_rate']*100:.1f}% ± {backtest_results['std_period_hit_rate']*100:.1f}%")
        report_lines.append(f"- **Mean Decile Spread:** {backtest_results['mean_period_decile_spread']:.4f}")
        report_lines.append("")
        
        # Period-by-period results
        report_lines.append("## Period-by-Period Results")
        report_lines.append("")
        report_lines.append("| Period | Train Period | Test Period | N Train | N Test | R² | Hit Rate | Decile Spread |")
        report_lines.append("|--------|--------------|-------------|---------|--------|----|----------|---------------|")
        
        for result in backtest_results['period_results']:
            train_period = f"{result['train_start'][:10]} to {result['train_end'][:10]}"
            test_period = f"{result['test_start'][:10]} to {result['test_end'][:10]}"
            report_lines.append(
                f"| {result['period']} | {train_period} | {test_period} | "
                f"{result['n_train']} | {result['n_test']} | "
                f"{result.get('r2', 0):.4f} | {result.get('hit_rate', 0)*100:.1f}% | "
                f"{result.get('decile_spread', 0):.4f} |"
            )
        
        report_lines.append("")
        
        # Overall decile analysis
        if backtest_results.get('overall_decile_analysis'):
            report_lines.append("## Overall Decile Analysis")
            report_lines.append("")
            report_lines.append("| Decile | Mean Prediction | Mean Actual | N Samples |")
            report_lines.append("|--------|-----------------|-------------|-----------|")
            
            for i, decile in enumerate(backtest_results['overall_decile_analysis']):
                report_lines.append(
                    f"| {i+1} | {decile['mean_pred']:.4f} | {decile['mean_actual']:.4f} | {decile['n_samples']} |"
                )
            
            report_lines.append("")
        
        report_text = "\n".join(report_lines)
        
        # Save if path provided
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(report_text)
            logger.info(f"Backtest report saved to {output_file}")
            return str(output_file)
        
        return report_text
