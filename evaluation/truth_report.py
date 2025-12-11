"""
Truth Report Generator - Comprehensive Model Diagnostics

After each training run, generates a one-page diagnostic report that answers:
- Is the signal real or noise?
- Does it work across different time periods?
- Is the decile inversion stable?
- Should we trust the hit rate?
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List, Tuple
from datetime import datetime
from pathlib import Path
import logging

from evaluation.decile_analysis import compute_decile_analysis
from evaluation.metrics import MetricsTracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_truth_report(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: Optional[pd.Series] = None,
    model_name: str = "ridge_6m_v1",
    train_start: Optional[str] = None,
    train_end: Optional[str] = None,
    test_start: Optional[str] = None,
    test_end: Optional[str] = None,
    output_path: str = "artifacts/truth_report.md"
) -> str:
    """
    Generate comprehensive truth report for model diagnostics.
    
    Args:
        y_pred: Predicted returns
        y_true: Actual realized returns
        dates: Optional date series (same length as y_pred/y_true)
        model_name: Model identifier
        train_start: Training period start date
        train_end: Training period end date
        test_start: Test period start date
        test_end: Test period end date
        output_path: Path to save Markdown report
        
    Returns:
        Path to saved report
    """
    # Remove NaN
    mask = ~(np.isnan(y_pred) | np.isnan(y_true))
    y_pred_clean = y_pred[mask]
    y_true_clean = y_true[mask]
    
    if dates is not None:
        dates_clean = dates[mask]
    else:
        dates_clean = None
    
    # Calculate global metrics
    metrics_tracker = MetricsTracker()
    global_metrics = metrics_tracker.calculate_metrics(y_true_clean, y_pred_clean, model_name=model_name)
    
    # Baseline comparisons
    baseline_zero = metrics_tracker.calculate_baseline_metrics(y_true_clean, "zero")
    baseline_mean = metrics_tracker.calculate_baseline_metrics(y_true_clean, "mean")
    
    # Decile analysis
    decile_results = compute_decile_analysis(
        y_pred_clean,
        y_true_clean,
        n_buckets=10,
        bucket_type="decile"
    )
    
    # Sub-period analysis
    period_metrics = {}
    if dates_clean is not None and len(dates_clean) > 0:
        period_metrics = compute_subperiod_analysis(y_pred_clean, y_true_clean, dates_clean)
    
    # Generate Markdown report
    report = build_markdown_report(
        global_metrics=global_metrics,
        baseline_zero=baseline_zero,
        baseline_mean=baseline_mean,
        decile_results=decile_results,
        period_metrics=period_metrics,
        model_name=model_name,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        n_samples=len(y_pred_clean)
    )
    
    # Save report
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        f.write(report)
    
    logger.info(f"Truth report saved to {output_file}")
    return str(output_file)


def compute_subperiod_analysis(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: pd.Series
) -> Dict[str, Dict]:
    """
    Compute metrics broken down by time period (year or regime).
    
    Args:
        y_pred: Predicted returns
        y_true: Actual returns
        dates: Date series
        
    Returns:
        Dictionary of period -> metrics
    """
    df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'predicted': y_pred,
        'actual': y_true
    })
    
    df['year'] = df['date'].dt.year
    
    period_metrics = {}
    metrics_tracker = MetricsTracker()
    
    # By year
    for year in sorted(df['year'].unique()):
        year_data = df[df['year'] == year]
        if len(year_data) < 10:  # Skip if too few samples
            continue
        
        year_metrics = metrics_tracker.calculate_metrics(
            year_data['actual'].values,
            year_data['predicted'].values,
            model_name=f"year_{year}"
        )
        
        # Decile analysis for this year
        year_decile = compute_decile_analysis(
            year_data['predicted'].values,
            year_data['actual'].values,
            n_buckets=10
        )
        
        period_metrics[f"year_{year}"] = {
            'period': str(year),
            'n_samples': len(year_data),
            'metrics': year_metrics,
            'decile_spread': year_decile.get('top_bottom_spread') if year_decile else None,
            'top_bucket_return': year_decile.get('top_bucket_avg_return') if year_decile else None,
            'bottom_bucket_return': year_decile.get('bottom_bucket_avg_return') if year_decile else None
        }
    
    # By regime (simplified: pre/post 2022)
    if len(df) > 100:
        cutoff_date = pd.Timestamp('2022-01-01')
        pre_2022 = df[df['date'] < cutoff_date]
        post_2022 = df[df['date'] >= cutoff_date]
        
        for regime_name, regime_data in [("pre_2022", pre_2022), ("post_2022", post_2022)]:
            if len(regime_data) < 10:
                continue
            
            regime_metrics = metrics_tracker.calculate_metrics(
                regime_data['actual'].values,
                regime_data['predicted'].values,
                model_name=regime_name
            )
            
            regime_decile = compute_decile_analysis(
                regime_data['predicted'].values,
                regime_data['actual'].values,
                n_buckets=10
            )
            
            period_metrics[regime_name] = {
                'period': regime_name,
                'n_samples': len(regime_data),
                'metrics': regime_metrics,
                'decile_spread': regime_decile.get('top_bottom_spread') if regime_decile else None,
                'top_bucket_return': regime_decile.get('top_bucket_avg_return') if regime_decile else None,
                'bottom_bucket_return': regime_decile.get('bottom_bucket_avg_return') if regime_decile else None
            }
    
    return period_metrics


def build_markdown_report(
    global_metrics: Dict,
    baseline_zero: Dict,
    baseline_mean: Dict,
    decile_results: Dict,
    period_metrics: Dict,
    model_name: str,
    train_start: Optional[str],
    train_end: Optional[str],
    test_start: Optional[str],
    test_end: Optional[str],
    n_samples: int
) -> str:
    """Build Markdown truth report."""
    
    lines = []
    lines.append("# Model Truth Report")
    lines.append("")
    lines.append(f"**Model:** {model_name}")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Data periods
    lines.append("## Data Periods")
    lines.append("")
    if train_start and train_end:
        lines.append(f"- **Training:** {train_start} to {train_end}")
    if test_start and test_end:
        lines.append(f"- **Test:** {test_start} to {test_end}")
    lines.append(f"- **Test Samples:** {n_samples:,}")
    lines.append("")
    
    # Global Metrics
    lines.append("## Global Metrics")
    lines.append("")
    lines.append("### Model Performance")
    lines.append("")
    lines.append(f"| Metric | Model | Baseline (Zero) | Baseline (Mean) |")
    lines.append(f"|--------|-------|----------------|-----------------|")
    lines.append(f"| R² | {global_metrics.get('r2', 0):.4f} | {baseline_zero.get('r2', 0):.4f} | {baseline_mean.get('r2', 0):.4f} |")
    lines.append(f"| RMSE | {global_metrics.get('rmse', 0):.4f} | {baseline_zero.get('rmse', 0):.4f} | {baseline_mean.get('rmse', 0):.4f} |")
    lines.append(f"| Hit Rate | {global_metrics.get('hit_rate', 0):.1%} | {baseline_zero.get('hit_rate', 0.5):.1%} | {baseline_mean.get('hit_rate', 0.5):.1%} |")
    lines.append(f"| Correlation | {global_metrics.get('correlation', 0):.4f} | - | - |")
    lines.append("")
    
    # Interpretation
    r2 = global_metrics.get('r2', 0)
    hit_rate = global_metrics.get('hit_rate', 0)
    baseline_hit = baseline_zero.get('hit_rate', 0.5)
    
    lines.append("### Interpretation")
    lines.append("")
    if r2 < 0:
        lines.append(f"⚠️ **R² = {r2:.4f}** - Model is worse than predicting the mean. Magnitude prediction has no skill.")
    elif r2 < 0.01:
        lines.append(f"⚠️ **R² = {r2:.4f}** - Model has minimal skill. Magnitude prediction is essentially noise.")
    elif r2 < 0.1:
        lines.append(f"✓ **R² = {r2:.4f}** - Model has weak but positive skill.")
    else:
        lines.append(f"✓✓ **R² = {r2:.4f}** - Model has meaningful skill.")
    
    lines.append("")
    if hit_rate > baseline_hit + 0.15:
        lines.append(f"⚠️ **Hit Rate = {hit_rate:.1%}** (vs {baseline_hit:.1%} baseline) - Suspiciously high. Verify metric calculation and check for data issues.")
    elif hit_rate > baseline_hit + 0.05:
        lines.append(f"✓ **Hit Rate = {hit_rate:.1%}** (vs {baseline_hit:.1%} baseline) - Strong directional signal.")
    elif hit_rate > baseline_hit:
        lines.append(f"✓ **Hit Rate = {hit_rate:.1%}** (vs {baseline_hit:.1%} baseline) - Modest directional signal.")
    else:
        lines.append(f"⚠️ **Hit Rate = {hit_rate:.1%}** (vs {baseline_hit:.1%} baseline) - No directional signal.")
    
    lines.append("")
    
    # Decile Analysis
    lines.append("## Decile Analysis")
    lines.append("")
    if decile_results and 'buckets' in decile_results:
        spread = decile_results.get('top_bottom_spread')
        top_return = decile_results.get('top_bucket_avg_return')
        bottom_return = decile_results.get('bottom_bucket_avg_return')
        
        lines.append("### Summary")
        lines.append("")
        if spread is not None:
            if spread > 0:
                lines.append(f"✓ **Top-Bottom Spread: +{spread:.2%}** - Top bucket outperformed bottom bucket.")
            else:
                lines.append(f"⚠️ **Top-Bottom Spread: {spread:.2%}** - **INVERTED SIGNAL** - Top bucket underperformed bottom bucket.")
                lines.append("")
                lines.append("   **This suggests the model learns MEAN REVERSION, not momentum.**")
                lines.append("   - High predicted returns → expect lower actual returns")
                lines.append("   - Low predicted returns → expect higher actual returns")
                lines.append("   - Consider using as contrarian signal or changing target label.")
            lines.append("")
            lines.append(f"- Top bucket (highest predicted) avg return: {top_return:.2%}")
            lines.append(f"- Bottom bucket (lowest predicted) avg return: {bottom_return:.2%}")
        lines.append("")
        
        lines.append("### Detailed Bucket Table")
        lines.append("")
        lines.append("| Bucket | N | Avg Predicted | Avg Actual | Std Actual | +Return % |")
        lines.append("|--------|---|---------------|------------|------------|-----------|")
        
        for bucket in decile_results['buckets']:
            lines.append(
                f"| {bucket['bucket']} | {bucket['n_samples']} | "
                f"{bucket['avg_predicted_return']:.2%} | {bucket['avg_actual_return']:.2%} | "
                f"{bucket['std_actual_return']:.2%} | {bucket['positive_return_pct']:.1f}% |"
            )
        lines.append("")
        lines.append("*Bucket 1 = Lowest predicted returns, Bucket 10 = Highest predicted returns*")
        lines.append("")
        else:
        lines.append("⚠️ Decile analysis not available.")
        lines.append("")
    
    # Sub-Period Analysis
    if period_metrics:
        lines.append("## Sub-Period Analysis")
        lines.append("")
        lines.append("### By Year")
        lines.append("")
        lines.append("| Period | N | R² | Hit Rate | Decile Spread | Top Return | Bottom Return |")
        lines.append("|--------|---|----|----------|---------------|------------|--------------|")
        
        for period_key in sorted(period_metrics.keys()):
            if not period_key.startswith('year_'):
                continue
            period = period_metrics[period_key]
            metrics = period['metrics']
            spread = period.get('decile_spread')
            top = period.get('top_bucket_return')
            bottom = period.get('bottom_bucket_return')
            
            spread_str = f"{spread:.2%}" if spread is not None else "N/A"
            top_str = f"{top:.2%}" if top is not None else "N/A"
            bottom_str = f"{bottom:.2%}" if bottom is not None else "N/A"
            
            lines.append(
                f"| {period['period']} | {period['n_samples']} | "
                f"{metrics.get('r2', 0):.4f} | {metrics.get('hit_rate', 0):.1%} | "
                f"{spread_str} | {top_str} | {bottom_str} |"
            )
        lines.append("")
        
        # Regime analysis
        regime_keys = [k for k in period_metrics.keys() if k.startswith(('pre_', 'post_'))]
        if regime_keys:
            lines.append("### By Regime")
            lines.append("")
            lines.append("| Period | N | R² | Hit Rate | Decile Spread | Top Return | Bottom Return |")
            lines.append("|--------|---|----|----------|---------------|------------|--------------|")
            
            for period_key in sorted(regime_keys):
                period = period_metrics[period_key]
                metrics = period['metrics']
                spread = period.get('decile_spread')
                top = period.get('top_bucket_return')
                bottom = period.get('bottom_bucket_return')
                
                spread_str = f"{spread:.2%}" if spread is not None else "N/A"
                top_str = f"{top:.2%}" if top is not None else "N/A"
                bottom_str = f"{bottom:.2%}" if bottom is not None else "N/A"
                
                lines.append(
                f"| {period['period']} | {period['n_samples']} | "
                    f"{metrics.get('r2', 0):.4f} | {metrics.get('hit_rate', 0):.1%} | "
                    f"{spread_str} | {top_str} | {bottom_str} |"
                )
            lines.append("")
        
        # Stability check
        lines.append("### Stability Assessment")
        lines.append("")
        year_spreads = [
            period_metrics[k].get('decile_spread') 
            for k in period_metrics.keys() 
            if k.startswith('year_') and period_metrics[k].get('decile_spread') is not None
        ]
        
        if len(year_spreads) > 1:
            all_negative = all(s < 0 for s in year_spreads)
            all_positive = all(s > 0 for s in year_spreads)
            mixed = not (all_negative or all_positive)
            
            if all_negative:
                lines.append("✓ **Signal is consistently inverted across all years** - Mean reversion pattern is stable.")
            elif all_positive:
                lines.append("✓ **Signal is consistently positive across all years** - Momentum pattern is stable.")
            elif mixed:
                lines.append("⚠️ **Signal direction varies by year** - Model behavior is unstable. Signal may be regime-dependent.")
            lines.append("")
    else:
        lines.append("⚠️ Sub-period analysis not available (dates required).")
        lines.append("")
    
    # Bottom Line
    lines.append("## Bottom Line")
    lines.append("")
    
    # Determine signal quality
    signal_quality = "UNKNOWN"
    if r2 < 0 and spread is not None and spread < 0:
        signal_quality = "WEAK MEAN REVERSION"
        lines.append("**Signal Quality: WEAK MEAN REVERSION**")
        lines.append("")
        lines.append("- Magnitude prediction has no skill (R² < 0)")
        lines.append("- Directional signal may be useful (check hit rate)")
        lines.append("- Model learns mean reversion (inverted decile spread)")
        lines.append("- **Recommendation:** Use as contrarian signal or change target label")
    elif r2 < 0.01 and hit_rate > baseline_hit + 0.05:
        signal_quality = "WEAK DIRECTIONAL"
        lines.append("**Signal Quality: WEAK DIRECTIONAL**")
        lines.append("")
        lines.append("- Magnitude prediction has minimal skill (R² ≈ 0)")
        lines.append("- Directional signal appears real (hit rate > baseline)")
        lines.append("- **Recommendation:** Use direction only, ignore magnitude")
    elif r2 > 0.1:
        signal_quality = "MODERATE"
        lines.append("**Signal Quality: MODERATE**")
        lines.append("")
        lines.append("- Model has meaningful skill (R² > 0.1)")
        lines.append("- Both direction and magnitude may be useful")
        lines.append("- **Recommendation:** Can use for decision support")
    else:
        signal_quality = "WEAK"
        lines.append("**Signal Quality: WEAK**")
        lines.append("")
        lines.append("- Model has minimal skill")
        lines.append("- **Recommendation:** Treat as noise, do not rely on predictions")
    
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*This report should be reviewed after every model retrain.*")
    lines.append("*If signal quality is WEAK or UNKNOWN, do not use model for decision-making.*")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test truth report generation
    np.random.seed(42)
    n = 1000
    
    # Simulate predictions and actuals
    y_true = np.random.randn(n) * 0.15
    y_pred = -0.3 * y_true + np.random.randn(n) * 0.1  # Inverted signal
    
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    report_path = generate_truth_report(
        y_pred,
        y_true,
        dates=pd.Series(dates),
        model_name="test_model",
        train_start="2020-01-01",
        train_end="2023-12-31",
        test_start="2024-01-01",
        test_end="2024-12-31"
    )
    
    print(f"Test report generated: {report_path}")
