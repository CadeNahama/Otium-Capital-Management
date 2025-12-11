"""
Decile/Bucket Analysis for Model Evaluation.
More useful than raw R² for decision support.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_decile_analysis(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    n_buckets: int = 10,
    bucket_type: str = "decile"
) -> Dict:
    """
    Compute decile/quintile analysis.
    
    Args:
        y_pred: Predicted returns
        y_true: Actual realized returns
        n_buckets: Number of buckets (5 for quintiles, 10 for deciles)
        bucket_type: "decile" or "quintile"
        
    Returns:
        Dictionary with bucket analysis results
    """
    # Remove NaN
    mask = ~(np.isnan(y_pred) | np.isnan(y_true))
    y_pred_clean = y_pred[mask]
    y_true_clean = y_true[mask]
    
    if len(y_pred_clean) < n_buckets:
        logger.warning(f"Insufficient samples ({len(y_pred_clean)}) for {n_buckets} buckets")
        return {}
    
    # Create buckets based on predicted returns
    df = pd.DataFrame({
        'predicted': y_pred_clean,
        'actual': y_true_clean
    })
    
    # Sort by predicted return
    df = df.sort_values('predicted')
    
    # Assign bucket numbers (1 = lowest predicted, n_buckets = highest predicted)
    df['bucket'] = pd.qcut(df['predicted'], q=n_buckets, labels=False, duplicates='drop') + 1
    
    # Compute statistics per bucket
    bucket_stats = []
    for bucket_num in range(1, n_buckets + 1):
        bucket_data = df[df['bucket'] == bucket_num]
        if len(bucket_data) == 0:
            continue
            
        bucket_stats.append({
            'bucket': int(bucket_num),
            'n_samples': len(bucket_data),
            'avg_predicted_return': float(bucket_data['predicted'].mean()),
            'avg_actual_return': float(bucket_data['actual'].mean()),
            'std_actual_return': float(bucket_data['actual'].std()),
            'median_actual_return': float(bucket_data['actual'].median()),
            'min_predicted': float(bucket_data['predicted'].min()),
            'max_predicted': float(bucket_data['predicted'].max()),
            'min_actual': float(bucket_data['actual'].min()),
            'max_actual': float(bucket_data['actual'].max()),
            'positive_return_pct': float((bucket_data['actual'] > 0).mean() * 100)
        })
    
    # Overall statistics
    top_bucket = bucket_stats[-1] if bucket_stats else None
    bottom_bucket = bucket_stats[0] if bucket_stats else None
    
    spread = None
    if top_bucket and bottom_bucket:
        spread = top_bucket['avg_actual_return'] - bottom_bucket['avg_actual_return']
    
    results = {
        'bucket_type': bucket_type,
        'n_buckets': n_buckets,
        'total_samples': len(y_pred_clean),
        'buckets': bucket_stats,
        'top_bottom_spread': float(spread) if spread is not None else None,
        'top_bucket_avg_return': float(top_bucket['avg_actual_return']) if top_bucket else None,
        'bottom_bucket_avg_return': float(bottom_bucket['avg_actual_return']) if bottom_bucket else None,
    }
    
    return results


def print_decile_summary(results: Dict) -> None:
    """Print a readable summary of decile analysis."""
    if not results or 'buckets' not in results:
        logger.warning("No bucket analysis results to print")
        return
    
    print("\n" + "=" * 80)
    print(f"{results['bucket_type'].upper()} ANALYSIS")
    print("=" * 80)
    print(f"Total samples: {results['total_samples']}")
    print(f"Number of buckets: {results['n_buckets']}")
    
    if results.get('top_bottom_spread') is not None:
        print(f"\nTop-Bottom Spread: {results['top_bottom_spread']:.2%}")
        print(f"  Top bucket avg return: {results['top_bucket_avg_return']:.2%}")
        print(f"  Bottom bucket avg return: {results['bottom_bucket_avg_return']:.2%}")
    
    print("\nBucket Details:")
    print("-" * 80)
    print(f"{'Bucket':<8} {'N':<6} {'Avg Pred':<12} {'Avg Actual':<12} {'Std':<10} {'+Return %':<10}")
    print("-" * 80)
    
    for bucket in results['buckets']:
        print(f"{bucket['bucket']:<8} "
              f"{bucket['n_samples']:<6} "
              f"{bucket['avg_predicted_return']:>11.2%} "
              f"{bucket['avg_actual_return']:>11.2%} "
              f"{bucket['std_actual_return']:>9.2%} "
              f"{bucket['positive_return_pct']:>9.1f}%")
    
    print("=" * 80)
    print("\nInterpretation:")
    print("  - Bucket 1 = Lowest predicted returns")
    print(f"  - Bucket {results['n_buckets']} = Highest predicted returns")
    if results.get('top_bottom_spread') is not None and results['top_bottom_spread'] > 0:
        print(f"  - ✓ Top bucket outperformed bottom by {results['top_bottom_spread']:.2%}")
    else:
        print("  - ⚠ No clear separation between top and bottom buckets")


def save_decile_analysis(
    results: Dict,
    output_path: str,
    model_name: str = "ridge_6m_v1"
) -> str:
    """Save decile analysis to JSON file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        'model_name': model_name,
        'timestamp': pd.Timestamp.now().isoformat(),
        **results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    logger.info(f"Decile analysis saved to {output_file}")
    return str(output_file)

