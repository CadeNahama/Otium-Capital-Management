"""
Enhanced Monte Carlo simulation with fat tails and jump diffusion.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging
from scipy.stats import t as t_dist

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedMonteCarlo:
    """Enhanced Monte Carlo with fat tails and jump diffusion."""
    
    def __init__(
        self,
        horizon_days: int = 126,
        n_simulations: int = 10000,
        trading_days_per_year: int = 252,
        random_seed: Optional[int] = None,
        use_fat_tails: bool = True,
        use_jump_diffusion: bool = True
    ):
        """
        Initialize enhanced Monte Carlo simulator.
        
        Args:
            horizon_days: Projection horizon in trading days
            n_simulations: Number of simulation paths
            trading_days_per_year: Trading days per year
            random_seed: Random seed
            use_fat_tails: Use t-distribution for fat tails
            use_jump_diffusion: Include jump diffusion component
        """
        self.horizon_days = horizon_days
        self.n_simulations = n_simulations
        self.trading_days_per_year = trading_days_per_year
        self.use_fat_tails = use_fat_tails
        self.use_jump_diffusion = use_jump_diffusion
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        logger.info(f"EnhancedMonteCarlo: {n_simulations} sims, fat_tails={use_fat_tails}, jumps={use_jump_diffusion}")
    
    def estimate_parameters(self, returns: pd.Series) -> Dict[str, float]:
        """
        Estimate parameters including tail risk.
        
        Args:
            returns: Historical returns
            
        Returns:
            Dictionary of estimated parameters
        """
        returns_clean = returns.dropna()
        
        if len(returns_clean) < 60:
            return {
                'drift': 0.0,
                'volatility': 0.2,
                'skewness': 0.0,
                'kurtosis': 3.0,
                'df': 5.0  # degrees of freedom for t-dist
            }
        
        # Basic parameters
        daily_drift = returns_clean.mean()
        daily_vol = returns_clean.std()
        annual_drift = daily_drift * self.trading_days_per_year
        annual_vol = daily_vol * np.sqrt(self.trading_days_per_year)
        
        # Tail parameters
        skew = returns_clean.skew()
        kurt = returns_clean.kurtosis()
        
        # Estimate degrees of freedom for t-distribution
        # Higher kurtosis -> lower df -> fatter tails
        if kurt > 3:
            df = 6.0 / (kurt - 3)  # Rough estimate
            df = max(3.0, min(df, 30.0))  # Bound between 3 and 30
        else:
            df = 30.0  # Close to normal
        
        # Jump parameters (simplified)
        # Estimate jump frequency and magnitude from extreme returns
        extreme_threshold = 3 * daily_vol
        extreme_returns = returns_clean[abs(returns_clean) > extreme_threshold]
        jump_frequency = len(extreme_returns) / len(returns_clean)
        jump_mean = extreme_returns.mean() if len(extreme_returns) > 0 else 0.0
        jump_vol = extreme_returns.std() if len(extreme_returns) > 0 else daily_vol
        
        return {
            'drift': annual_drift,
            'volatility': annual_vol,
            'skewness': skew,
            'kurtosis': kurt,
            'df': df,
            'jump_frequency': jump_frequency,
            'jump_mean': jump_mean,
            'jump_vol': jump_vol
        }
    
    def simulate_fat_tail_paths(
        self,
        current_price: float,
        drift: float,
        volatility: float,
        df: float = 5.0
    ) -> np.ndarray:
        """
        Simulate paths using t-distribution for fat tails.
        
        Args:
            current_price: Current price
            drift: Annual drift
            volatility: Annual volatility
            df: Degrees of freedom for t-distribution
            
        Returns:
            Array of price paths
        """
        dt = 1.0 / self.trading_days_per_year
        daily_drift = drift * dt
        daily_vol = volatility * np.sqrt(dt)
        
        paths = np.zeros((self.n_simulations, self.horizon_days + 1))
        paths[:, 0] = current_price
        
        # Generate t-distributed shocks
        for t in range(1, self.horizon_days + 1):
            # Standard t-distribution
            t_shocks = t_dist.rvs(df, size=self.n_simulations)
            # Scale to have unit variance
            t_shocks = t_shocks / np.sqrt(df / (df - 2)) if df > 2 else t_shocks
            
            paths[:, t] = paths[:, t-1] * np.exp(
                daily_drift - 0.5 * daily_vol**2 + daily_vol * t_shocks
            )
        
        return paths
    
    def simulate_jump_diffusion_paths(
        self,
        current_price: float,
        drift: float,
        volatility: float,
        jump_frequency: float,
        jump_mean: float,
        jump_vol: float
    ) -> np.ndarray:
        """
        Simulate paths with jump diffusion.
        
        Args:
            current_price: Current price
            drift: Annual drift
            volatility: Annual volatility
            jump_frequency: Probability of jump per day
            jump_mean: Mean jump size
            jump_vol: Jump volatility
            
        Returns:
            Array of price paths
        """
        dt = 1.0 / self.trading_days_per_year
        daily_drift = drift * dt
        daily_vol = volatility * np.sqrt(dt)
        
        paths = np.zeros((self.n_simulations, self.horizon_days + 1))
        paths[:, 0] = current_price
        
        for t in range(1, self.horizon_days + 1):
            # Normal Brownian motion component
            normal_shocks = np.random.normal(0, 1, self.n_simulations)
            
            # Jump component
            jump_occurred = np.random.random(self.n_simulations) < jump_frequency
            jump_shocks = np.random.normal(jump_mean, jump_vol, self.n_simulations)
            jump_component = jump_occurred * jump_shocks
            
            paths[:, t] = paths[:, t-1] * np.exp(
                daily_drift - 0.5 * daily_vol**2 + daily_vol * normal_shocks + jump_component
            )
        
        return paths
    
    def simulate_enhanced(
        self,
        current_price: float,
        returns: pd.Series,
        ml_prediction: Optional[float] = None
    ) -> Dict[str, np.ndarray]:
        """
        Run enhanced simulation.
        
        Args:
            current_price: Current price
            returns: Historical returns
            ml_prediction: Optional ML-predicted return (overrides drift)
            
        Returns:
            Dictionary with simulation results
        """
        params = self.estimate_parameters(returns)
        
        # Use ML prediction if provided
        if ml_prediction is not None:
            params['drift'] = ml_prediction
        
        if self.use_fat_tails and not self.use_jump_diffusion:
            paths = self.simulate_fat_tail_paths(
                current_price, params['drift'], params['volatility'], params['df']
            )
        elif self.use_jump_diffusion:
            paths = self.simulate_jump_diffusion_paths(
                current_price,
                params['drift'],
                params['volatility'],
                params['jump_frequency'],
                params['jump_mean'],
                params['jump_vol']
            )
        else:
            # Standard GBM - use simple numpy implementation
            dt = 1.0 / self.trading_days_per_year
            daily_drift = params['drift'] * dt
            daily_vol = params['volatility'] * np.sqrt(dt)
            
            paths = np.zeros((self.n_simulations, self.horizon_days + 1))
            paths[:, 0] = current_price
            
            random_shocks = np.random.normal(0, 1, (self.n_simulations, self.horizon_days))
            
            for t in range(1, self.horizon_days + 1):
                paths[:, t] = paths[:, t-1] * np.exp(
                    daily_drift - 0.5 * daily_vol**2 + daily_vol * random_shocks[:, t-1]
                )
        
        final_prices = paths[:, -1]
        
        return {
            'paths': paths,
            'final_prices': final_prices,
            'drift': params['drift'],
            'volatility': params['volatility'],
            'params': params
        }
    
    def calculate_percentiles(self, final_prices: np.ndarray, percentiles: list = [5, 25, 50, 75, 95]) -> Dict[int, float]:
        """
        Calculate percentile prices from simulation results.
        
        Args:
            final_prices: Array of final prices from simulations
            percentiles: List of percentiles to calculate
            
        Returns:
            Dictionary mapping percentile -> price
        """
        return {p: np.percentile(final_prices, p) for p in percentiles}
    
    def calculate_probabilities(self, final_prices: np.ndarray, current_price: float) -> Dict[str, float]:
        """
        Calculate probability of various scenarios.
        
        Args:
            final_prices: Array of final prices from simulations
            current_price: Current stock price
            
        Returns:
            Dictionary with probability metrics
        """
        returns = (final_prices / current_price) - 1
        
        probs = {
            'prob_positive': np.mean(returns > 0),
            'prob_negative': np.mean(returns < 0),
            'prob_gt_30pct': np.mean(returns > 0.30),
            'prob_lt_neg20pct': np.mean(returns < -0.20),
            'prob_gt_50pct': np.mean(returns > 0.50),
            'prob_lt_neg30pct': np.mean(returns < -0.30),
        }
        
        return probs

