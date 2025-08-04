#!/usr/bin/env python3
"""
Comprehensive Evaluation Metrics for DRL-LSTM Hybrid Trading System
Implements advanced portfolio evaluation metrics including CVaR, Sharpe ratio, and drawdown analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

class PortfolioEvaluator:
    """
    Comprehensive portfolio evaluation with advanced risk metrics.
    """
    
    def __init__(self, trading_days_per_year=252):
        """
        Initialize portfolio evaluator.
        
        Args:
            trading_days_per_year (int): Number of trading days per year
        """
        self.trading_days_per_year = trading_days_per_year
        self.risk_free_rate = 0.02  # 2% annual risk-free rate
        
    def calculate_returns(self, portfolio_values):
        """
        Calculate portfolio returns from values.
        
        Args:
            portfolio_values (np.array or list): Portfolio values over time
            
        Returns:
            np.array: Daily returns
        """
        portfolio_values = np.array(portfolio_values)
        
        if len(portfolio_values) < 2:
            return np.array([])
        
        returns = (portfolio_values[1:] - portfolio_values[:-1]) / portfolio_values[:-1]
        return returns
    
    def cumulative_return(self, portfolio_values):
        """
        Calculate total cumulative return.
        
        Args:
            portfolio_values (np.array): Portfolio values
            
        Returns:
            float: Total cumulative return
        """
        if len(portfolio_values) < 2:
            return 0.0
        
        return (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
    
    def annualized_return(self, portfolio_values):
        """
        Calculate annualized return.
        
        Args:
            portfolio_values (np.array): Portfolio values
            
        Returns:
            float: Annualized return
        """
        if len(portfolio_values) < 2:
            return 0.0
        
        total_return = self.cumulative_return(portfolio_values)
        num_years = len(portfolio_values) / self.trading_days_per_year
        
        if num_years <= 0:
            return 0.0
        
        annualized = (1 + total_return) ** (1 / num_years) - 1
        return annualized
    
    def volatility(self, returns, annualized=True):
        """
        Calculate portfolio volatility.
        
        Args:
            returns (np.array): Daily returns
            annualized (bool): Whether to annualize the volatility
            
        Returns:
            float: Volatility
        """
        if len(returns) < 2:
            return 0.0
        
        vol = np.std(returns)
        
        if annualized:
            vol *= np.sqrt(self.trading_days_per_year)
        
        return vol
    
    def sharpe_ratio(self, returns, risk_free_rate=None):
        """
        Calculate Sharpe ratio.
        
        Args:
            returns (np.array): Daily returns
            risk_free_rate (float): Annual risk-free rate
            
        Returns:
            float: Sharpe ratio
        """
        if risk_free_rate is None:
            risk_free_rate = self.risk_free_rate
        
        if len(returns) < 2:
            return 0.0
        
        # Convert annual risk-free rate to daily
        daily_rf_rate = risk_free_rate / self.trading_days_per_year
        
        excess_returns = returns - daily_rf_rate
        
        if np.std(excess_returns) == 0:
            return 0.0
        
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(self.trading_days_per_year)
        return sharpe
    
    def sortino_ratio(self, returns, risk_free_rate=None):
        """
        Calculate Sortino ratio (downside risk-adjusted return).
        
        Args:
            returns (np.array): Daily returns
            risk_free_rate (float): Annual risk-free rate
            
        Returns:
            float: Sortino ratio
        """
        if risk_free_rate is None:
            risk_free_rate = self.risk_free_rate
        
        if len(returns) < 2:
            return 0.0
        
        daily_rf_rate = risk_free_rate / self.trading_days_per_year
        excess_returns = returns - daily_rf_rate
        
        # Downside deviation (only negative returns)
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf if np.mean(excess_returns) > 0 else 0.0
        
        downside_deviation = np.std(downside_returns) * np.sqrt(self.trading_days_per_year)
        
        if downside_deviation == 0:
            return 0.0
        
        sortino = np.mean(excess_returns) * np.sqrt(self.trading_days_per_year) / downside_deviation
        return sortino
    
    def maximum_drawdown(self, portfolio_values):
        """
        Calculate maximum drawdown.
        
        Args:
            portfolio_values (np.array): Portfolio values
            
        Returns:
            dict: Maximum drawdown info
        """
        if len(portfolio_values) < 2:
            return {'max_drawdown': 0.0, 'peak': 0, 'trough': 0, 'recovery': None}
        
        portfolio_values = np.array(portfolio_values)
        
        # Calculate running maximum (peak)
        peak = np.maximum.accumulate(portfolio_values)
        
        # Calculate drawdown
        drawdown = (portfolio_values - peak) / peak
        
        # Find maximum drawdown
        max_dd_idx = np.argmin(drawdown)
        max_drawdown = drawdown[max_dd_idx]
        
        # Find peak before maximum drawdown
        peak_idx = np.argmax(peak[:max_dd_idx+1])
        
        # Find recovery point (first point after trough that reaches new high)
        recovery_idx = None
        trough_value = portfolio_values[max_dd_idx]
        peak_value = portfolio_values[peak_idx]
        
        for i in range(max_dd_idx + 1, len(portfolio_values)):
            if portfolio_values[i] >= peak_value:
                recovery_idx = i
                break
        
        return {
            'max_drawdown': abs(max_drawdown),
            'peak': peak_idx,
            'trough': max_dd_idx,
            'recovery': recovery_idx,
            'peak_value': peak_value,
            'trough_value': trough_value,
            'drawdown_duration': max_dd_idx - peak_idx,
            'recovery_duration': (recovery_idx - max_dd_idx) if recovery_idx else None
        }
    
    def calculate_cvar(self, returns, confidence_level=0.05):
        """
        Calculate Conditional Value at Risk (CVaR).
        
        Args:
            returns (np.array): Daily returns
            confidence_level (float): Confidence level (e.g., 0.05 for 5% CVaR)
            
        Returns:
            dict: CVaR analysis
        """
        if len(returns) < 10:
            return {'cvar': 0.0, 'var': 0.0, 'expected_shortfall': 0.0}
        
        returns = np.array(returns)
        sorted_returns = np.sort(returns)
        
        # Calculate VaR (Value at Risk)
        var_index = int(confidence_level * len(sorted_returns))
        var = sorted_returns[var_index] if var_index < len(sorted_returns) else sorted_returns[0]
        
        # Calculate CVaR (Expected Shortfall)
        cvar_returns = sorted_returns[:var_index+1] if var_index < len(sorted_returns) else [sorted_returns[0]]
        cvar = np.mean(cvar_returns)
        
        # Calculate expected shortfall (average of returns below VaR)
        shortfall_returns = returns[returns <= var]
        expected_shortfall = np.mean(shortfall_returns) if len(shortfall_returns) > 0 else 0.0
        
        return {
            'cvar': cvar,
            'var': var,
            'expected_shortfall': expected_shortfall,
            'confidence_level': confidence_level,
            'num_tail_observations': len(cvar_returns)
        }
    
    def calmar_ratio(self, portfolio_values):
        """
        Calculate Calmar ratio (annualized return / maximum drawdown).
        
        Args:
            portfolio_values (np.array): Portfolio values
            
        Returns:
            float: Calmar ratio
        """
        ann_return = self.annualized_return(portfolio_values)
        max_dd = self.maximum_drawdown(portfolio_values)['max_drawdown']
        
        if max_dd == 0:
            return np.inf if ann_return > 0 else 0.0
        
        return ann_return / max_dd
    
    def information_ratio(self, portfolio_returns, benchmark_returns):
        """
        Calculate Information ratio (active return / tracking error).
        
        Args:
            portfolio_returns (np.array): Portfolio returns
            benchmark_returns (np.array): Benchmark returns
            
        Returns:
            float: Information ratio
        """
        if len(portfolio_returns) != len(benchmark_returns) or len(portfolio_returns) < 2:
            return 0.0
        
        active_returns = portfolio_returns - benchmark_returns
        
        if np.std(active_returns) == 0:
            return 0.0
        
        ir = np.mean(active_returns) / np.std(active_returns) * np.sqrt(self.trading_days_per_year)
        return ir
    
    def beta(self, portfolio_returns, market_returns):
        """
        Calculate portfolio beta.
        
        Args:
            portfolio_returns (np.array): Portfolio returns
            market_returns (np.array): Market returns
            
        Returns:
            float: Beta
        """
        if len(portfolio_returns) != len(market_returns) or len(portfolio_returns) < 2:
            return 1.0
        
        covariance = np.cov(portfolio_returns, market_returns)[0, 1]
        market_variance = np.var(market_returns)
        
        if market_variance == 0:
            return 1.0
        
        return covariance / market_variance
    
    def alpha(self, portfolio_returns, market_returns, risk_free_rate=None):
        """
        Calculate Jensen's alpha.
        
        Args:
            portfolio_returns (np.array): Portfolio returns
            market_returns (np.array): Market returns
            risk_free_rate (float): Risk-free rate
            
        Returns:
            float: Alpha
        """
        if risk_free_rate is None:
            risk_free_rate = self.risk_free_rate
        
        daily_rf_rate = risk_free_rate / self.trading_days_per_year
        
        portfolio_excess = np.mean(portfolio_returns) - daily_rf_rate
        market_excess = np.mean(market_returns) - daily_rf_rate
        
        portfolio_beta = self.beta(portfolio_returns, market_returns)
        
        alpha = portfolio_excess - portfolio_beta * market_excess
        return alpha * self.trading_days_per_year  # Annualized
    
    def comprehensive_evaluation(self, portfolio_values, benchmark_values=None, 
                                market_values=None, start_date=None, end_date=None):
        """
        Perform comprehensive portfolio evaluation.
        
        Args:
            portfolio_values (np.array): Portfolio values
            benchmark_values (np.array): Benchmark values (optional)
            market_values (np.array): Market index values (optional)
            start_date (str): Start date
            end_date (str): End date
            
        Returns:
            dict: Comprehensive evaluation results
        """
        portfolio_values = np.array(portfolio_values)
        
        if len(portfolio_values) < 2:
            return {'error': 'Insufficient data for evaluation'}
        
        # Calculate returns
        portfolio_returns = self.calculate_returns(portfolio_values)
        
        # Basic metrics
        results = {
            'total_return': self.cumulative_return(portfolio_values),
            'annualized_return': self.annualized_return(portfolio_values),
            'volatility': self.volatility(portfolio_returns),
            'sharpe_ratio': self.sharpe_ratio(portfolio_returns),
            'sortino_ratio': self.sortino_ratio(portfolio_returns),
            'calmar_ratio': self.calmar_ratio(portfolio_values),
        }
        
        # Drawdown analysis
        dd_info = self.maximum_drawdown(portfolio_values)
        results.update({
            'max_drawdown': dd_info['max_drawdown'],
            'drawdown_duration': dd_info['drawdown_duration'],
            'recovery_duration': dd_info['recovery_duration']
        })
        
        # CVaR analysis
        cvar_info = self.calculate_cvar(portfolio_returns)
        results.update({
            'cvar_5': cvar_info['cvar'],
            'var_5': cvar_info['var'],
            'expected_shortfall': cvar_info['expected_shortfall']
        })
        
        # Additional risk metrics
        results.update({
            'skewness': stats.skew(portfolio_returns),
            'kurtosis': stats.kurtosis(portfolio_returns),
            'win_rate': np.sum(portfolio_returns > 0) / len(portfolio_returns),
            'best_day': np.max(portfolio_returns),
            'worst_day': np.min(portfolio_returns),
            'avg_win': np.mean(portfolio_returns[portfolio_returns > 0]),
            'avg_loss': np.mean(portfolio_returns[portfolio_returns < 0])
        })
        
        # Benchmark comparison (if provided)
        if benchmark_values is not None:
            benchmark_values = np.array(benchmark_values)
            if len(benchmark_values) == len(portfolio_values):
                benchmark_returns = self.calculate_returns(benchmark_values)
                
                results.update({
                    'benchmark_return': self.cumulative_return(benchmark_values),
                    'excess_return': results['total_return'] - self.cumulative_return(benchmark_values),
                    'information_ratio': self.information_ratio(portfolio_returns, benchmark_returns),
                    'tracking_error': np.std(portfolio_returns - benchmark_returns) * np.sqrt(self.trading_days_per_year)
                })
        
        # Market comparison (if provided)
        if market_values is not None:
            market_values = np.array(market_values)
            if len(market_values) == len(portfolio_values):
                market_returns = self.calculate_returns(market_values)
                
                results.update({
                    'beta': self.beta(portfolio_returns, market_returns),
                    'alpha': self.alpha(portfolio_returns, market_returns),
                    'correlation_with_market': np.corrcoef(portfolio_returns, market_returns)[0, 1]
                })
        
        # Performance periods
        results.update({
            'start_date': start_date,
            'end_date': end_date,
            'total_days': len(portfolio_values),
            'trading_days': len(portfolio_returns)
        })
        
        return results
    
    def print_evaluation_report(self, results, title="Portfolio Evaluation Report"):
        """
        Print a formatted evaluation report.
        
        Args:
            results (dict): Evaluation results
            title (str): Report title
        """
        print("=" * 80)
        print(f"{title:^80}")
        print("=" * 80)
        
        if 'error' in results:
            print(f"Error: {results['error']}")
            return
        
        # Performance metrics
        print("\nPERFORMANCE METRICS:")
        print("-" * 40)
        print(f"Total Return:           {results['total_return']:>10.2%}")
        print(f"Annualized Return:      {results['annualized_return']:>10.2%}")
        print(f"Volatility:             {results['volatility']:>10.2%}")
        print(f"Sharpe Ratio:           {results['sharpe_ratio']:>10.2f}")
        print(f"Sortino Ratio:          {results['sortino_ratio']:>10.2f}")
        print(f"Calmar Ratio:           {results['calmar_ratio']:>10.2f}")
        
        # Risk metrics
        print("\nRISK METRICS:")
        print("-" * 40)
        print(f"Maximum Drawdown:       {results['max_drawdown']:>10.2%}")
        print(f"CVaR (5%):              {results['cvar_5']:>10.2%}")
        print(f"VaR (5%):               {results['var_5']:>10.2%}")
        print(f"Expected Shortfall:     {results['expected_shortfall']:>10.2%}")
        print(f"Skewness:               {results['skewness']:>10.2f}")
        print(f"Kurtosis:               {results['kurtosis']:>10.2f}")
        
        # Trading metrics
        print("\nTRADING METRICS:")
        print("-" * 40)
        print(f"Win Rate:               {results['win_rate']:>10.2%}")
        print(f"Best Day:               {results['best_day']:>10.2%}")
        print(f"Worst Day:              {results['worst_day']:>10.2%}")
        print(f"Average Win:            {results['avg_win']:>10.2%}")
        print(f"Average Loss:           {results['avg_loss']:>10.2%}")
        
        # Benchmark comparison (if available)
        if 'benchmark_return' in results:
            print("\nBENCHMARK COMPARISON:")
            print("-" * 40)
            print(f"Benchmark Return:       {results['benchmark_return']:>10.2%}")
            print(f"Excess Return:          {results['excess_return']:>10.2%}")
            print(f"Information Ratio:      {results['information_ratio']:>10.2f}")
            print(f"Tracking Error:         {results['tracking_error']:>10.2%}")
        
        # Market analysis (if available)
        if 'beta' in results:
            print("\nMARKET ANALYSIS:")
            print("-" * 40)
            print(f"Beta:                   {results['beta']:>10.2f}")
            print(f"Alpha:                  {results['alpha']:>10.2%}")
            print(f"Market Correlation:     {results['correlation_with_market']:>10.2f}")
        
        # Period information
        print("\nPERIOD INFORMATION:")
        print("-" * 40)
        if results.get('start_date') and results.get('end_date'):
            print(f"Period:                 {results['start_date']} to {results['end_date']}")
        print(f"Total Days:             {results['total_days']:>10}")
        print(f"Trading Days:           {results['trading_days']:>10}")
        
        print("=" * 80)
    
    def plot_performance_analysis(self, portfolio_values, benchmark_values=None, 
                                 dates=None, save_path=None):
        """
        Create comprehensive performance visualization.
        
        Args:
            portfolio_values (np.array): Portfolio values
            benchmark_values (np.array): Benchmark values (optional)
            dates (list): Date labels (optional)
            save_path (str): Path to save plot (optional)
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Portfolio value over time
        ax1 = axes[0, 0]
        if dates is not None:
            ax1.plot(dates, portfolio_values, label='Portfolio', linewidth=2)
            if benchmark_values is not None:
                ax1.plot(dates, benchmark_values, label='Benchmark', linewidth=2, alpha=0.7)
        else:
            ax1.plot(portfolio_values, label='Portfolio', linewidth=2)
            if benchmark_values is not None:
                ax1.plot(benchmark_values, label='Benchmark', linewidth=2, alpha=0.7)
        
        ax1.set_title('Portfolio Value Over Time')
        ax1.set_ylabel('Portfolio Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdown analysis
        ax2 = axes[0, 1]
        portfolio_values = np.array(portfolio_values)
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        
        if dates is not None:
            ax2.fill_between(dates, drawdown, 0, alpha=0.3, color='red')
            ax2.plot(dates, drawdown, color='red', linewidth=1)
        else:
            ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
            ax2.plot(drawdown, color='red', linewidth=1)
        
        ax2.set_title('Drawdown Analysis')
        ax2.set_ylabel('Drawdown')
        ax2.grid(True, alpha=0.3)
        
        # Return distribution
        ax3 = axes[1, 0]
        returns = self.calculate_returns(portfolio_values)
        ax3.hist(returns, bins=50, alpha=0.7, density=True)
        ax3.axvline(np.mean(returns), color='red', linestyle='--', label=f'Mean: {np.mean(returns):.3f}')
        ax3.axvline(np.percentile(returns, 5), color='orange', linestyle='--', label=f'5% VaR: {np.percentile(returns, 5):.3f}')
        ax3.set_title('Return Distribution')
        ax3.set_xlabel('Daily Returns')
        ax3.set_ylabel('Density')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Rolling Sharpe ratio
        ax4 = axes[1, 1]
        window = min(60, len(returns) // 4)  # 60-day rolling window or 1/4 of data
        if window > 10:
            rolling_sharpe = []
            for i in range(window, len(returns)):
                window_returns = returns[i-window:i]
                sharpe = self.sharpe_ratio(window_returns)
                rolling_sharpe.append(sharpe)
            
            if dates is not None and len(dates) > window:
                ax4.plot(dates[window:], rolling_sharpe, linewidth=2)
            else:
                ax4.plot(range(window, len(returns)), rolling_sharpe, linewidth=2)
            
            ax4.axhline(0, color='red', linestyle='--', alpha=0.5)
            ax4.set_title(f'Rolling Sharpe Ratio ({window}-day)')
            ax4.set_ylabel('Sharpe Ratio')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Insufficient data\nfor rolling Sharpe', 
                    transform=ax4.transAxes, ha='center', va='center')
            ax4.set_title('Rolling Sharpe Ratio')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance analysis plot saved to {save_path}")
        
        plt.show()

if __name__ == "__main__":
    # Example usage
    print("Portfolio Evaluation Metrics System")
    print("Comprehensive risk and performance analysis")
    
    # Create sample data for demonstration
    np.random.seed(42)
    days = 252 * 2  # 2 years of data
    
    # Simulate portfolio values with some volatility and trend
    returns = np.random.normal(0.0008, 0.02, days)  # Daily returns
    portfolio_values = [100000]  # Starting value
    
    for ret in returns:
        portfolio_values.append(portfolio_values[-1] * (1 + ret))
    
    # Create evaluator and run analysis
    evaluator = PortfolioEvaluator()
    results = evaluator.comprehensive_evaluation(portfolio_values)
    
    # Print report
    evaluator.print_evaluation_report(results, "Sample Portfolio Analysis")
    
    print(f"\nEvaluation system ready for DRL-LSTM hybrid trading system!")