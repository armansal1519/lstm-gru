#!/usr/bin/env python3
"""
Improved DRL configuration with better performance and realistic expectations.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem
import numpy as np

def create_improved_config():
    """Create improved configuration based on analysis."""
    
    return {
        'data': {
            'start_date': '2020-01-01',  # 4+ years for better training
            'end_date': '2024-12-31',    
            'sequence_length': 90,       # Longer lookback for better patterns
            'train_ratio': 0.8,          # More training data
            'val_ratio': 0.1             # Less validation, more test
        },
        'lstm': {
            'gru_units': 32,            # Smaller to prevent overfitting
            'lstm_units': 32,           
            'epochs': 15,               # More epochs with early stopping
            'batch_size': 32,           # Larger batches for stability
            'patience': 8,              # More patience
            'learning_rate': 0.0005,    # Lower learning rate
            'dropout': 0.3              # Higher dropout
        },
        'drl': {
            'initial_balance': 100000,
            'transaction_cost': 0.002,   # Realistic 0.2%
            'timesteps_per_agent': 5000, # More training
            'learning_rate': 0.0001,    # Lower learning rate
            'buffer_size': 10000,       # Larger experience replay
            'batch_size': 128           # Larger batch size
        },
        'meta_controller': {
            'exploration_rate': 0.15,   # Balanced exploration
            'use_cvar': True,
            'risk_tolerance': 0.05,     # 5% CVaR
            'rebalance_frequency': 5    # Trade every 5 days to reduce costs
        },
        'risk_management': {
            'max_position_size': 0.2,   # Max 20% in any stock
            'stop_loss': 0.05,          # 5% stop loss
            'take_profit': 0.15,        # 15% take profit
            'volatility_target': 0.15   # 15% annual volatility target
        }
    }

def run_improved_test():
    """Run test with improved configuration."""
    
    config = create_improved_config()
    
    print("🚀 IMPROVED DRL-LSTM SYSTEM TEST")
    print("=" * 60)
    print("Improvements implemented:")
    print("  ✅ Longer sequence length (90 days)")
    print("  ✅ Reduced model complexity (32 units)")
    print("  ✅ Higher dropout (0.3) for regularization")
    print("  ✅ More DRL training (5000 timesteps)")
    print("  ✅ Lower learning rates for stability")
    print("  ✅ Realistic transaction costs (0.2%)")
    print("  ✅ Risk management rules")
    print("  ✅ Less frequent trading (every 5 days)")
    print("=" * 60)
    
    # Expected realistic results
    print("\n📊 REALISTIC EXPECTATIONS:")
    print("  - Annual return: -10% to +20%")
    print("  - Sharpe ratio: -0.5 to +1.5") 
    print("  - Max drawdown: 15% to 40%")
    print("  - Win rate: 45% to 60%")
    print("  - Should beat simple buy-and-hold by small margin")
    
    try:
        system = DRLLSTMHybridSystem(config)
        results = system.train_complete_system()
        
        if results:
            eval_results = results.get('evaluation_results', {})
            
            # Extract metrics
            total_return = eval_results.get('total_return', 0)
            sharpe_ratio = eval_results.get('sharpe_ratio', 0)
            max_drawdown = eval_results.get('max_drawdown', 0)
            test_days = eval_results.get('trading_days', 1)
            
            print("\n" + "=" * 60)
            print("📊 IMPROVED SYSTEM PERFORMANCE")
            print("=" * 60)
            
            # Proper metrics calculation
            years = test_days / 252.0
            if years > 0 and total_return > -0.99:
                annualized_return = (1 + total_return) ** (1/years) - 1
            else:
                annualized_return = -1
            
            print(f"Test Period: {test_days} trading days ({years:.2f} years)")
            print(f"Total Return: {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
            print(f"Maximum Drawdown: {max_drawdown:.2%}")
            
            # Benchmark comparison
            print(f"\n📈 BENCHMARK COMPARISON:")
            
            # Simple market return estimate (assume 8% annual)
            benchmark_return = 0.08 * years
            print(f"Market benchmark (~8% annual): {benchmark_return:.2%}")
            
            alpha = total_return - benchmark_return
            print(f"Alpha (excess return): {alpha:.2%}")
            
            # Performance assessment
            print(f"\n🎯 PERFORMANCE ASSESSMENT:")
            
            if test_days < 60:
                print(f"⚠️  SHORT TEST: Only {test_days} days - need longer period")
            
            if annualized_return > 0.3:
                print("❌ SUSPICIOUS: >30% annual return needs verification")
            elif annualized_return > 0.15:
                print("✅ EXCELLENT: >15% annual return is very good")
            elif annualized_return > 0.05:
                print("✅ GOOD: 5-15% annual return is reasonable")
            elif annualized_return > -0.05:
                print("✅ NEUTRAL: Small loss/gain is realistic")
            else:
                print("📉 POOR: Large losses indicate strategy issues")
            
            if alpha > 0.05:
                print("✅ BEATING MARKET: Strategy adds value")
            elif alpha > -0.05:
                print("✅ MARKET NEUTRAL: Similar to market performance")
            else:
                print("📉 UNDERPERFORMING: Strategy worse than market")
            
            # Risk assessment
            if max_drawdown > 0.5:
                print("❌ HIGH RISK: >50% drawdown is concerning")
            elif max_drawdown > 0.3:
                print("⚠️  MODERATE RISK: 30-50% drawdown")
            elif max_drawdown > 0.15:
                print("✅ ACCEPTABLE RISK: 15-30% drawdown")
            else:
                print("✅ LOW RISK: <15% drawdown")
            
            if sharpe_ratio > 1.5:
                print("✅ EXCELLENT: Sharpe >1.5 is outstanding")
            elif sharpe_ratio > 1.0:
                print("✅ GOOD: Sharpe >1.0 is solid")
            elif sharpe_ratio > 0.5:
                print("✅ ACCEPTABLE: Sharpe >0.5 is decent")
            else:
                print("📉 POOR: Low risk-adjusted returns")
            
            return True
        else:
            print("❌ Test failed")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🎯 RUNNING IMPROVED DRL-LSTM SYSTEM")
    print("Based on data analysis and performance improvements")
    
    success = run_improved_test()
    
    if success:
        print("\n🎉 IMPROVED TEST COMPLETED!")
        print("Check if performance is more realistic now.")
    else:
        print("\n🔧 STILL NEEDS WORK!")
        print("Continue debugging and improving.")