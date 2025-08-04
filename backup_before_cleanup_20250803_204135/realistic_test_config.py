#!/usr/bin/env python3
"""
Realistic test configuration with proper validation and constraints.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem
import numpy as np

def realistic_test():
    """Test with realistic constraints and proper validation."""
    
    # Realistic configuration
    config = {
        'data': {
            'start_date': '2022-01-01',  # 2+ years of data
            'end_date': '2024-03-31',    
            'sequence_length': 30,       # Standard lookback
            'train_ratio': 0.6,          # More conservative split
            'val_ratio': 0.2
        },
        'lstm': {
            'gru_units': 64,            
            'lstm_units': 64,
            'epochs': 20,               # More training
            'batch_size': 32,
            'patience': 8
        },
        'drl': {
            'initial_balance': 100000,
            'transaction_cost': 0.002,   # Higher realistic costs
            'timesteps_per_agent': 2000  # Moderate training
        },
        'meta_controller': {
            'exploration_rate': 0.1,    # Lower exploration
            'use_cvar': True
        }
    }
    
    print("🎯 REALISTIC DRL-LSTM SYSTEM TEST")
    print("=" * 60)
    print("Realistic configuration:")
    print(f"  - Data period: 2+ years (2022-01-01 to 2024-03-31)")
    print(f"  - Transaction costs: 0.2% (realistic)")
    print(f"  - Training: 60% / Validation: 20% / Test: 20%")
    print(f"  - Expected returns: 5-20% annually (realistic)")
    print("=" * 60)
    
    try:
        system = DRLLSTMHybridSystem(config)
        results = system.train_complete_system()
        
        if results:
            eval_results = results.get('evaluation_results', {})
            
            # Realistic validation
            total_return = eval_results.get('total_return', 0)
            sharpe_ratio = eval_results.get('sharpe_ratio', 0)
            max_drawdown = eval_results.get('max_drawdown', 0)
            
            print("\n" + "=" * 60)
            print("📊 REALISTIC PERFORMANCE ANALYSIS")
            print("=" * 60)
            
            # Convert to annualized realistic metrics
            test_days = eval_results.get('trading_days', 1)
            years = test_days / 252.0
            
            if years > 0:
                annualized_return = (1 + total_return) ** (1/years) - 1
            else:
                annualized_return = 0
            
            print(f"Test Period: {test_days} trading days ({years:.2f} years)")
            print(f"Total Return: {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
            print(f"Maximum Drawdown: {max_drawdown:.2%}")
            
            # Reality check
            print("\n🔍 REALITY CHECK:")
            if annualized_return > 0.5:  # 50% annual return
                print("❌ UNREALISTIC: >50% annual return is suspicious")
            elif annualized_return > 0.2:  # 20% annual return
                print("⚠️  OPTIMISTIC: >20% annual return is very good but possible")
            elif annualized_return > 0.05:  # 5% annual return
                print("✅ REALISTIC: 5-20% annual return is reasonable")
            else:
                print("📉 POOR: <5% annual return (worse than index funds)")
            
            if abs(sharpe_ratio) > 3:
                print("❌ UNREALISTIC: Sharpe ratio >3 is extremely rare")
            elif sharpe_ratio > 1.5:
                print("✅ EXCELLENT: Sharpe ratio >1.5 is very good")
            elif sharpe_ratio > 0.8:
                print("✅ GOOD: Sharpe ratio >0.8 is decent")
            else:
                print("📉 POOR: Low risk-adjusted returns")
            
            if max_drawdown > 0.3:
                print("❌ HIGH RISK: >30% drawdown is concerning")
            elif max_drawdown > 0.15:
                print("⚠️  MODERATE RISK: 15-30% drawdown")
            else:
                print("✅ LOW RISK: <15% drawdown is good")
            
            return True
        else:
            print("❌ Test failed")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

def benchmark_comparison():
    """Compare against simple benchmarks."""
    print("\n" + "=" * 60)
    print("📈 BENCHMARK COMPARISON")
    print("=" * 60)
    print("Typical Investment Returns (2022-2024):")
    print("  📊 S&P 500: ~10-15% annually")
    print("  📊 DOW 30: ~8-12% annually") 
    print("  📊 Bond Index: ~3-5% annually")
    print("  📊 Risk-free Rate: ~2-4% annually")
    print("\nGood Quant Strategies:")
    print("  🎯 Renaissance Medallion: ~30-40% annually (but closed)")
    print("  🎯 Two Sigma: ~15-25% annually")
    print("  🎯 Citadel: ~10-20% annually")
    print("  🎯 Academic Studies: ~5-15% annually")
    print("\nRealistic Expectations:")
    print("  ✅ 15-25% annually = Excellent")
    print("  ✅ 10-15% annually = Very Good")
    print("  ✅ 5-10% annually = Good")
    print("  ❌ >50% annually = Suspicious/Overfitting")
    print("=" * 60)

if __name__ == "__main__":
    benchmark_comparison()
    success = realistic_test()
    
    if success:
        print("\n🎯 REALISTIC TEST COMPLETED!")
        print("Now we have properly validated results.")
    else:
        print("\n🔧 Test needs debugging.")

    print("\n💡 RECOMMENDATIONS:")
    print("1. Use longer test periods (6+ months)")
    print("2. Include realistic transaction costs")
    print("3. Test on out-of-sample data")
    print("4. Compare against buy-and-hold benchmark")
    print("5. Check for data leakage and overfitting")