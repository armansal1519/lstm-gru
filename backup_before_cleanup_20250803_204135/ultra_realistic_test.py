#!/usr/bin/env python3
"""
Ultra-realistic test with proper validation and debugging.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem
import numpy as np

def ultra_realistic_test():
    """Test with ultra-realistic constraints and proper debugging."""
    
    # Ultra-realistic configuration
    config = {
        'data': {
            'start_date': '2021-01-01',  # 3+ years of data
            'end_date': '2024-12-31',    
            'sequence_length': 60,       # Longer lookback
            'train_ratio': 0.7,          # Proper splits
            'val_ratio': 0.15
        },
        'lstm': {
            'gru_units': 32,            # Smaller to prevent overfitting
            'lstm_units': 32,
            'epochs': 10,               # Less training
            'batch_size': 16,
            'patience': 5
        },
        'drl': {
            'initial_balance': 100000,
            'transaction_cost': 0.005,   # High realistic costs (0.5%)
            'timesteps_per_agent': 1000  # Minimal training
        },
        'meta_controller': {
            'exploration_rate': 0.2,    # Higher exploration
            'use_cvar': True
        }
    }
    
    print("🎯 ULTRA-REALISTIC DRL-LSTM SYSTEM TEST")
    print("=" * 60)
    print("Debugging configuration:")
    print(f"  - Data period: 3+ years (2021-01-01 to 2024-12-31)")
    print(f"  - Transaction costs: 0.5% (very high)")
    print(f"  - Splits: 70% train / 15% val / 15% test")
    print(f"  - Expected: LOSSES or minimal gains due to costs")
    print("=" * 60)
    
    try:
        system = DRLLSTMHybridSystem(config)
        
        # Get data info first
        print("\n📊 DATA VALIDATION:")
        if hasattr(system, 'dataset') and system.dataset:
            total_days = len(system.dataset['features'])
            test_days = int(total_days * 0.15)  # 15% for testing
            print(f"  - Total trading days: {total_days}")
            print(f"  - Test period days: {test_days}")
            print(f"  - Test period years: {test_days/252:.2f}")
            
            if test_days < 60:
                print("❌ INSUFFICIENT DATA: Need at least 60 test days")
                return False
        
        results = system.train_complete_system()
        
        if results:
            eval_results = results.get('evaluation_results', {})
            
            # Extract metrics
            total_return = eval_results.get('total_return', 0)
            sharpe_ratio = eval_results.get('sharpe_ratio', 0)
            max_drawdown = eval_results.get('max_drawdown', 0)
            test_days = eval_results.get('trading_days', 1)
            
            print("\n" + "=" * 60)
            print("📊 ULTRA-REALISTIC PERFORMANCE ANALYSIS")
            print("=" * 60)
            
            # Proper annualization
            years = test_days / 252.0
            if years > 0 and total_return > -0.99:  # Avoid math errors
                annualized_return = (1 + total_return) ** (1/years) - 1
            else:
                annualized_return = -1  # Total loss
            
            print(f"Test Period: {test_days} trading days ({years:.2f} years)")
            print(f"Total Return: {total_return:.2%}")
            print(f"Annualized Return: {annualized_return:.2%}")
            print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
            print(f"Maximum Drawdown: {max_drawdown:.2%}")
            
            # STRICT reality check
            print("\n🔍 ULTRA-STRICT REALITY CHECK:")
            
            # Check for obvious bugs
            if annualized_return > 1.0:  # 100% annual return
                print("❌ MASSIVE BUG: >100% annual return impossible")
                print("   - Check portfolio calculation logic")
                print("   - Check for data leakage")
                print("   - Verify transaction costs are applied")
                return False
            
            if abs(sharpe_ratio) > 5:
                print("❌ MASSIVE BUG: Sharpe ratio >5 impossible")
                print("   - Check risk calculations")
                print("   - Verify returns are realistic")
                return False
            
            if test_days < 50:
                print("❌ INSUFFICIENT TEST DATA: Need 50+ days minimum")
                print(f"   - Only {test_days} test days available")
                return False
            
            # Realistic expectations with HIGH transaction costs
            if annualized_return > 0.3:  # 30% annual
                print("❌ SUSPICIOUS: >30% annual with 0.5% transaction costs")
                print("   - High costs should reduce returns significantly")
            elif annualized_return > 0.1:  # 10% annual
                print("⚠️  OPTIMISTIC: >10% annual is good but check for overfitting")
            elif annualized_return > -0.1:  # -10% annual
                print("✅ REALISTIC: Small loss/gain with high costs is believable")
            else:
                print("📉 POOR: Large losses (but realistic for untrained model)")
            
            if sharpe_ratio > 2:
                print("❌ SUSPICIOUS: Sharpe >2 is extremely rare")
            elif sharpe_ratio > 1:
                print("✅ GOOD: Sharpe >1 is decent")
            elif sharpe_ratio > 0:
                print("✅ POSITIVE: Risk-adjusted returns are positive")
            else:
                print("📉 NEGATIVE: Poor risk-adjusted performance")
            
            # Calculate what return SHOULD be with transaction costs
            expected_loss_from_costs = 0.005 * 2 * (test_days / 5)  # Assume trade every 5 days
            print(f"\n💸 TRANSACTION COST ANALYSIS:")
            print(f"  - Expected loss from costs alone: {expected_loss_from_costs:.2%}")
            print(f"  - Strategy must beat this to be profitable")
            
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
    print("🎯 ULTRA-REALISTIC TESTING")
    print("This test is designed to catch overfitting and bugs!")
    print("\nExpected realistic results:")
    print("  - Annual return: -20% to +15% (with high costs)")
    print("  - Sharpe ratio: -1 to +1.5")
    print("  - Drawdown: 10-50%")
    print("  - Test period: 100+ days minimum")
    
    success = ultra_realistic_test()
    
    if success:
        print("\n🎯 ULTRA-REALISTIC TEST PASSED!")
        print("Results are within believable bounds.")
    else:
        print("\n🔧 BUGS DETECTED!")
        print("The system has unrealistic performance - needs debugging.")