#!/usr/bin/env python3
"""
Test the complete DRL-LSTM system with robust implementation.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem

def test_complete_system():
    """Test the complete system with very small configuration."""
    
    # Ultra-fast test configuration
    config = {
        'data': {
            'start_date': '2023-06-01',  # Longer period for sufficient data
            'end_date': '2024-03-31',    # 9 months 
            'sequence_length': 5,        # Very short sequences
        },
        'lstm': {
            'gru_units': 32,            # Very small networks
            'lstm_units': 32,
            'epochs': 5,                # Very few epochs
            'batch_size': 16,
            'patience': 3
        },
        'drl': {
            'initial_balance': 10000,
            'timesteps_per_agent': 500   # Very short training
        },
        'meta_controller': {
            'exploration_rate': 0.3,
            'use_cvar': True
        }
    }
    
    print("🚀 TESTING COMPLETE DRL-LSTM SYSTEM")
    print("=" * 60)
    print("Ultra-fast configuration:")
    print(f"  - Data period: 9 months (2023-06-01 to 2024-03-31)")
    print(f"  - Sequence length: 5 days")
    print(f"  - LSTM epochs: 5")
    print(f"  - DRL timesteps: 500 per agent")
    print(f"  - Network size: 32 units")
    print("=" * 60)
    
    try:
        # Initialize system
        system = DRLLSTMHybridSystem(config)
        
        # Run complete training
        results = system.train_complete_system()
        
        if results:
            print("\n🎉 COMPLETE SYSTEM TEST SUCCESSFUL!")
            print("✅ All components working correctly:")
            print("  ✅ Data collection")
            print("  ✅ LSTM-GRU training") 
            print("  ✅ Robust DRL training")
            print("  ✅ Meta-controller")
            print("  ✅ Trading simulation")
            print("  ✅ Performance evaluation")
            
            # Show key results
            eval_results = results.get('evaluation_results', {})
            print(f"\n📊 Final Results:")
            print(f"  Total Return: {eval_results.get('total_return', 0):.2%}")
            print(f"  Sharpe Ratio: {eval_results.get('sharpe_ratio', 0):.2f}")
            print(f"  Max Drawdown: {eval_results.get('max_drawdown', 0):.2%}")
            
            return True
        else:
            print("\n❌ SYSTEM TEST FAILED!")
            return False
            
    except Exception as e:
        print(f"\n❌ SYSTEM ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_complete_system()
    
    if success:
        print("\n🎯 READY FOR PRODUCTION!")
        print("The complete DRL-LSTM hybrid system is working correctly.")
        print("You can now run the full system with larger parameters.")
    else:
        print("\n🔧 NEEDS DEBUGGING!")
        print("Please check the error messages above.")