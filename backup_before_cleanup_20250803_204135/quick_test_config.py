#!/usr/bin/env python3
"""
Quick test configuration for DRL-LSTM system with reduced training times.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem

def run_quick_test():
    """Run a quick test with reduced parameters."""
    
    # Quick test configuration
    quick_config = {
        'data': {
            'start_date': '2023-01-01',  # Shorter period
            'end_date': '2024-06-30',    # 1.5 years instead of 5
            'sequence_length': 20,       # Shorter sequences
        },
        'lstm': {
            'gru_units': 64,            # Smaller networks
            'lstm_units': 64,
            'epochs': 20,               # Fewer epochs
            'batch_size': 32,
            'patience': 5
        },
        'drl': {
            'initial_balance': 100000,
            'timesteps_per_agent': 5000  # Much shorter training
        },
        'meta_controller': {
            'learning_rate': 0.001,
            'meta_lr': 0.01,
            'exploration_rate': 0.2,    # Higher exploration for quick test
            'use_cvar': True
        }
    }
    
    print("🚀 RUNNING QUICK TEST OF DRL-LSTM SYSTEM")
    print("=" * 60)
    print("Configuration optimized for speed:")
    print(f"  - Data period: {quick_config['data']['start_date']} to {quick_config['data']['end_date']}")
    print(f"  - LSTM epochs: {quick_config['lstm']['epochs']}")
    print(f"  - DRL timesteps: {quick_config['drl']['timesteps_per_agent']} per agent")
    print(f"  - Network size: {quick_config['lstm']['gru_units']} units")
    print("=" * 60)
    
    # Initialize and run system
    system = DRLLSTMHybridSystem(quick_config)
    results = system.train_complete_system()
    
    if results:
        print("\n🎉 QUICK TEST SUCCESSFUL!")
        print("System is working correctly with reduced parameters.")
        print("You can now scale up the configuration for full training.")
        return True
    else:
        print("\n❌ QUICK TEST FAILED!")
        return False

if __name__ == "__main__":
    run_quick_test()