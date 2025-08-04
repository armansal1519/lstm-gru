#!/usr/bin/env python3
"""
Resume training script for DRL-LSTM system with smaller timesteps.
"""

from drl_lstm_hybrid_system import DRLLSTMHybridSystem

def run_step_by_step():
    """Run the system step by step with smaller training chunks."""
    
    # Configuration with smaller chunks
    config = {
        'data': {
            'start_date': '2020-01-01',
            'end_date': '2024-12-31',
            'sequence_length': 30,
        },
        'lstm': {
            'epochs': 30,  # Reduced from 100
            'batch_size': 32,
            'patience': 10
        },
        'drl': {
            'initial_balance': 100000,
            'timesteps_per_agent': 10000  # Reduced from 25000
        }
    }
    
    print("🔄 STEP-BY-STEP DRL-LSTM TRAINING")
    print("=" * 60)
    
    system = DRLLSTMHybridSystem(config)
    
    try:
        # Step 1: Data Collection
        print("\n📊 Step 1: Data Collection...")
        system.collect_and_prepare_data()
        
        # Step 2: LSTM Training
        print("\n🧠 Step 2: LSTM Training...")
        lstm_history = system.train_lstm_model()
        
        # Step 3: DRL Training (with shorter timesteps)
        print("\n🤖 Step 3: DRL Training (reduced timesteps)...")
        drl_results = system.train_drl_agents()
        
        # Step 4: Meta-Controller
        print("\n🎯 Step 4: Meta-Controller...")
        system.initialize_meta_controller()
        
        # Step 5: Quick Simulation
        print("\n📈 Step 5: Trading Simulation...")
        simulation_results = system.run_trading_simulation(start_step=0, end_step=50)  # Short simulation
        
        # Step 6: Evaluation
        print("\n📊 Step 6: Performance Evaluation...")
        evaluation_results = system.evaluate_performance()
        
        print("\n✅ STEP-BY-STEP TRAINING COMPLETED!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error in step-by-step training: {str(e)}")
        return False

if __name__ == "__main__":
    run_step_by_step()