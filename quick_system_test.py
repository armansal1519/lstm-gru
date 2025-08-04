#!/usr/bin/env python3
"""
Quick system test for NASDAQ-100 DRL-LSTM Hybrid System
Tests core components without full training
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nasdaq100_drl_lstm_system import NASDAQ100DRLLSTMSystem
from nasdaq100_config import NASDAQ100Config

def test_system_initialization():
    """Test system initialization"""
    print("🧪 Testing system initialization...")
    
    # Get minimal config
    config = NASDAQ100Config.get_demo_config()
    
    # Reduce to minimal for testing
    config['data']['start_date'] = '2024-11-01'
    config['data']['end_date'] = '2024-12-01'
    config['lstm']['epochs'] = 1
    config['drl']['timesteps_per_agent'] = 100
    
    try:
        system = NASDAQ100DRLLSTMSystem(config)
        print("✅ System initialization: SUCCESS")
        return system
    except Exception as e:
        print(f"❌ System initialization: FAILED - {e}")
        return None

def test_data_collection(system):
    """Test data collection"""
    print("🧪 Testing data collection...")
    
    try:
        dataset = system.step_1_data_preparation()
        print(f"✅ Data collection: SUCCESS - {dataset['metadata']['num_stocks']} stocks")
        return True
    except Exception as e:
        print(f"❌ Data collection: FAILED - {e}")
        return False

def test_lstm_training(system):
    """Test LSTM training"""
    print("🧪 Testing LSTM training...")
    
    try:
        system.step_2_lstm_training()
        print("✅ LSTM training: SUCCESS")
        return True
    except Exception as e:
        print(f"❌ LSTM training: FAILED - {e}")
        return False

def test_component_integration():
    """Test component integration"""
    print("🧪 Testing component integration...")
    
    try:
        # Import test
        from drl_data_collection import DRLDataCollector
        from multi_stock_lstm_gru import MultiStockLSTMGRU, MultiStockTrainer
        from robust_drl_agents import RobustMultiAgentTrainer
        from reptile_meta_controller import ReptileMetaController
        from evaluation_metrics import PortfolioEvaluator
        
        print("✅ All components import successfully")
        return True
    except Exception as e:
        print(f"❌ Component integration: FAILED - {e}")
        return False

def main():
    """Run quick system test"""
    print("🚀 NASDAQ-100 DRL-LSTM System - Quick Test")
    print("=" * 50)
    
    # Test 1: Component imports
    if not test_component_integration():
        print("❌ Critical failure: Components not working")
        return False
    
    # Test 2: System initialization
    system = test_system_initialization()
    if not system:
        print("❌ Critical failure: System cannot initialize")
        return False
    
    # Test 3: Data collection (the most likely to succeed)
    if not test_data_collection(system):
        print("❌ Data collection failed")
        return False
    
    # Test 4: LSTM training (quick test)
    if not test_lstm_training(system):
        print("❌ LSTM training failed")
        return False
    
    print("\n🎉 QUICK TEST RESULTS:")
    print("✅ All core components working!")
    print("✅ Data collection functional!")
    print("✅ LSTM training functional!")
    print("✅ System ready for full training!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)