#!/usr/bin/env python3
"""
Debug Data Flow - NASDAQ-100 DRL-LSTM System
Step-by-step debugging to identify trading simulation issues
"""

import sys
import os
import numpy as np
import traceback
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nasdaq100_drl_lstm_system import NASDAQ100DRLLSTMSystem
from nasdaq100_config import NASDAQ100Config

def debug_step_1_data_shapes():
    """Debug Step 1: Data shapes and structure"""
    print("🔍 DEBUGGING STEP 1: DATA SHAPES")
    print("=" * 60)
    
    try:
        config = NASDAQ100Config.get_demo_config()
        # Use even smaller date range for debugging
        config['data']['start_date'] = '2024-11-01'
        config['data']['end_date'] = '2024-12-01'
        
        system = NASDAQ100DRLLSTMSystem(config)
        dataset = system.step_1_data_preparation()
        
        print(f"✅ Dataset created successfully")
        print(f"📊 Normalized features shape: {dataset['normalized_features'].shape}")
        print(f"📊 Normalized prices shape: {dataset['normalized_prices'].shape}")
        print(f"📊 Number of stocks: {dataset['metadata']['num_stocks']}")
        print(f"📊 Number of days: {dataset['metadata']['num_days']}")
        print(f"📊 Number of features: {dataset['metadata']['num_features']}")
        
        # Check data splits
        train_start, train_end = dataset['splits']['train']
        val_start, val_end = dataset['splits']['val']
        test_start, test_end = dataset['splits']['test']
        
        print(f"📊 Train split: {train_start} to {train_end} ({train_end - train_start} days)")
        print(f"📊 Val split: {val_start} to {val_end} ({val_end - val_start} days)")
        print(f"📊 Test split: {test_start} to {test_end} ({test_end - test_start} days)")
        
        return dataset, system
        
    except Exception as e:
        print(f"❌ Data preparation failed: {e}")
        traceback.print_exc()
        return None, None

def debug_step_2_lstm_predictions(system, dataset):
    """Debug Step 2: LSTM predictions generation"""
    print("\n🔍 DEBUGGING STEP 2: LSTM PREDICTIONS")
    print("=" * 60)
    
    try:
        # Train LSTM
        system.dataset = dataset
        system.step_2_lstm_training()
        
        print(f"✅ LSTM training completed")
        print(f"📊 LSTM predictions shape: {system.lstm_predictions.shape}")
        print(f"📊 LSTM predictions sample (first 5 days, first 3 stocks):")
        print(system.lstm_predictions[:5, :3])
        
        # Check for NaN or inf values
        nan_count = np.isnan(system.lstm_predictions).sum()
        inf_count = np.isinf(system.lstm_predictions).sum()
        print(f"📊 NaN values in predictions: {nan_count}")
        print(f"📊 Inf values in predictions: {inf_count}")
        
        return True
        
    except Exception as e:
        print(f"❌ LSTM training failed: {e}")
        traceback.print_exc()
        return False

def debug_step_3_drl_agents(system):
    """Debug Step 3: DRL agents training"""
    print("\n🔍 DEBUGGING STEP 3: DRL AGENTS")
    print("=" * 60)
    
    try:
        system.step_3_drl_training()
        
        print(f"✅ DRL training completed")
        print(f"📊 Number of agents: {len(system.drl_agents)}")
        print(f"📊 Agent types: {list(system.drl_agents.keys())}")
        
        return True
        
    except Exception as e:
        print(f"❌ DRL training failed: {e}")
        traceback.print_exc()
        return False

def debug_step_4_meta_controller(system):
    """Debug Step 4: Meta-controller training"""
    print("\n🔍 DEBUGGING STEP 4: META-CONTROLLER")
    print("=" * 60)
    
    try:
        system.step_4_meta_controller_training()
        
        print(f"✅ Meta-controller training completed")
        print(f"📊 Meta-controller type: {type(system.meta_controller)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Meta-controller training failed: {e}")
        traceback.print_exc()
        return False

def debug_step_5_trading_simulation_detailed(system):
    """Debug Step 5: Trading simulation with detailed logging"""
    print("\n🔍 DEBUGGING STEP 5: TRADING SIMULATION (DETAILED)")
    print("=" * 60)
    
    try:
        # Get test data range
        test_start, test_end = system.dataset['splits']['test']
        print(f"📊 Test data range: {test_start} to {test_end}")
        print(f"📊 Total test days: {test_end - test_start}")
        
        # Initialize portfolio
        initial_balance = system.config['drl']['initial_balance']
        portfolio_value = initial_balance
        print(f"💰 Initial portfolio value: ${portfolio_value:,.2f}")
        
        # Debug first few days in detail
        print(f"\n🔬 DETAILED DEBUG - First 3 days:")
        
        for day_idx in range(3):  # Just debug first 3 days
            actual_day = test_start + day_idx
            
            print(f"\n--- Day {day_idx + 1} (actual day {actual_day}) ---")
            
            try:
                # Check LSTM prediction availability
                if actual_day < len(system.lstm_predictions):
                    lstm_pred = system.lstm_predictions[actual_day]
                    print(f"✅ LSTM prediction available: shape {lstm_pred.shape}")
                    print(f"   Sample values: {lstm_pred[:3]}")
                else:
                    print(f"❌ LSTM prediction not available for day {actual_day}")
                    continue
                
                # Check market data availability
                if actual_day < len(system.dataset['normalized_features']):
                    market_data = system.dataset['normalized_features'][actual_day]
                    print(f"✅ Market data available: shape {market_data.shape}")
                else:
                    print(f"❌ Market data not available for day {actual_day}")
                    continue
                
                # Test agent actions (simplified)
                print(f"📊 Testing agent action generation...")
                num_stocks = len(system.dataset['stock_symbols'])
                
                # Create simple uniform portfolio for testing
                test_action = np.ones(num_stocks) / num_stocks
                print(f"✅ Test action shape: {test_action.shape}")
                print(f"   Action sum: {test_action.sum():.6f}")
                
            except Exception as day_error:
                print(f"❌ Error on day {day_idx + 1}: {day_error}")
                traceback.print_exc()
        
        return True
        
    except Exception as e:
        print(f"❌ Trading simulation debug failed: {e}")
        traceback.print_exc()
        return False

def debug_indexing_issue(system):
    """Debug the specific indexing issue"""
    print("\n🔍 DEBUGGING INDEXING ISSUE")
    print("=" * 60)
    
    try:
        test_start, test_end = system.dataset['splits']['test']
        
        print(f"📊 Test range: {test_start} to {test_end}")
        print(f"📊 LSTM predictions shape: {system.lstm_predictions.shape}")
        print(f"📊 Features shape: {system.dataset['normalized_features'].shape}")
        
        # Test different indexing approaches
        day = test_start
        print(f"\n🔬 Testing indexing for day {day}:")
        
        # Method 1: Direct indexing
        try:
            lstm_pred = system.lstm_predictions[day]
            print(f"✅ Method 1 (direct): {lstm_pred.shape}")
        except Exception as e:
            print(f"❌ Method 1 failed: {e}")
        
        # Method 2: Safe indexing with bounds check
        try:
            if day < len(system.lstm_predictions):
                lstm_pred = system.lstm_predictions[day]
                print(f"✅ Method 2 (bounds check): {lstm_pred.shape}")
            else:
                print(f"❌ Method 2: day {day} out of bounds")
        except Exception as e:
            print(f"❌ Method 2 failed: {e}")
        
        # Method 3: Check data types
        print(f"📊 Day variable type: {type(day)}")
        print(f"📊 LSTM predictions dtype: {system.lstm_predictions.dtype}")
        
        return True
        
    except Exception as e:
        print(f"❌ Indexing debug failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run complete debugging sequence"""
    print("🔍 NASDAQ-100 DRL-LSTM SYSTEM - DATA FLOW DEBUG")
    print("=" * 80)
    
    # Step 1: Debug data preparation
    dataset, system = debug_step_1_data_shapes()
    if not dataset or not system:
        print("❌ Cannot proceed - data preparation failed")
        return
    
    # Step 2: Debug LSTM training and predictions
    if not debug_step_2_lstm_predictions(system, dataset):
        print("❌ Cannot proceed - LSTM training failed")
        return
    
    # Step 3: Debug DRL agents
    if not debug_step_3_drl_agents(system):
        print("❌ Cannot proceed - DRL training failed")
        return
    
    # Step 4: Debug meta-controller
    if not debug_step_4_meta_controller(system):
        print("❌ Cannot proceed - Meta-controller training failed")
        return
    
    # Step 5: Debug trading simulation
    debug_step_5_trading_simulation_detailed(system)
    
    # Step 6: Debug specific indexing issue
    debug_indexing_issue(system)
    
    print("\n🎯 DEBUG SUMMARY:")
    print("✅ Data preparation: Working")
    print("✅ LSTM training: Working") 
    print("✅ DRL agents: Working")
    print("✅ Meta-controller: Working")
    print("🔍 Trading simulation: Needs investigation")

if __name__ == "__main__":
    main()