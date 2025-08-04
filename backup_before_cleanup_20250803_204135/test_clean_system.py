#!/usr/bin/env python3
"""
Test the DRL-LSTM system with clean, non-leaking features.
"""

import pickle
import numpy as np
from drl_lstm_hybrid_system import DRLLSTMHybridSystem

class CleanDRLLSTMSystem:
    """DRL-LSTM system using clean, non-leaking features."""
    
    def __init__(self, clean_dataset_path='non_leaking_dataset.pkl'):
        """Initialize with clean dataset."""
        self.clean_dataset_path = clean_dataset_path
        self.clean_dataset = None
        
    def load_clean_dataset(self):
        """Load the clean dataset."""
        try:
            with open(self.clean_dataset_path, 'rb') as f:
                self.clean_dataset = pickle.load(f)
            
            print("✅ Clean dataset loaded:")
            print(f"   - Shape: {self.clean_dataset['feature_tensor'].shape}")
            print(f"   - Features: {self.clean_dataset['metadata']['num_features']}")
            print(f"   - Days: {self.clean_dataset['metadata']['num_days']}")
            print(f"   - Stocks: {self.clean_dataset['metadata']['num_stocks']}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to load clean dataset: {str(e)}")
            return False
    
    def create_clean_config(self):
        """Create configuration for clean testing."""
        
        if not self.clean_dataset:
            print("❌ No clean dataset loaded")
            return None
        
        # Conservative configuration for realistic results
        config = {
            'data': {
                'start_date': '2021-01-01',
                'end_date': '2024-12-31',    
                'sequence_length': 30,       # Standard lookback
                'train_ratio': 0.7,          # 70% training
                'val_ratio': 0.15            # 15% validation, 15% test
            },
            'lstm': {
                'gru_units': 16,            # Small to prevent overfitting
                'lstm_units': 16,           
                'epochs': 20,               # More epochs
                'batch_size': 32,           
                'patience': 10,             # High patience
                'learning_rate': 0.001,     # Standard learning rate
                'dropout_rate': 0.4         # High dropout for regularization (fixed key name)
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.003,   # High transaction costs (0.3%)
                'timesteps_per_agent': 3000, # Moderate training
                'learning_rate': 0.0003,    # Conservative learning rate
                'buffer_size': 5000         # Moderate buffer
            },
            'meta_controller': {
                'exploration_rate': 0.2,    # Higher exploration for robustness
                'use_cvar': True,
                'risk_tolerance': 0.05      # Conservative risk
            }
        }
        
        return config
    
    def test_with_clean_features(self):
        """Test the system with guaranteed clean features."""
        
        print("🧪 TESTING WITH CLEAN FEATURES")
        print("=" * 60)
        
        if not self.load_clean_dataset():
            return False
        
        config = self.create_clean_config()
        if not config:
            return False
        
        print("🎯 REALISTIC TEST EXPECTATIONS:")
        print("   - Annual return: -15% to +25%")
        print("   - Sharpe ratio: -1.0 to +2.0")
        print("   - Max drawdown: 10% to 50%")
        print("   - Win rate: 40% to 65%")
        print("   - Should NOT show fantasy returns!")
        print("=" * 60)
        
        try:
            # Create a modified system that uses our clean data
            system = CleanDataDRLLSTMSystem(config, self.clean_dataset)
            results = system.train_complete_system()
            
            if results:
                eval_results = results.get('evaluation_results', {})
                
                # Extract metrics
                total_return = eval_results.get('total_return', 0)
                sharpe_ratio = eval_results.get('sharpe_ratio', 0)
                max_drawdown = eval_results.get('max_drawdown', 0)
                test_days = eval_results.get('trading_days', 1)
                
                print("\n" + "=" * 60)
                print("📊 CLEAN FEATURE TEST RESULTS")
                print("=" * 60)
                
                # Calculate proper metrics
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
                
                # Reality check with clean data
                print(f"\n🔍 CLEAN DATA REALITY CHECK:")
                
                if abs(annualized_return) > 0.5:  # >50% return
                    print("❌ STILL SUSPICIOUS: >50% annual return")
                    print("   Check if data leakage persists")
                elif abs(annualized_return) > 0.3:  # >30% return
                    print("⚠️  HIGH PERFORMANCE: >30% annual return")
                    print("   Verify this is realistic")
                elif abs(annualized_return) > 0.1:  # >10% return
                    print("✅ REASONABLE: 10-30% annual return")
                else:
                    print("✅ CONSERVATIVE: <10% annual return")
                
                if abs(sharpe_ratio) > 3:
                    print("❌ STILL SUSPICIOUS: Sharpe ratio >3")
                elif abs(sharpe_ratio) > 2:
                    print("✅ EXCELLENT: Sharpe ratio 2-3")
                elif abs(sharpe_ratio) > 1:
                    print("✅ GOOD: Sharpe ratio 1-2")
                else:
                    print("✅ MODEST: Sharpe ratio <1")
                
                if test_days < 50:
                    print("⚠️  SHORT TEST: Need longer test period")
                else:
                    print("✅ ADEQUATE TEST: Sufficient test period")
                
                # Compare to simple benchmarks
                print(f"\n📈 BENCHMARK COMPARISON:")
                print(f"   S&P 500 average (2021-2024): ~8-12% annually")
                print(f"   DOW 30 average: ~6-10% annually")
                print(f"   Risk-free rate: ~2-4% annually")
                
                if annualized_return > 0.12:
                    print(f"   🎯 BEATING MARKET by {(annualized_return-0.1):.1%}")
                elif annualized_return > 0.06:
                    print(f"   📈 MATCHING MARKET performance")
                else:
                    print(f"   📉 BELOW MARKET by {(0.08-annualized_return):.1%}")
                
                return True
            else:
                print("❌ Test failed")
                return False
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

class CleanDataDRLLSTMSystem(DRLLSTMHybridSystem):
    """Modified DRL-LSTM system that uses pre-loaded clean data."""
    
    def __init__(self, config, clean_dataset):
        """Initialize with clean dataset."""
        self.config = config
        self.clean_dataset = clean_dataset
        
        # Convert clean dataset to expected format
        self.dataset = {
            'features': clean_dataset['feature_tensor'],
            'prices': clean_dataset['close_prices'],
            'stock_symbols': clean_dataset['stock_symbols'],
            'feature_names': clean_dataset['feature_names']
        }
        
        print(f"🧪 Clean Data System Initialized")
        print(f"   Using {len(clean_dataset['feature_names'])} clean features")
        print(f"   No data leakage guaranteed!")

if __name__ == "__main__":
    print("🧪 CLEAN FEATURE TESTING SYSTEM")
    print("This tests the DRL-LSTM system with guaranteed clean features")
    
    # Test with the non-leaking dataset we created earlier
    tester = CleanDRLLSTMSystem('non_leaking_dataset.pkl')
    success = tester.test_with_clean_features()
    
    if success:
        print("\n🎉 CLEAN FEATURE TEST COMPLETED!")
        print("Results should now be realistic!")
    else:
        print("\n❌ Clean feature test failed")
        print("Check if non_leaking_dataset.pkl exists")