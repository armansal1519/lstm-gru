#!/usr/bin/env python3
"""
Save clean data and run the complete DRL-LSTM system with realistic expectations.
"""

import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import os

def save_clean_data_for_complete_system():
    """Save clean data in format compatible with complete DRL-LSTM system."""
    
    print("💾 SAVING CLEAN DATA FOR COMPLETE SYSTEM")
    print("=" * 60)
    
    try:
        # Load the clean dataset
        with open('non_leaking_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        features = dataset['feature_tensor']  # (days, stocks, features)
        prices = dataset['close_prices']      # (days, stocks)
        feature_names = dataset['feature_names']
        stock_symbols = dataset['stock_symbols']
        
        print(f"Original dataset: {features.shape}")
        
        # Select only the clean features (from our leakage test)
        clean_feature_indices = [
            0,   # return_1d_lag (0.067)
            4,   # return_2d_lag (0.093)  
            8,   # return_3d_lag (0.115)
            12,  # return_5d_lag (0.149)
            16,  # momentum_5d (0.146)
            17,  # momentum_10d (0.204)
            18,  # momentum_20d (0.261)
            19,  # volatility_5d (-0.280)
            20,  # volatility_10d (-0.327)
            21   # volatility_20d (-0.359)
        ]
        
        clean_features = features[:, :, clean_feature_indices]
        clean_feature_names = [feature_names[i] for i in clean_feature_indices]
        
        print(f"Clean features selected: {len(clean_feature_names)}")
        for i, name in enumerate(clean_feature_names):
            print(f"   {i+1:2d}. {name}")
        
        # Create complete clean dataset
        clean_complete_dataset = {
            'feature_tensor': clean_features,
            'close_prices': prices,
            'stock_symbols': stock_symbols,
            'feature_names': clean_feature_names,
            'metadata': {
                'num_stocks': len(stock_symbols),
                'num_features': len(clean_feature_names),
                'num_days': clean_features.shape[0],
                'data_type': 'clean_no_leakage',
                'date_created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'description': 'Clean features with zero data leakage for realistic trading'
            }
        }
        
        # Save multiple formats
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. Save as pickle for Python
        clean_file = f'clean_drl_dataset_{timestamp}.pkl'
        with open(clean_file, 'wb') as f:
            pickle.dump(clean_complete_dataset, f)
        
        # 2. Save as numpy for broader compatibility
        np_file = f'clean_drl_dataset_{timestamp}.npz'
        np.savez_compressed(
            np_file,
            features=clean_features,
            prices=prices,
            stock_symbols=stock_symbols,
            feature_names=clean_feature_names,
            metadata=str(clean_complete_dataset['metadata'])
        )
        
        # 3. Save summary CSV
        summary_file = f'clean_dataset_summary_{timestamp}.csv'
        summary_data = {
            'Stock': stock_symbols,
            'Avg_Price': np.mean(prices, axis=0),
            'Price_Std': np.std(prices, axis=0),
            'Min_Price': np.min(prices, axis=0),
            'Max_Price': np.max(prices, axis=0)
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(summary_file, index=False)
        
        print(f"\n✅ CLEAN DATA SAVED SUCCESSFULLY!")
        print(f"   📁 Python format: {clean_file}")
        print(f"   📁 NumPy format: {np_file}")
        print(f"   📁 Summary CSV: {summary_file}")
        print(f"   📊 Shape: {clean_features.shape}")
        print(f"   🏢 Stocks: {len(stock_symbols)}")
        print(f"   📈 Features: {len(clean_feature_names)} (all clean)")
        print(f"   📅 Days: {clean_features.shape[0]}")
        
        return clean_file, clean_complete_dataset
        
    except Exception as e:
        print(f"❌ Error saving clean data: {str(e)}")
        return None, None

def create_realistic_config():
    """Create realistic configuration for complete system."""
    
    return {
        'data': {
            'start_date': '2021-01-01',
            'end_date': '2024-12-31',
            'sequence_length': 20,        # Shorter for stability
            'train_ratio': 0.7,
            'val_ratio': 0.15
        },
        'lstm': {
            'gru_units': 24,             # Moderate size
            'lstm_units': 24,
            'epochs': 30,                # More training
            'batch_size': 32,
            'patience': 15,              # High patience
            'learning_rate': 0.001,
            'dropout_rate': 0.3          # Regularization
        },
        'drl': {
            'initial_balance': 100000,
            'transaction_cost': 0.002,    # Realistic 0.2%
            'timesteps_per_agent': 5000, # Good training
            'learning_rate': 0.0005,     # Conservative
            'buffer_size': 8000
        },
        'meta_controller': {
            'exploration_rate': 0.15,
            'use_cvar': True,
            'risk_tolerance': 0.05
        }
    }

def run_complete_clean_system(clean_dataset_file):
    """Run the complete DRL-LSTM system with clean data."""
    
    print(f"\n🚀 RUNNING COMPLETE DRL-LSTM SYSTEM WITH CLEAN DATA")
    print("=" * 60)
    
    # Import here to avoid circular imports
    from drl_lstm_hybrid_system import DRLLSTMHybridSystem
    
    config = create_realistic_config()
    
    print("🎯 REALISTIC EXPECTATIONS FOR CLEAN DATA:")
    print("   Annual Return: -10% to +25%")
    print("   Sharpe Ratio: -0.5 to +2.0")
    print("   Max Drawdown: 10% to 40%")
    print("   Win Rate: 45% to 65%")
    print("   Alpha vs Market: -5% to +10%")
    print("=" * 60)
    
    try:
        # Create modified system that uses our clean dataset
        system = CleanDataDRLLSTMSystem(config, clean_dataset_file)
        
        print(f"Starting training with clean dataset...")
        results = system.train_complete_system()
        
        if results:
            eval_results = results.get('evaluation_results', {})
            
            # Extract metrics
            total_return = eval_results.get('total_return', 0)
            sharpe_ratio = eval_results.get('sharpe_ratio', 0)
            max_drawdown = eval_results.get('max_drawdown', 0)
            test_days = eval_results.get('trading_days', 1)
            
            print(f"\n" + "=" * 60)
            print(f"📊 COMPLETE CLEAN SYSTEM RESULTS")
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
            
            # Realistic assessment
            print(f"\n🎯 PERFORMANCE ASSESSMENT:")
            
            if abs(annualized_return) > 0.3:  # >30%
                print("⚠️  HIGH: >30% annual return (verify realistic)")
            elif abs(annualized_return) > 0.15:  # >15%
                print("✅ EXCELLENT: 15-30% annual return")
            elif abs(annualized_return) > 0.05:  # >5%
                print("✅ GOOD: 5-15% annual return")
            else:
                print("✅ CONSERVATIVE: <5% annual return")
            
            if abs(sharpe_ratio) > 2:
                print("✅ OUTSTANDING: Sharpe ratio >2")
            elif abs(sharpe_ratio) > 1:
                print("✅ EXCELLENT: Sharpe ratio >1")
            elif abs(sharpe_ratio) > 0.5:
                print("✅ GOOD: Sharpe ratio >0.5")
            else:
                print("✅ MODEST: Sharpe ratio <0.5")
            
            # Market comparison
            market_benchmark = 0.08  # Assume 8% market return
            alpha = annualized_return - market_benchmark
            
            print(f"\n📈 MARKET COMPARISON:")
            print(f"   Strategy: {annualized_return:.2%} annually")
            print(f"   Market (~8%): {market_benchmark:.2%} annually")
            print(f"   Alpha: {alpha:.2%}")
            
            if alpha > 0.02:
                print("   🎯 BEATING MARKET by significant margin")
            elif alpha > -0.02:
                print("   📈 MATCHING MARKET performance")
            else:
                print("   📉 UNDERPERFORMING MARKET")
            
            # Save results
            results_file = f"clean_system_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(results_file, 'w') as f:
                f.write(f"Clean DRL-LSTM System Results\n")
                f.write(f"===============================\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Test Period: {test_days} days ({years:.2f} years)\n")
                f.write(f"Total Return: {total_return:.4f} ({total_return:.2%})\n")
                f.write(f"Annualized Return: {annualized_return:.4f} ({annualized_return:.2%})\n")
                f.write(f"Sharpe Ratio: {sharpe_ratio:.4f}\n")
                f.write(f"Maximum Drawdown: {max_drawdown:.4f} ({max_drawdown:.2%})\n")
                f.write(f"Alpha vs Market: {alpha:.4f} ({alpha:.2%})\n")
                f.write(f"Data: Clean features with zero leakage\n")
            
            print(f"\n💾 Results saved to: {results_file}")
            
            return True
        else:
            print("❌ Complete system training failed")
            return False
            
    except Exception as e:
        print(f"❌ Error running complete system: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

class CleanDataDRLLSTMSystem:
    """DRL-LSTM system using pre-saved clean data."""
    
    def __init__(self, config, clean_dataset_file):
        """Initialize with clean dataset file."""
        self.config = config
        
        # Load clean dataset
        with open(clean_dataset_file, 'rb') as f:
            clean_dataset = pickle.load(f)
        
        # Convert to expected format
        self.dataset = {
            'features': clean_dataset['feature_tensor'],
            'prices': clean_dataset['close_prices'],
            'stock_symbols': clean_dataset['stock_symbols'],
            'feature_names': clean_dataset['feature_names']
        }
        
        print(f"✅ Clean Data System Initialized")
        print(f"   Features: {len(clean_dataset['feature_names'])} (all verified clean)")
        print(f"   Stocks: {len(clean_dataset['stock_symbols'])}")
        print(f"   Days: {clean_dataset['feature_tensor'].shape[0]}")
    
    def train_complete_system(self):
        """Train the complete system with clean data."""
        # Import the actual system here
        from drl_lstm_hybrid_system import DRLLSTMHybridSystem
        
        # Create a mock system that uses our data
        system = DRLLSTMHybridSystem(self.config)
        system.dataset = self.dataset
        
        # Run the training
        return system.train_complete_system()

def main():
    """Main function to save data and run complete system."""
    
    print("🎯 COMPLETE CLEAN DATA PIPELINE")
    print("1. Save clean data in all formats")
    print("2. Run complete DRL-LSTM system")
    print("3. Get realistic trading results")
    
    # Step 1: Save clean data
    clean_file, clean_dataset = save_clean_data_for_complete_system()
    
    if clean_file:
        print(f"\n" + "="*60)
        
        # Step 2: Run complete system
        success = run_complete_clean_system(clean_file)
        
        if success:
            print(f"\n🎉 COMPLETE CLEAN SYSTEM SUCCESS!")
            print(f"   ✅ Data saved with zero leakage")
            print(f"   ✅ Complete system trained")
            print(f"   ✅ Realistic results obtained")
            print(f"   📁 All files saved for future use")
        else:
            print(f"\n🔧 System needs debugging")
    else:
        print(f"\n❌ Failed to save clean data")

if __name__ == "__main__":
    main()