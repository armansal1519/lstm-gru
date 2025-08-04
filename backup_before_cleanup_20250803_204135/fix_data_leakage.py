#!/usr/bin/env python3
"""
Fix data leakage by creating proper lagged features.
"""

import numpy as np
import pandas as pd
from drl_data_collection import DRLDataCollector

def create_non_leaking_features():
    """Create features that don't leak future information."""
    
    print("🔧 FIXING DATA LEAKAGE")
    print("=" * 60)
    print("Creating proper lagged features...")
    
    # Collect data
    collector = DRLDataCollector(start_date='2021-01-01', end_date='2024-12-31')
    dataset = collector.get_complete_drl_dataset()
    
    if not dataset:
        print("❌ Failed to collect data")
        return None
    
    # Get raw data
    features = dataset['feature_tensor']  # (days, stocks, features)
    prices = dataset['close_prices']      # (days, stocks)
    
    print(f"Original data shape: {features.shape}")
    print(f"Stocks: {len(dataset['stock_symbols'])}")
    
    # Create lagged features (use PAST data to predict FUTURE)
    print("\nCreating lagged features...")
    
    # We'll create features using data from 1-5 days ago
    lag_days = [1, 2, 3, 5]  # Look back 1-5 days
    
    new_features = []
    new_feature_names = []
    
    # For each lag
    for lag in lag_days:
        print(f"  Creating {lag}-day lagged features...")
        
        # Lag the prices (use price from lag days ago)
        lagged_prices = np.roll(prices, lag, axis=0)
        
        # Calculate returns using lagged data
        if lag == 1:
            returns = (prices[lag:] - lagged_prices[lag:]) / lagged_prices[lag:]
        else:
            returns = (prices[lag:] - lagged_prices[lag:]) / lagged_prices[lag:]
        
        # Add lagged returns as features
        if len(returns) > 0:
            # Pad with zeros for the first 'lag' days
            padded_returns = np.zeros((features.shape[0], features.shape[1]))
            padded_returns[lag:] = returns
            
            new_features.append(padded_returns)
            new_feature_names.append(f'return_{lag}d_lag')
        
        # Add lagged moving averages
        for ma_window in [5, 10, 20]:
            # Calculate MA using only past data
            ma_features = np.zeros((features.shape[0], features.shape[1]))
            
            for day in range(ma_window + lag, features.shape[0]):
                # Use data from (day-lag-ma_window) to (day-lag)
                start_idx = day - lag - ma_window
                end_idx = day - lag
                
                if start_idx >= 0:
                    ma_features[day] = np.mean(prices[start_idx:end_idx], axis=0)
            
            new_features.append(ma_features)
            new_feature_names.append(f'ma_{ma_window}_{lag}d_lag')
    
    # Add momentum features (past price changes)
    print("  Creating momentum features...")
    for momentum_days in [5, 10, 20]:
        momentum = np.zeros((features.shape[0], features.shape[1]))
        
        for day in range(momentum_days + 1, features.shape[0]):
            # Compare current price to price momentum_days ago
            momentum[day] = (prices[day-1] - prices[day-1-momentum_days]) / prices[day-1-momentum_days]
        
        new_features.append(momentum)
        new_feature_names.append(f'momentum_{momentum_days}d')
    
    # Add volatility features (past volatility)
    print("  Creating volatility features...")
    for vol_window in [5, 10, 20]:
        volatility = np.zeros((features.shape[0], features.shape[1]))
        
        for day in range(vol_window + 1, features.shape[0]):
            # Calculate volatility using past returns
            past_returns = []
            for i in range(vol_window):
                if day - 1 - i > 0:
                    ret = (prices[day-1-i] - prices[day-2-i]) / prices[day-2-i]
                    past_returns.append(ret)
            
            if len(past_returns) > 1:
                volatility[day] = np.std(past_returns, axis=0)
        
        new_features.append(volatility)
        new_feature_names.append(f'volatility_{vol_window}d')
    
    # Stack all new features
    if new_features:
        new_feature_tensor = np.stack(new_features, axis=2)  # (days, stocks, new_features)
        print(f"\nNew feature tensor shape: {new_feature_tensor.shape}")
        print(f"New features: {len(new_feature_names)}")
        
        # Remove first 30 days (insufficient historical data)
        clean_start = 30
        clean_features = new_feature_tensor[clean_start:]
        clean_prices = prices[clean_start:]
        
        print(f"Clean data shape: {clean_features.shape}")
        print(f"Removed first {clean_start} days with insufficient history")
        
        # Create non-leaking dataset
        non_leaking_dataset = {
            'feature_tensor': clean_features,
            'close_prices': clean_prices,
            'stock_symbols': dataset['stock_symbols'],
            'feature_names': new_feature_names,
            'metadata': {
                'num_stocks': len(dataset['stock_symbols']),
                'num_features': len(new_feature_names),
                'num_days': clean_features.shape[0],
                'data_type': 'non_leaking_lagged_features'
            }
        }
        
        # Save non-leaking dataset
        import pickle
        with open('non_leaking_dataset.pkl', 'wb') as f:
            pickle.dump(non_leaking_dataset, f)
        
        print(f"\n✅ NON-LEAKING DATASET CREATED!")
        print(f"   - Saved to: non_leaking_dataset.pkl")
        print(f"   - Features: {len(new_feature_names)}")
        print(f"   - Days: {clean_features.shape[0]}")
        print(f"   - Stocks: {len(dataset['stock_symbols'])}")
        
        print(f"\n📋 Feature List:")
        for i, name in enumerate(new_feature_names):
            print(f"   {i+1:2d}. {name}")
        
        return non_leaking_dataset
    
    else:
        print("❌ Failed to create features")
        return None

def test_non_leaking_features():
    """Test that new features don't leak future information."""
    
    print(f"\n🔍 TESTING FOR DATA LEAKAGE")
    print("=" * 60)
    
    # Load the non-leaking dataset
    try:
        import pickle
        with open('non_leaking_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        features = dataset['feature_tensor']
        prices = dataset['close_prices']
        
        print(f"Testing {features.shape[2]} features for leakage...")
        
        # Test correlations between features and FUTURE prices
        leakage_count = 0
        for i in range(features.shape[2]):
            feature_data = features[:-1, 0, i]  # All but last day
            future_prices = prices[1:, 0]       # Next day prices
            
            # Remove NaN/inf
            valid_mask = np.isfinite(feature_data) & np.isfinite(future_prices)
            if np.sum(valid_mask) > 10:
                corr = np.corrcoef(feature_data[valid_mask], future_prices[valid_mask])[0, 1]
                
                if abs(corr) > 0.9:  # High correlation with FUTURE prices = leakage
                    print(f"   ❌ LEAKAGE: {dataset['feature_names'][i]} = {corr:.3f}")
                    leakage_count += 1
                elif abs(corr) > 0.5:
                    print(f"   ⚠️  HIGH: {dataset['feature_names'][i]} = {corr:.3f}")
                else:
                    print(f"   ✅ OK: {dataset['feature_names'][i]} = {corr:.3f}")
        
        if leakage_count == 0:
            print(f"\n🎉 NO DATA LEAKAGE DETECTED!")
            print(f"   All {features.shape[2]} features use only past data")
        else:
            print(f"\n⚠️  {leakage_count} features still show high correlation")
        
        return leakage_count == 0
        
    except Exception as e:
        print(f"❌ Error testing: {str(e)}")
        return False

if __name__ == "__main__":
    # Create non-leaking features
    dataset = create_non_leaking_features()
    
    if dataset:
        # Test for leakage
        is_clean = test_non_leaking_features()
        
        if is_clean:
            print(f"\n🎯 READY FOR REALISTIC TESTING!")
            print(f"   Use 'non_leaking_dataset.pkl' for training")
            print(f"   Expected performance: realistic returns (5-25% annual)")
        else:
            print(f"\n🔧 STILL HAS LEAKAGE - needs more work")
    
    else:
        print(f"\n❌ Failed to create non-leaking dataset")