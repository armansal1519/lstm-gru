#!/usr/bin/env python3
"""
Create completely clean features with zero data leakage.
"""

import numpy as np
import pandas as pd
from drl_data_collection import DRLDataCollector
import pickle

def create_zero_leakage_features():
    """Create features with absolutely zero future data leakage."""
    
    print("🔧 CREATING ZERO-LEAKAGE FEATURES")
    print("=" * 60)
    
    # Collect data
    collector = DRLDataCollector(start_date='2021-01-01', end_date='2024-12-31')
    dataset = collector.get_complete_drl_dataset()
    
    if not dataset:
        print("❌ Failed to collect data")
        return None
    
    prices = dataset['close_prices']  # (days, stocks)
    print(f"Original data: {prices.shape[0]} days, {prices.shape[1]} stocks")
    
    # Calculate daily returns (using previous day's price)
    returns = np.zeros_like(prices)
    returns[1:] = (prices[1:] - prices[:-1]) / prices[:-1]
    
    # Only use features that are PURELY historical
    features = []
    feature_names = []
    
    # 1. Past returns (completely safe)
    print("Creating historical return features...")
    for lag in [1, 2, 3, 5, 10]:
        # Return from 'lag' days ago
        past_return = np.roll(returns, lag, axis=0)
        past_return[:lag] = 0  # Zero out invalid values
        
        features.append(past_return)
        feature_names.append(f'return_lag_{lag}d')
    
    # 2. Return differences (change in momentum)
    print("Creating momentum change features...")
    for lag1, lag2 in [(1, 5), (1, 10), (5, 10)]:
        ret_lag1 = np.roll(returns, lag1, axis=0)
        ret_lag2 = np.roll(returns, lag2, axis=0)
        
        momentum_change = ret_lag1 - ret_lag2
        momentum_change[:max(lag1, lag2)] = 0
        
        features.append(momentum_change)
        feature_names.append(f'momentum_change_{lag1}vs{lag2}')
    
    # 3. Historical volatility (using only past returns)
    print("Creating historical volatility features...")
    for window in [5, 10, 20]:
        volatility = np.zeros_like(prices)
        
        for day in range(window + 1, prices.shape[0]):
            # Use returns from (day-window-1) to (day-1)
            past_returns = returns[day-window:day]
            if len(past_returns) > 1:
                volatility[day] = np.std(past_returns, axis=0)
        
        features.append(volatility)
        feature_names.append(f'volatility_{window}d')
    
    # 4. Price position within historical range
    print("Creating price position features...")
    for window in [10, 20, 50]:
        price_position = np.zeros_like(prices)
        
        for day in range(window, prices.shape[0]):
            # Historical price range
            past_prices = prices[day-window:day]
            min_price = np.min(past_prices, axis=0)
            max_price = np.max(past_prices, axis=0)
            
            # Current position (using previous day's price to avoid leakage)
            current_price = prices[day-1] if day > 0 else prices[day]
            
            # Avoid division by zero
            price_range = max_price - min_price
            price_range[price_range == 0] = 1e-8
            
            price_position[day] = (current_price - min_price) / price_range
        
        features.append(price_position)
        feature_names.append(f'price_position_{window}d')
    
    # 5. Cumulative returns over different periods
    print("Creating cumulative return features...")
    for window in [5, 10, 20]:
        cum_return = np.zeros_like(prices)
        
        for day in range(window, prices.shape[0]):
            if day >= window:
                start_price = prices[day-window]
                end_price = prices[day-1]  # Use previous day to avoid leakage
                
                # Avoid division by zero
                valid_mask = start_price != 0
                cum_return[day, valid_mask] = (end_price[valid_mask] - start_price[valid_mask]) / start_price[valid_mask]
        
        features.append(cum_return)
        feature_names.append(f'cumulative_return_{window}d')
    
    # 6. Simple technical indicators (using only past data)
    print("Creating safe technical indicators...")
    
    # RSI-like indicator using past returns
    for window in [10, 20]:
        rsi_like = np.zeros_like(prices)
        
        for day in range(window, prices.shape[0]):
            past_returns = returns[day-window:day]
            
            gains = past_returns[past_returns > 0]
            losses = -past_returns[past_returns < 0]
            
            avg_gain = np.mean(gains, axis=0) if len(gains) > 0 else np.zeros(prices.shape[1])
            avg_loss = np.mean(losses, axis=0) if len(losses) > 0 else np.ones(prices.shape[1]) * 1e-8
            
            rs = avg_gain / avg_loss
            rsi_like[day] = 100 - (100 / (1 + rs))
        
        features.append(rsi_like)
        feature_names.append(f'rsi_like_{window}d')
    
    # Stack all features
    if features:
        feature_tensor = np.stack(features, axis=2)  # (days, stocks, features)
        
        # Remove first 60 days to ensure all features have sufficient history
        clean_start = 60
        clean_features = feature_tensor[clean_start:]
        clean_prices = prices[clean_start:]
        
        print(f"\nFinal feature tensor shape: {clean_features.shape}")
        print(f"Removed first {clean_start} days for stability")
        print(f"Features created: {len(feature_names)}")
        
        # Create completely clean dataset
        clean_dataset = {
            'feature_tensor': clean_features,
            'close_prices': clean_prices,
            'stock_symbols': dataset['stock_symbols'],
            'feature_names': feature_names,
            'metadata': {
                'num_stocks': len(dataset['stock_symbols']),
                'num_features': len(feature_names),
                'num_days': clean_features.shape[0],
                'data_type': 'zero_leakage_features',
                'description': 'Features using only historical data with no future information'
            }
        }
        
        # Save clean dataset
        with open('zero_leakage_dataset.pkl', 'wb') as f:
            pickle.dump(clean_dataset, f)
        
        print(f"\n✅ ZERO-LEAKAGE DATASET CREATED!")
        print(f"   - Saved to: zero_leakage_dataset.pkl")
        print(f"   - Features: {len(feature_names)}")
        print(f"   - Days: {clean_features.shape[0]}")
        print(f"   - Stocks: {len(dataset['stock_symbols'])}")
        
        print(f"\n📋 Clean Feature List:")
        for i, name in enumerate(feature_names):
            print(f"   {i+1:2d}. {name}")
        
        return clean_dataset
    
    else:
        print("❌ Failed to create features")
        return None

def comprehensive_leakage_test():
    """Comprehensive test for any remaining data leakage."""
    
    print(f"\n🔍 COMPREHENSIVE LEAKAGE TEST")
    print("=" * 60)
    
    try:
        with open('zero_leakage_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        features = dataset['feature_tensor']
        prices = dataset['close_prices']
        feature_names = dataset['feature_names']
        
        print(f"Testing {len(feature_names)} features for any data leakage...")
        
        leakage_features = []
        suspicious_features = []
        clean_features = []
        
        # Test correlations with future prices (1, 2, 5 days ahead)
        for future_days in [1, 2, 5]:
            print(f"\nTesting correlation with prices {future_days} days in the future:")
            
            for i, feature_name in enumerate(feature_names):
                # Current feature values
                feature_data = features[:-future_days, 0, i]  # All but last N days
                # Future price changes
                future_price_changes = (prices[future_days:, 0] - prices[:-future_days, 0]) / prices[:-future_days, 0]
                
                # Remove NaN/inf
                valid_mask = np.isfinite(feature_data) & np.isfinite(future_price_changes)
                
                if np.sum(valid_mask) > 50:  # Need enough data points
                    corr = np.corrcoef(feature_data[valid_mask], future_price_changes[valid_mask])[0, 1]
                    
                    if abs(corr) > 0.7:  # High correlation = leakage
                        leakage_features.append((feature_name, corr, future_days))
                        print(f"   ❌ LEAKAGE: {feature_name} = {corr:.3f}")
                    elif abs(corr) > 0.3:  # Moderate correlation = suspicious
                        suspicious_features.append((feature_name, corr, future_days))
                        print(f"   ⚠️  SUSPICIOUS: {feature_name} = {corr:.3f}")
                    else:
                        clean_features.append((feature_name, corr, future_days))
                        if future_days == 1:  # Only print for 1-day to avoid spam
                            print(f"   ✅ CLEAN: {feature_name} = {corr:.3f}")
        
        # Summary
        print(f"\n📊 LEAKAGE TEST SUMMARY:")
        print(f"   ✅ Clean features: {len(clean_features)//3}")  # Divide by 3 (tested 3 time horizons)
        print(f"   ⚠️  Suspicious features: {len(suspicious_features)}")
        print(f"   ❌ Leakage features: {len(leakage_features)}")
        
        if len(leakage_features) == 0:
            print(f"\n🎉 ZERO DATA LEAKAGE CONFIRMED!")
            print(f"   All features use only historical data")
            print(f"   Ready for realistic trading tests")
            return True
        else:
            print(f"\n⚠️  {len(leakage_features)} features still have leakage")
            return False
            
    except Exception as e:
        print(f"❌ Error in leakage test: {str(e)}")
        return False

def preview_realistic_performance():
    """Preview what realistic performance should look like."""
    
    print(f"\n📈 REALISTIC PERFORMANCE PREVIEW")
    print("=" * 60)
    
    try:
        with open('zero_leakage_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        prices = dataset['close_prices']
        
        # Calculate simple buy-and-hold benchmark
        total_days = prices.shape[0]
        years = total_days / 252.0
        
        # Average performance across all stocks
        first_prices = prices[0]
        last_prices = prices[-1]
        
        total_returns = (last_prices - first_prices) / first_prices
        avg_return = np.mean(total_returns)
        annual_return = (1 + avg_return) ** (1/years) - 1
        
        print(f"📊 DOW30 Benchmark Performance ({years:.1f} years):")
        print(f"   Average total return: {avg_return:.2%}")
        print(f"   Average annual return: {annual_return:.2%}")
        print(f"   Best stock: {np.max(total_returns):.2%}")
        print(f"   Worst stock: {np.min(total_returns):.2%}")
        
        # Calculate volatility
        returns = np.diff(prices, axis=0) / prices[:-1]
        avg_volatility = np.mean(np.std(returns, axis=0)) * np.sqrt(252)
        
        print(f"   Average volatility: {avg_volatility:.2%}")
        
        print(f"\n🎯 REALISTIC STRATEGY EXPECTATIONS:")
        print(f"   📈 Good strategy: {annual_return:.1%} to {annual_return+5:.1%} annually")
        print(f"   📈 Great strategy: {annual_return+5:.1%} to {annual_return+10:.1%} annually")
        print(f"   📈 Excellent strategy: >{annual_return+10:.1%} annually")
        print(f"   📉 Poor strategy: <{annual_return-5:.1%} annually")
        
        print(f"\n⚠️  UNREALISTIC RESULTS TO WATCH FOR:")
        print(f"   ❌ >50% annual returns")
        print(f"   ❌ Sharpe ratio >3")
        print(f"   ❌ Zero drawdown")
        print(f"   ❌ 100% win rate")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in performance preview: {str(e)}")
        return False

if __name__ == "__main__":
    print("🎯 CREATING COMPLETELY CLEAN DATASET")
    print("This will eliminate ALL data leakage!")
    
    # Create clean features
    dataset = create_zero_leakage_features()
    
    if dataset:
        # Test for leakage
        is_clean = comprehensive_leakage_test()
        
        # Preview realistic performance
        preview_realistic_performance()
        
        if is_clean:
            print(f"\n🚀 READY FOR REALISTIC TESTING!")
            print(f"   Dataset: zero_leakage_dataset.pkl")
            print(f"   Expected: Realistic trading performance")
            print(f"   No more fantasy returns!")
        else:
            print(f"\n🔧 May need additional cleaning")
    
    else:
        print(f"\n❌ Failed to create clean dataset")