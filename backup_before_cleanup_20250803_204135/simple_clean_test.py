#!/usr/bin/env python3
"""
Simple test using only the 9 clean features we identified.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

def load_and_filter_clean_features():
    """Load the dataset and keep only the clean features."""
    
    print("🧪 LOADING AND FILTERING TO CLEAN FEATURES ONLY")
    print("=" * 60)
    
    try:
        with open('non_leaking_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        features = dataset['feature_tensor']  # (days, stocks, features)
        prices = dataset['close_prices']      # (days, stocks)
        feature_names = dataset['feature_names']
        
        print(f"Original dataset: {features.shape}")
        print(f"Feature names: {feature_names}")
        
        # These are the features that passed the leakage test (correlation < 0.3)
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
        
        # Keep only clean features
        clean_features = features[:, :, clean_feature_indices]
        clean_feature_names = [feature_names[i] for i in clean_feature_indices]
        
        print(f"\n✅ CLEAN FEATURES SELECTED:")
        for i, name in enumerate(clean_feature_names):
            print(f"   {i+1:2d}. {name}")
        
        print(f"\nClean dataset shape: {clean_features.shape}")
        
        return {
            'features': clean_features,
            'prices': prices,
            'feature_names': clean_feature_names,
            'stock_symbols': dataset['stock_symbols']
        }
        
    except Exception as e:
        print(f"❌ Error loading dataset: {str(e)}")
        return None

def simple_trading_simulation(dataset):
    """Simple trading simulation using clean features."""
    
    print(f"\n📈 SIMPLE TRADING SIMULATION")
    print("=" * 60)
    
    features = dataset['features']
    prices = dataset['prices']
    feature_names = dataset['feature_names']
    
    # Use first stock (AAPL) for simplicity
    stock_features = features[:, 0, :]  # (days, clean_features)
    stock_prices = prices[:, 0]         # (days,)
    
    print(f"Testing on: {dataset['stock_symbols'][0]}")
    print(f"Data points: {len(stock_prices)}")
    print(f"Price range: ${np.min(stock_prices):.2f} - ${np.max(stock_prices):.2f}")
    
    # Simple strategy: predict next day return based on clean features
    returns = np.diff(stock_prices) / stock_prices[:-1]
    
    # Split data
    split_point = int(len(returns) * 0.8)  # 80% train, 20% test
    
    train_features = stock_features[1:split_point]  # Skip first day (no return)
    train_returns = returns[:split_point-1]
    
    test_features = stock_features[split_point:-1]
    test_returns = returns[split_point-1:]
    test_prices = stock_prices[split_point:]
    
    print(f"Train period: {len(train_returns)} days")
    print(f"Test period: {len(test_returns)} days")
    
    # Simple linear strategy: use feature weighted average
    print(f"\n🤖 SIMPLE PREDICTION STRATEGY")
    
    # Calculate feature-return correlations on training data
    feature_weights = []
    for i, feature_name in enumerate(feature_names):
        if len(train_features) > 10:
            # Remove NaN/inf
            valid_mask = np.isfinite(train_features[:, i]) & np.isfinite(train_returns)
            if np.sum(valid_mask) > 10:
                corr = np.corrcoef(train_features[valid_mask, i], train_returns[valid_mask])[0, 1]
                if np.isfinite(corr):
                    feature_weights.append(corr)
                else:
                    feature_weights.append(0)
            else:
                feature_weights.append(0)
        else:
            feature_weights.append(0)
    
    feature_weights = np.array(feature_weights)
    print(f"Feature correlations with returns:")
    for i, (name, weight) in enumerate(zip(feature_names, feature_weights)):
        print(f"   {name}: {weight:.3f}")
    
    # Normalize weights
    if np.sum(np.abs(feature_weights)) > 0:
        feature_weights = feature_weights / np.sum(np.abs(feature_weights))
    
    # Make predictions on test set
    predictions = []
    for day in range(len(test_features)):
        # Weighted combination of features
        signal = np.dot(test_features[day], feature_weights)
        predictions.append(signal)
    
    predictions = np.array(predictions)
    
    # Trading simulation
    print(f"\n💰 TRADING SIMULATION")
    
    initial_balance = 100000
    balance = initial_balance
    shares = 0
    transaction_cost = 0.002  # 0.2%
    
    trades = []
    portfolio_values = [initial_balance]
    
    for day in range(len(predictions)):
        current_price = test_prices[day]
        prediction = predictions[day]
        
        # Simple strategy: buy if prediction > threshold, sell if < -threshold
        threshold = 0.001  # 0.1% threshold
        
        if prediction > threshold and shares == 0:
            # Buy signal
            shares_to_buy = int(balance / current_price * (1 - transaction_cost))
            if shares_to_buy > 0:
                cost = shares_to_buy * current_price * (1 + transaction_cost)
                if cost <= balance:
                    balance -= cost
                    shares += shares_to_buy
                    trades.append(('BUY', day, current_price, shares_to_buy))
        
        elif prediction < -threshold and shares > 0:
            # Sell signal
            proceeds = shares * current_price * (1 - transaction_cost)
            balance += proceeds
            trades.append(('SELL', day, current_price, shares))
            shares = 0
        
        # Calculate portfolio value
        portfolio_value = balance + shares * current_price
        portfolio_values.append(portfolio_value)
    
    # Final portfolio value
    final_price = test_prices[-1]
    if shares > 0:
        final_proceeds = shares * final_price * (1 - transaction_cost)
        balance += final_proceeds
        shares = 0
    
    final_portfolio_value = balance
    
    # Calculate performance metrics
    total_return = (final_portfolio_value - initial_balance) / initial_balance
    
    # Benchmark: buy and hold
    buy_hold_return = (test_prices[-1] - test_prices[0]) / test_prices[0]
    
    # Calculate some basic metrics
    portfolio_returns = np.diff(portfolio_values) / portfolio_values[:-1]
    portfolio_returns = portfolio_returns[np.isfinite(portfolio_returns)]
    
    if len(portfolio_returns) > 1:
        sharpe_ratio = np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252)
        max_drawdown = calculate_max_drawdown(portfolio_values)
    else:
        sharpe_ratio = 0
        max_drawdown = 0
    
    # Results
    test_period_years = len(test_returns) / 252.0
    annual_return = (1 + total_return) ** (1/test_period_years) - 1 if test_period_years > 0 else 0
    annual_buy_hold = (1 + buy_hold_return) ** (1/test_period_years) - 1 if test_period_years > 0 else 0
    
    print(f"\n📊 REALISTIC TRADING RESULTS")
    print("=" * 60)
    print(f"Test Period: {len(test_returns)} days ({test_period_years:.2f} years)")
    print(f"Number of Trades: {len(trades)}")
    print(f"")
    print(f"Strategy Performance:")
    print(f"  Total Return: {total_return:.2%}")
    print(f"  Annual Return: {annual_return:.2%}")
    print(f"  Sharpe Ratio: {sharpe_ratio:.2f}")
    print(f"  Max Drawdown: {max_drawdown:.2%}")
    print(f"")
    print(f"Buy & Hold Benchmark:")
    print(f"  Total Return: {buy_hold_return:.2%}")
    print(f"  Annual Return: {annual_buy_hold:.2%}")
    print(f"")
    print(f"Alpha (Excess Return): {annual_return - annual_buy_hold:.2%}")
    
    # Reality check
    print(f"\n🔍 REALITY CHECK:")
    if abs(annual_return) > 0.5:
        print("❌ SUSPICIOUS: >50% annual return still seems high")
    elif abs(annual_return) > 0.25:
        print("⚠️  GOOD: 25-50% annual return is optimistic but possible")
    elif abs(annual_return) > 0.05:
        print("✅ REALISTIC: 5-25% annual return is believable")
    else:
        print("✅ CONSERVATIVE: <5% annual return is very realistic")
    
    if abs(sharpe_ratio) > 3:
        print("❌ SUSPICIOUS: Sharpe ratio >3 is very rare")
    elif abs(sharpe_ratio) > 1.5:
        print("✅ EXCELLENT: Sharpe ratio >1.5 is very good")
    elif abs(sharpe_ratio) > 0.5:
        print("✅ GOOD: Sharpe ratio >0.5 is decent")
    else:
        print("✅ MODEST: Low but realistic Sharpe ratio")
    
    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'trades': trades,
        'benchmark_return': buy_hold_return
    }

def calculate_max_drawdown(portfolio_values):
    """Calculate maximum drawdown."""
    peak = portfolio_values[0]
    max_dd = 0
    
    for value in portfolio_values:
        if value > peak:
            peak = value
        
        drawdown = (peak - value) / peak
        if drawdown > max_dd:
            max_dd = drawdown
    
    return max_dd

def main():
    """Main testing function."""
    
    print("🧪 SIMPLE CLEAN FEATURE TRADING TEST")
    print("Using only the 10 features that passed leakage test")
    print("Expected: Realistic trading performance with clean data")
    
    # Load and filter to clean features
    clean_dataset = load_and_filter_clean_features()
    
    if clean_dataset:
        # Run simple trading simulation
        results = simple_trading_simulation(clean_dataset)
        
        if results:
            print(f"\n🎉 CLEAN FEATURE TEST COMPLETED!")
            print(f"These results use only clean, non-leaking features.")
            print(f"Performance should be realistic and believable.")
        else:
            print(f"\n❌ Trading simulation failed")
    else:
        print(f"\n❌ Failed to load clean dataset")
        print("Make sure 'non_leaking_dataset.pkl' exists")

if __name__ == "__main__":
    main()