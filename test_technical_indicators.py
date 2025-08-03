#!/usr/bin/env python3
"""
Test script to verify technical indicators work with current ta library version
"""

import pandas as pd
import numpy as np
import ta
from datetime import datetime, timedelta

def create_sample_data():
    """Create sample OHLCV data for testing"""
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    
    # Generate realistic stock data
    np.random.seed(42)
    n_days = len(dates)
    
    base_price = 100
    returns = np.random.normal(0.0005, 0.02, n_days)
    prices = base_price * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        'Open': prices * (1 + np.random.normal(0, 0.005, n_days)),
        'High': prices * (1 + np.abs(np.random.normal(0, 0.01, n_days))),
        'Low': prices * (1 - np.abs(np.random.normal(0, 0.01, n_days))),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, n_days)
    }, index=dates)
    
    # Ensure High >= Low and High >= Open, Close
    data['High'] = data[['Open', 'Close', 'High']].max(axis=1)
    data['Low'] = data[['Open', 'Close', 'Low']].min(axis=1)
    
    return data

def test_technical_indicators():
    """Test all technical indicators used in the project"""
    print("Testing technical indicators...")
    
    # Create sample data
    df = create_sample_data()
    print(f"Sample data shape: {df.shape}")
    
    # Test each indicator
    indicators = {}
    
    try:
        # Moving averages
        indicators['SMA_5'] = ta.trend.sma_indicator(df['Close'], window=5)
        indicators['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
        indicators['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        indicators['EMA_5'] = ta.trend.ema_indicator(df['Close'], window=5)
        indicators['EMA_10'] = ta.trend.ema_indicator(df['Close'], window=10)
        indicators['EMA_20'] = ta.trend.ema_indicator(df['Close'], window=20)
        indicators['EMA_50'] = ta.trend.ema_indicator(df['Close'], window=50)
        print("✓ Moving averages")
        
        # Momentum indicators
        indicators['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        indicators['Stoch'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'], window=14)
        indicators['Stoch_Signal'] = ta.momentum.stoch_signal(df['High'], df['Low'], df['Close'], window=14)
        indicators['Williams_R'] = ta.momentum.williams_r(df['High'], df['Low'], df['Close'], lbp=14)
        indicators['CCI'] = ta.trend.cci(df['High'], df['Low'], df['Close'], window=20)
        print("✓ Momentum indicators")
        
        # Volatility indicators
        indicators['BB_Upper'] = ta.volatility.bollinger_hband(df['Close'], window=20)
        indicators['BB_Lower'] = ta.volatility.bollinger_lband(df['Close'], window=20)
        indicators['BB_Middle'] = ta.volatility.bollinger_mavg(df['Close'], window=20)
        indicators['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
        print("✓ Volatility indicators")
        
        # Volume indicators
        indicators['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        indicators['VWAP'] = ta.volume.volume_weighted_average_price(df['High'], df['Low'], df['Close'], df['Volume'])
        print("✓ Volume indicators")
        
        # Trend indicators
        indicators['MACD'] = ta.trend.macd(df['Close'])
        indicators['MACD_Signal'] = ta.trend.macd_signal(df['Close'])
        indicators['MACD_Histogram'] = ta.trend.macd_diff(df['Close'])
        indicators['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)
        indicators['DI_Plus'] = ta.trend.adx_pos(df['High'], df['Low'], df['Close'], window=14)
        indicators['DI_Minus'] = ta.trend.adx_neg(df['High'], df['Low'], df['Close'], window=14)
        print("✓ Trend indicators")
        
        # Additional momentum indicators
        indicators['ROC'] = ta.momentum.roc(df['Close'], window=10)
        indicators['MOM'] = df['Close'].diff(10)  # Manual momentum calculation
        print("✓ Additional momentum indicators")
        
        print(f"\n✅ All {len(indicators)} technical indicators calculated successfully!")
        print(f"ta library version: {ta.__version__}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing technical indicators: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_technical_indicators()
    
    if success:
        print("\n🎉 Technical indicators are working correctly!")
        print("You can now run the main PyTorch script: python main_pytorch.py")
    else:
        print("\n🔧 Please fix the technical indicators before running the main script.") 