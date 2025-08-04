#!/usr/bin/env python3
"""
Enhanced Data Collection for DRL-LSTM Hybrid System
Collect DOW30 historical data with technical indicators for DRL agents and LSTM-GRU model.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import ta
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class DRLDataCollector:
    """
    Enhanced data collector for DOW30 stocks with technical indicators
    for both DRL agents and LSTM-GRU model.
    """
    
    def __init__(self, start_date='2020-01-01', end_date='2025-12-31'):
        """
        Initialize the DRL data collector.
        
        Args:
            start_date (str): Start date for data collection
            end_date (str): End date for data collection
        """
        self.start_date = start_date
        self.end_date = end_date
        
        # DOW30 stock symbols (as of 2024)
        self.dow30_symbols = [
            'AAPL', 'MSFT', 'UNH', 'GS', 'HD', 'MCD', 'CAT', 'CRM', 'V', 'AXP',
            'BA', 'TRV', 'JPM', 'JNJ', 'PG', 'CVX', 'NKE', 'MRK', 'KO', 'WMT',
            'DIS', 'IBM', 'AMGN', 'HON', 'VZ', 'CSCO', 'WBA', 'MMM', 'INTC', 'DOW'
        ]
        
        self.feature_scalers = {}
        self.target_scalers = {}
        
        print(f"Initialized DRL Data Collector for {len(self.dow30_symbols)} DOW30 stocks")
        print(f"Date range: {start_date} to {end_date}")
    
    def fetch_multi_stock_data(self):
        """
        Fetch historical data for all DOW30 stocks.
        
        Returns:
            dict: Dictionary with stock symbols as keys and DataFrames as values
        """
        print("Fetching historical data for DOW30 stocks...")
        
        stock_data = {}
        failed_stocks = []
        
        for i, symbol in enumerate(self.dow30_symbols):
            try:
                print(f"Fetching data for {symbol} ({i+1}/{len(self.dow30_symbols)})")
                
                # Fetch data
                ticker = yf.Ticker(symbol)
                data = ticker.history(start=self.start_date, end=self.end_date)
                
                if len(data) > 0:
                    # Reset index to make Date a column
                    data.reset_index(inplace=True)
                    stock_data[symbol] = data
                    print(f"✓ {symbol}: {len(data)} trading days")
                else:
                    print(f"✗ {symbol}: No data available")
                    failed_stocks.append(symbol)
                    
            except Exception as e:
                print(f"✗ Error fetching {symbol}: {str(e)}")
                failed_stocks.append(symbol)
        
        if failed_stocks:
            print(f"Failed to fetch data for: {failed_stocks}")
            # Remove failed stocks from symbols list
            self.dow30_symbols = [s for s in self.dow30_symbols if s not in failed_stocks]
        
        print(f"Successfully collected data for {len(stock_data)} stocks")
        return stock_data
    
    def calculate_technical_indicators(self, data):
        """
        Calculate the same 42 technical indicators used in LSTM-GRU model.
        
        Args:
            data (pd.DataFrame): Stock data with OHLCV columns
            
        Returns:
            pd.DataFrame: Data with technical indicators
        """
        df = data.copy()
        
        # Moving averages
        df['SMA_5'] = ta.trend.sma_indicator(df['Close'], window=5)
        df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['EMA_5'] = ta.trend.ema_indicator(df['Close'], window=5)
        df['EMA_10'] = ta.trend.ema_indicator(df['Close'], window=10)
        df['EMA_20'] = ta.trend.ema_indicator(df['Close'], window=20)
        df['EMA_50'] = ta.trend.ema_indicator(df['Close'], window=50)
        
        # Momentum indicators
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        df['Stoch'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'], window=14)
        df['Stoch_Signal'] = ta.momentum.stoch_signal(df['High'], df['Low'], df['Close'], window=14)
        df['Williams_R'] = ta.momentum.williams_r(df['High'], df['Low'], df['Close'], lbp=14)
        df['CCI'] = ta.trend.cci(df['High'], df['Low'], df['Close'], window=20)
        
        # Volatility indicators
        df['BB_Upper'] = ta.volatility.bollinger_hband(df['Close'], window=20)
        df['BB_Lower'] = ta.volatility.bollinger_lband(df['Close'], window=20)
        df['BB_Middle'] = ta.volatility.bollinger_mavg(df['Close'], window=20)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        df['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
        
        # Volume indicators
        df['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        df['VWAP'] = ta.volume.volume_weighted_average_price(df['High'], df['Low'], df['Close'], df['Volume'])
        
        # Trend indicators
        df['MACD'] = ta.trend.macd(df['Close'])
        df['MACD_Signal'] = ta.trend.macd_signal(df['Close'])
        df['MACD_Histogram'] = ta.trend.macd_diff(df['Close'])
        
        df['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)
        df['DI_Plus'] = ta.trend.adx_pos(df['High'], df['Low'], df['Close'], window=14)
        df['DI_Minus'] = ta.trend.adx_neg(df['High'], df['Low'], df['Close'], window=14)
        
        # Price patterns
        df['Price_Range'] = df['High'] - df['Low']
        df['Price_Change'] = df['Close'] - df['Open']
        df['Price_Change_Pct'] = df['Price_Change'] / df['Open'] * 100
        
        # Moving average crossovers
        df['SMA_5_10_Cross'] = df['SMA_5'] - df['SMA_10']
        df['SMA_10_20_Cross'] = df['SMA_10'] - df['SMA_20']
        df['EMA_5_10_Cross'] = df['EMA_5'] - df['EMA_10']
        df['EMA_10_20_Cross'] = df['EMA_10'] - df['EMA_20']
        
        # Price position relative to moving averages
        df['Price_vs_SMA_20'] = (df['Close'] - df['SMA_20']) / df['SMA_20']
        df['Price_vs_EMA_20'] = (df['Close'] - df['EMA_20']) / df['EMA_20']
        
        # Additional momentum indicators
        df['ROC'] = ta.momentum.roc(df['Close'], window=10)
        df['MOM'] = df['Close'].diff(10)  # Manual momentum calculation
        
        # Volatility measures
        df['Volatility'] = df['Close'].rolling(window=20).std()
        df['Volatility_Ratio'] = df['Volatility'] / df['Close']
        
        # Volume-based indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Price acceleration
        df['Price_Acceleration'] = df['Price_Change_Pct'].diff()
        
        # Support and resistance levels
        df['Support_Level'] = df['Low'].rolling(window=20).min()
        df['Resistance_Level'] = df['High'].rolling(window=20).max()
        df['Price_vs_Support'] = (df['Close'] - df['Support_Level']) / df['Support_Level']
        df['Price_vs_Resistance'] = (df['Close'] - df['Resistance_Level']) / df['Resistance_Level']
        
        return df
    
    def prepare_drl_tensor(self, stock_data_dict):
        """
        Prepare 3D tensor for DRL agents: (trading_days × num_stocks × features)
        
        Args:
            stock_data_dict (dict): Dictionary of stock DataFrames
            
        Returns:
            tuple: (feature_tensor, close_prices, feature_names, dates)
        """
        print("Preparing DRL tensor...")
        
        # Get common dates across all stocks
        all_dates = None
        for symbol in self.dow30_symbols:
            if symbol in stock_data_dict:
                dates = pd.to_datetime(stock_data_dict[symbol]['Date'])
                if all_dates is None:
                    all_dates = set(dates)
                else:
                    all_dates = all_dates.intersection(set(dates))
        
        common_dates = sorted(list(all_dates))
        print(f"Found {len(common_dates)} common trading days")
        
        # Feature columns (excluding Date, and basic OHLCV which we'll handle separately)
        feature_columns = [
            'SMA_5', 'SMA_10', 'SMA_20', 'EMA_5', 'EMA_10', 'EMA_20', 'EMA_50',
            'RSI', 'Stoch', 'Stoch_Signal', 'Williams_R', 'CCI',
            'BB_Upper', 'BB_Lower', 'BB_Middle', 'BB_Width', 'BB_Position', 'ATR',
            'OBV', 'VWAP', 'MACD', 'MACD_Signal', 'MACD_Histogram',
            'ADX', 'DI_Plus', 'DI_Minus', 'Price_Range', 'Price_Change',
            'Price_Change_Pct', 'SMA_5_10_Cross', 'SMA_10_20_Cross',
            'EMA_5_10_Cross', 'EMA_10_20_Cross', 'Price_vs_SMA_20',
            'Price_vs_EMA_20', 'ROC', 'MOM', 'Volatility', 'Volatility_Ratio',
            'Volume_Ratio', 'Price_Acceleration', 'Price_vs_Support', 'Price_vs_Resistance'
        ]
        
        # Add OHLCV features
        ohlcv_features = ['Open', 'High', 'Low', 'Close', 'Volume']
        all_features = ohlcv_features + feature_columns
        
        # Initialize tensors
        num_days = len(common_dates)
        num_stocks = len(self.dow30_symbols)
        num_features = len(all_features)
        
        feature_tensor = np.full((num_days, num_stocks, num_features), np.nan)
        close_prices = np.full((num_days, num_stocks), np.nan)
        
        valid_stocks = []
        
        for stock_idx, symbol in enumerate(self.dow30_symbols):
            if symbol not in stock_data_dict:
                continue
                
            df = stock_data_dict[symbol]
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Filter for common dates
            df_filtered = df[df['Date'].isin(common_dates)].copy()
            df_filtered = df_filtered.sort_values('Date').reset_index(drop=True)
            
            if len(df_filtered) == num_days:
                # Extract features
                for feat_idx, feature in enumerate(all_features):
                    if feature in df_filtered.columns:
                        feature_tensor[:, stock_idx, feat_idx] = df_filtered[feature].values
                
                # Extract close prices
                close_prices[:, stock_idx] = df_filtered['Close'].values
                valid_stocks.append(symbol)
            else:
                print(f"Warning: {symbol} has {len(df_filtered)} days, expected {num_days}")
        
        print(f"Prepared tensor for {len(valid_stocks)} stocks")
        print(f"Tensor shape: {feature_tensor.shape}")
        
        return feature_tensor, close_prices, all_features, common_dates, valid_stocks
    
    def normalize_drl_data(self, feature_tensor, close_prices):
        """
        Normalize data for DRL agents and LSTM-GRU model.
        
        Args:
            feature_tensor (np.array): Feature tensor (days × stocks × features)
            close_prices (np.array): Close prices (days × stocks)
            
        Returns:
            tuple: (normalized_features, normalized_prices, feature_scalers, price_scalers)
        """
        print("Normalizing DRL data...")
        
        num_days, num_stocks, num_features = feature_tensor.shape
        
        # Normalize features for each stock separately
        normalized_features = feature_tensor.copy()
        feature_scalers = {}
        
        for stock_idx in range(num_stocks):
            stock_scalers = {}
            
            for feat_idx in range(num_features):
                feature_data = feature_tensor[:, stock_idx, feat_idx]
                
                # Skip if all NaN
                if not np.isnan(feature_data).all():
                    scaler = MinMaxScaler()
                    
                    # Reshape for scaler
                    valid_mask = ~np.isnan(feature_data)
                    if valid_mask.sum() > 1:  # Need at least 2 points
                        feature_reshaped = feature_data[valid_mask].reshape(-1, 1)
                        scaler.fit(feature_reshaped)
                        
                        # Transform all data
                        feature_data_reshaped = feature_data.reshape(-1, 1)
                        normalized_data = scaler.transform(feature_data_reshaped).flatten()
                        normalized_features[:, stock_idx, feat_idx] = normalized_data
                        
                        stock_scalers[feat_idx] = scaler
            
            feature_scalers[stock_idx] = stock_scalers
        
        # Normalize close prices for each stock separately
        normalized_prices = close_prices.copy()
        price_scalers = {}
        
        for stock_idx in range(num_stocks):
            price_data = close_prices[:, stock_idx]
            
            if not np.isnan(price_data).all():
                scaler = MinMaxScaler()
                valid_mask = ~np.isnan(price_data)
                
                if valid_mask.sum() > 1:
                    price_reshaped = price_data[valid_mask].reshape(-1, 1)
                    scaler.fit(price_reshaped)
                    
                    price_data_reshaped = price_data.reshape(-1, 1)
                    normalized_data = scaler.transform(price_data_reshaped).flatten()
                    normalized_prices[:, stock_idx] = normalized_data
                    
                    price_scalers[stock_idx] = scaler
        
        print("Data normalization completed")
        return normalized_features, normalized_prices, feature_scalers, price_scalers
    
    def split_drl_data(self, feature_tensor, close_prices, train_ratio=0.7, val_ratio=0.2):
        """
        Split data for training, validation, and testing.
        
        Args:
            feature_tensor (np.array): Feature tensor
            close_prices (np.array): Close prices
            train_ratio (float): Training data ratio
            val_ratio (float): Validation data ratio
            
        Returns:
            dict: Split data dictionary
        """
        num_days = feature_tensor.shape[0]
        
        train_end = int(num_days * train_ratio)
        val_end = int(num_days * (train_ratio + val_ratio))
        
        split_data = {
            'train_features': feature_tensor[:train_end],
            'train_prices': close_prices[:train_end],
            'val_features': feature_tensor[train_end:val_end],
            'val_prices': close_prices[train_end:val_end],
            'test_features': feature_tensor[val_end:],
            'test_prices': close_prices[val_end:],
            'split_indices': {
                'train_end': train_end,
                'val_end': val_end,
                'test_start': val_end
            }
        }
        
        print(f"Data split: Train={train_end}, Val={val_end-train_end}, Test={num_days-val_end}")
        return split_data
    
    def get_complete_drl_dataset(self):
        """
        Get complete dataset for DRL-LSTM hybrid system.
        
        Returns:
            dict: Complete dataset with all necessary components
        """
        print("=" * 60)
        print("DRL-LSTM Hybrid Data Collection Pipeline")
        print("=" * 60)
        
        # Step 1: Fetch multi-stock data
        stock_data_dict = self.fetch_multi_stock_data()
        
        if not stock_data_dict:
            print("No stock data collected. Exiting.")
            return None
        
        # Step 2: Calculate technical indicators for each stock
        print("\nCalculating technical indicators for each stock...")
        for symbol in list(stock_data_dict.keys()):
            try:
                stock_data_dict[symbol] = self.calculate_technical_indicators(stock_data_dict[symbol])
                stock_data_dict[symbol] = stock_data_dict[symbol].dropna()  # Remove NaN rows
                print(f"✓ {symbol}: {len(stock_data_dict[symbol])} clean rows")
            except Exception as e:
                print(f"✗ Error processing {symbol}: {str(e)}")
                del stock_data_dict[symbol]
                if symbol in self.dow30_symbols:
                    self.dow30_symbols.remove(symbol)
        
        # Step 3: Prepare DRL tensor
        feature_tensor, close_prices, feature_names, dates, valid_stocks = self.prepare_drl_tensor(stock_data_dict)
        
        # Step 4: Normalize data
        norm_features, norm_prices, feat_scalers, price_scalers = self.normalize_drl_data(feature_tensor, close_prices)
        
        # Step 5: Split data
        split_data = self.split_drl_data(norm_features, norm_prices)
        
        # Step 6: Prepare final dataset
        complete_dataset = {
            'raw_data': stock_data_dict,
            'feature_tensor': feature_tensor,
            'close_prices': close_prices,
            'normalized_features': norm_features,
            'normalized_prices': norm_prices,
            'feature_names': feature_names,
            'stock_symbols': valid_stocks,
            'dates': dates,
            'scalers': {
                'features': feat_scalers,
                'prices': price_scalers
            },
            'splits': split_data,
            'metadata': {
                'num_stocks': len(valid_stocks),
                'num_features': len(feature_names),
                'num_days': len(dates),
                'date_range': f"{dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}"
            }
        }
        
        print("\n" + "=" * 60)
        print("DRL-LSTM Dataset Summary:")
        print("=" * 60)
        print(f"Number of stocks: {complete_dataset['metadata']['num_stocks']}")
        print(f"Number of features: {complete_dataset['metadata']['num_features']}")
        print(f"Number of trading days: {complete_dataset['metadata']['num_days']}")
        print(f"Date range: {complete_dataset['metadata']['date_range']}")
        print(f"Tensor shape: {feature_tensor.shape}")
        print(f"Valid stocks: {valid_stocks}")
        print("=" * 60)
        
        return complete_dataset

if __name__ == "__main__":
    # Example usage
    print("DRL-LSTM Hybrid Data Collection System")
    print("Collecting DOW30 data with technical indicators...")
    
    collector = DRLDataCollector(start_date='2020-01-01', end_date='2024-12-31')
    dataset = collector.get_complete_drl_dataset()
    
    if dataset:
        print(f"\n✅ Dataset collection completed successfully!")
        print(f"Ready for DRL agents and LSTM-GRU model training")
    else:
        print(f"\n❌ Dataset collection failed")