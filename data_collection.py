import yfinance as yf
import pandas as pd
import numpy as np
import ta
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StockDataCollector:
    """
    Data collection and preprocessing for stock price prediction using LSTM-GRU hybrid model.
    Implements 42 technical indicators as mentioned in the paper.
    """
    
    def __init__(self, symbol='AAPL', start_date='2020-01-01', end_date=None):
        """
        Initialize the data collector.
        
        Args:
            symbol (str): Stock symbol
            start_date (str): Start date for data collection
            end_date (str): End date for data collection (defaults to today)
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        
    def fetch_stock_data(self):
        """
        Fetch historical stock data from Yahoo Finance.
        
        Returns:
            pd.DataFrame: Raw stock data with OHLCV
        """
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(start=self.start_date, end=self.end_date)
            
            if data.empty:
                raise ValueError(f"No data found for {self.symbol}")
                
            print(f"Successfully fetched {len(data)} days of data for {self.symbol}")
            return data
            
        except Exception as e:
            print(f"Error fetching data for {self.symbol}: {e}")
            return None
    
    def calculate_technical_indicators(self, data):
        """
        Calculate 42 technical indicators as mentioned in the paper.
        
        Args:
            data (pd.DataFrame): Raw stock data
            
        Returns:
            pd.DataFrame: Data with technical indicators
        """
        df = data.copy()
        
        # Price-based indicators
        df['SMA_5'] = ta.trend.sma_indicator(df['Close'], window=5)
        df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        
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
        
        # Support and resistance levels (simplified)
        df['Support_Level'] = df['Low'].rolling(window=20).min()
        df['Resistance_Level'] = df['High'].rolling(window=20).max()
        df['Price_vs_Support'] = (df['Close'] - df['Support_Level']) / df['Support_Level']
        df['Price_vs_Resistance'] = (df['Close'] - df['Resistance_Level']) / df['Resistance_Level']
        
        print(f"Calculated {len([col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']])} technical indicators")
        
        return df
    
    def handle_missing_data(self, data):
        """
        Handle null data using null data removal method as mentioned in the paper.
        
        Args:
            data (pd.DataFrame): Data with potential missing values
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        # Remove rows with any missing values
        original_len = len(data)
        cleaned_data = data.dropna()
        removed_rows = original_len - len(cleaned_data)
        
        if removed_rows > 0:
            print(f"Removed {removed_rows} rows with missing data")
        
        return cleaned_data
    
    def normalize_data(self, data):
        """
        Normalize data using Min-Max normalization to scale to [0,1] range.
        
        Args:
            data (pd.DataFrame): Raw data
            
        Returns:
            tuple: (normalized_data, scaler_info)
        """
        from sklearn.preprocessing import MinMaxScaler
        
        # Separate features and target
        feature_columns = [col for col in data.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Create scaler for features
        feature_scaler = MinMaxScaler()
        normalized_features = feature_scaler.fit_transform(data[feature_columns])
        
        # Create scaler for target (Close price)
        target_scaler = MinMaxScaler()
        normalized_target = target_scaler.fit_transform(data[['Close']])
        
        # Combine normalized data
        normalized_data = pd.DataFrame(normalized_features, columns=feature_columns, index=data.index)
        normalized_data['Close'] = normalized_target
        
        # Add OHLCV data (normalized)
        price_scaler = MinMaxScaler()
        normalized_prices = price_scaler.fit_transform(data[['Open', 'High', 'Low', 'Close']])
        normalized_data[['Open', 'High', 'Low']] = normalized_prices[:, :3]
        
        # Volume normalization
        volume_scaler = MinMaxScaler()
        normalized_data['Volume'] = volume_scaler.fit_transform(data[['Volume']])
        
        scaler_info = {
            'feature_scaler': feature_scaler,
            'target_scaler': target_scaler,
            'price_scaler': price_scaler,
            'volume_scaler': volume_scaler
        }
        
        print("Data normalized using Min-Max scaling")
        return normalized_data, scaler_info
    
    def split_dataset(self, data, train_ratio=0.7, test_ratio=0.2, val_ratio=0.1):
        """
        Split dataset into training (70%), testing (20%), and validation (10%) sets.
        
        Args:
            data (pd.DataFrame): Complete dataset
            train_ratio (float): Training set ratio
            test_ratio (float): Testing set ratio
            val_ratio (float): Validation set ratio
            
        Returns:
            tuple: (train_data, test_data, val_data)
        """
        total_samples = len(data)
        train_end = int(total_samples * train_ratio)
        test_end = int(total_samples * (train_ratio + test_ratio))
        
        train_data = data.iloc[:train_end]
        test_data = data.iloc[train_end:test_end]
        val_data = data.iloc[test_end:]
        
        print(f"Dataset split: Train={len(train_data)}, Test={len(test_data)}, Val={len(val_data)}")
        
        return train_data, test_data, val_data
    
    def prepare_sequences(self, data, sequence_length=30):
        """
        Prepare sequences for LSTM-GRU model with 30-day lookback.
        
        Args:
            data (pd.DataFrame): Normalized data
            sequence_length (int): Number of time steps to look back
            
        Returns:
            tuple: (X, y) - Features and targets
        """
        feature_columns = [col for col in data.columns if col != 'Close']
        
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            X.append(data[feature_columns].iloc[i-sequence_length:i].values)
            y.append(data['Close'].iloc[i])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Prepared {len(X)} sequences with shape {X.shape}")
        return X, y
    
    def get_complete_dataset(self):
        """
        Complete data pipeline: fetch, preprocess, and prepare data.
        
        Returns:
            dict: Complete dataset with all splits and scalers
        """
        # Fetch data
        raw_data = self.fetch_stock_data()
        if raw_data is None:
            return None
        
        # Calculate technical indicators
        data_with_indicators = self.calculate_technical_indicators(raw_data)
        
        # Handle missing data
        cleaned_data = self.handle_missing_data(data_with_indicators)
        
        # Normalize data
        normalized_data, scaler_info = self.normalize_data(cleaned_data)
        
        # Split dataset
        train_data, test_data, val_data = self.split_dataset(normalized_data)
        
        # Prepare sequences
        X_train, y_train = self.prepare_sequences(train_data)
        X_test, y_test = self.prepare_sequences(test_data)
        X_val, y_val = self.prepare_sequences(val_data)
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_test': X_test, 'y_test': y_test,
            'X_val': X_val, 'y_val': y_val,
            'scaler_info': scaler_info,
            'feature_names': [col for col in normalized_data.columns if col != 'Close'],
            'raw_data': raw_data
        }

if __name__ == "__main__":
    # Example usage
    collector = StockDataCollector(symbol='AAPL', start_date='2020-01-01')
    dataset = collector.get_complete_dataset()
    
    if dataset:
        print(f"Training set shape: {dataset['X_train'].shape}")
        print(f"Testing set shape: {dataset['X_test'].shape}")
        print(f"Validation set shape: {dataset['X_val'].shape}")
        print(f"Number of features: {len(dataset['feature_names'])}") 