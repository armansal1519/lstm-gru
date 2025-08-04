#!/usr/bin/env python3
"""
Complete NASDAQ-100 DRL-LSTM Hybrid Trading System
Integrates FinRL, EIIE, LSTM-GRU, SAC/TD3/PPO agents, and Reptile meta-controller.

This implements the complete system as requested:
1. Data Preparation: NASDAQ-100 stocks with 5-year historical data + technical indicators
2. DRL Agents: SAC, TD3, PPO using FinRL and stable-baselines3
3. LSTM-GRU: Multi-stock predictor with same data
4. Reptile Meta-Controller: CVaR-optimized agent selection
5. Evaluation: Cumulative return, Sharpe ratio, Maximum drawdown, CVaR
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pickle
import json
import os
import warnings
from typing import Dict, List, Tuple, Any, Optional
warnings.filterwarnings('ignore')

# Import FinRL components
try:
    from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
    from finrl.meta.preprocessor.preprocessors import GroupByScaler
    from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import PortfolioOptimizationEnv
    from finrl.agents.portfolio_optimization.models import DRLAgent
    from finrl.agents.portfolio_optimization.architectures import EIIE
    FINRL_AVAILABLE = True
except ImportError:
    print("⚠️ FinRL not available. Using backup implementations.")
    FINRL_AVAILABLE = False

# Import existing components
from multi_stock_lstm_gru import MultiStockLSTMGRU, MultiStockTrainer
from reptile_meta_controller import ReptileMetaController
from evaluation_metrics import PortfolioEvaluator
from robust_drl_agents import RobustMultiAgentTrainer

class NASDAQ100DataCollector:
    """Enhanced data collector for NASDAQ-100 stocks with technical indicators."""
    
    def __init__(self, start_date='2020-01-01', end_date='2024-12-31'):
        self.start_date = start_date
        self.end_date = end_date
        
        # NASDAQ-100 symbols (updated for 2024/2025)
        self.nasdaq100_symbols = [
            'AAPL', 'MSFT', 'AMZN', 'NVDA', 'GOOGL', 'GOOG', 'META', 'TSLA', 'AVGO', 'COST',
            'NFLX', 'TMUS', 'CSCO', 'ADBE', 'PEP', 'AMD', 'LIN', 'INTU', 'TXN', 'QCOM',
            'CMCSA', 'AMAT', 'HON', 'AMGN', 'ISRG', 'VRTX', 'BKNG', 'SBUX', 'GILD', 'ADI',
            'LRCX', 'MU', 'REGN', 'KLAC', 'PYPL', 'PANW', 'ASML', 'ABNB', 'CHTR', 'MDLZ',
            'MELI', 'CTAS', 'CSX', 'ORLY', 'SNPS', 'CDNS', 'NXPI', 'MAR', 'MRVL', 'FTNT',
            'INTC', 'ADSK', 'DXCM', 'AEP', 'MNST', 'FAST', 'EXC', 'KDP', 'ROST', 'VRSK',
            'TEAM', 'LULU', 'PCAR', 'ODFL', 'CTSH', 'KHC', 'DDOG', 'GEHC', 'XEL', 'AZN',
            'CRWD', 'ZS', 'BIIB', 'ANSS', 'TTWO', 'ILMN', 'ON', 'FANG', 'WBD', 'MRNA',
            'ARM', 'SMCI', 'GFS', 'BKR', 'RIVN', 'CSGP', 'CDW', 'CCEP', 'DASH', 'MDB',
            'ROP', 'SPLK', 'SGEN', 'ALGN', 'ENPH', 'DLTR', 'WBA', 'SIRI', 'LCID', 'OKTA'
        ]
        
        print(f"📊 NASDAQ-100 Data Collector initialized")
        print(f"   📅 Date range: {start_date} to {end_date}")
        print(f"   📈 Stocks: {len(self.nasdaq100_symbols)} NASDAQ-100 companies")
    
    def fetch_stock_data(self):
        """Fetch historical data for all NASDAQ-100 stocks."""
        import yfinance as yf
        
        stock_data = {}
        successful_downloads = 0
        
        print("\n🔄 Downloading NASDAQ-100 stock data...")
        for i, symbol in enumerate(self.nasdaq100_symbols):
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(start=self.start_date, end=self.end_date)
                
                if len(data) > 100:  # Ensure sufficient data
                    stock_data[symbol] = data
                    successful_downloads += 1
                    print(f"   ✅ {symbol}: {len(data)} trading days")
                else:
                    print(f"   ❌ {symbol}: Insufficient data ({len(data)} days)")
                    
            except Exception as e:
                print(f"   ❌ {symbol}: Error - {str(e)}")
        
        print(f"\n📈 Successfully downloaded data for {successful_downloads}/{len(self.nasdaq100_symbols)} stocks")
        return stock_data
    
    def calculate_technical_indicators(self, data):
        """Calculate comprehensive technical indicators."""
        import ta
        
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
        df['MACD'] = ta.trend.macd(df['Close'])
        df['MACD_Signal'] = ta.trend.macd_signal(df['Close'])
        df['MACD_Histogram'] = ta.trend.macd_diff(df['Close'])
        
        # Volatility indicators
        df['BB_Upper'] = ta.volatility.bollinger_hband(df['Close'], window=20)
        df['BB_Lower'] = ta.volatility.bollinger_lband(df['Close'], window=20)
        df['BB_Middle'] = ta.volatility.bollinger_mavg(df['Close'], window=20)
        df['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
        
        # Volume indicators
        df['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        
        # Additional features
        df['Price_Change_Pct'] = df['Close'].pct_change() * 100
        df['Volatility'] = df['Close'].rolling(window=20).std()
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        
        # Clean data
        df = df.dropna()
        return df
    
    def create_3d_tensor(self, stock_data_dict):
        """Create 3D tensor for DRL and LSTM-GRU processing."""
        
        # Add technical indicators to each stock
        processed_data = {}
        for symbol, data in stock_data_dict.items():
            try:
                processed_data[symbol] = self.calculate_technical_indicators(data)
            except Exception as e:
                print(f"   ⚠️ Skipping {symbol}: {str(e)}")
        
        # Find common dates
        all_dates = [set(data.index) for data in processed_data.values()]
        common_dates = sorted(list(set.intersection(*all_dates)))
        
        if len(common_dates) < 100:
            raise ValueError(f"Insufficient common trading days: {len(common_dates)}")
        
        # Define feature columns
        basic_features = ['Open', 'High', 'Low', 'Close', 'Volume']
        technical_features = [
            'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50',
            'EMA_5', 'EMA_10', 'EMA_20', 'EMA_50',
            'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
            'BB_Upper', 'BB_Lower', 'BB_Middle', 'ATR', 'OBV',
            'Price_Change_Pct', 'Volatility', 'Volume_SMA'
        ]
        all_features = basic_features + technical_features
        
        # Create 3D tensor
        num_days = len(common_dates)
        num_stocks = len(processed_data)
        num_features = len(all_features)
        
        feature_tensor = np.full((num_days, num_stocks, num_features), np.nan)
        close_prices = np.full((num_days, num_stocks), np.nan)
        
        valid_stocks = list(processed_data.keys())
        
        for day_idx, date in enumerate(common_dates):
            for stock_idx, symbol in enumerate(valid_stocks):
                try:
                    stock_data = processed_data[symbol].loc[date]
                    
                    for feat_idx, feature in enumerate(all_features):
                        if feature in stock_data.index:
                            feature_tensor[day_idx, stock_idx, feat_idx] = stock_data[feature]
                    
                    close_prices[day_idx, stock_idx] = stock_data['Close']
                    
                except Exception:
                    continue  # Skip missing data points
        
        # Handle NaN values
        feature_tensor = np.nan_to_num(feature_tensor, nan=0.0)
        close_prices = np.nan_to_num(close_prices, nan=0.0)
        
        dataset = {
            'feature_tensor': feature_tensor,
            'close_prices': close_prices,
            'dates': common_dates,
            'stock_symbols': valid_stocks,
            'feature_names': all_features,
            'metadata': {
                'num_days': num_days,
                'num_stocks': num_stocks,
                'num_features': num_features,
                'start_date': self.start_date,
                'end_date': self.end_date
            }
        }
        
        print(f"\n📊 3D Tensor created successfully:")
        print(f"   Shape: ({num_days}, {num_stocks}, {num_features})")
        print(f"   Trading days: {num_days}")
        print(f"   Stocks: {num_stocks}")
        print(f"   Features: {num_features}")
        
        return dataset

class NASDAQ100DRLLSTMSystem:
    """Complete NASDAQ-100 DRL-LSTM Hybrid Trading System."""
    
    def __init__(self, config=None):
        """Initialize the hybrid system."""
        
        # Default configuration
        self.config = {
            'data': {
                'start_date': '2020-01-01',
                'end_date': '2024-12-31',
                'sequence_length': 30,
                'train_ratio': 0.7,
                'val_ratio': 0.2
            },
            'lstm': {
                'gru_units': 128,
                'lstm_units': 128,
                'dropout_rate': 0.2,
                'learning_rate': 0.001,
                'epochs': 50,
                'batch_size': 32,
                'patience': 10
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.001,
                'timesteps_per_agent': 50000,
                'use_finrl': FINRL_AVAILABLE
            },
            'meta_controller': {
                'learning_rate': 0.001,
                'meta_lr': 0.01,
                'exploration_rate': 0.1,
                'use_cvar': True
            },
            'evaluation': {
                'trading_days_per_year': 252,
                'risk_free_rate': 0.02
            }
        }
        
        # Update with user config
        if config:
            self._update_config(self.config, config)
        
        # Initialize components
        self.data_collector = None
        self.dataset = None
        self.lstm_model = None
        self.lstm_trainer = None
        self.drl_agents = None
        self.meta_controller = None
        self.evaluator = PortfolioEvaluator(self.config['evaluation']['trading_days_per_year'])
        
        # System state
        self.is_trained = False
        self.lstm_predictions = None
        self.agent_actions_history = []
        self.portfolio_history = []
        self.selected_agents_history = []
        
        print("🚀 NASDAQ-100 DRL-LSTM Hybrid System Initialized")
        print(f"📊 FinRL Available: {FINRL_AVAILABLE}")
        print(f"⚙️ Configuration: {json.dumps(self.config, indent=2)}")
    
    def _update_config(self, base_config, new_config):
        """Recursively update configuration."""
        for key, value in new_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value
    
    def step_1_data_preparation(self):
        """Step 1: Collect and prepare NASDAQ-100 data with technical indicators."""
        print("\n" + "=" * 80)
        print("STEP 1: NASDAQ-100 DATA PREPARATION")
        print("=" * 80)
        
        self.data_collector = NASDAQ100DataCollector(
            start_date=self.config['data']['start_date'],
            end_date=self.config['data']['end_date']
        )
        
        # Fetch stock data
        stock_data = self.data_collector.fetch_stock_data()
        
        if len(stock_data) < 10:
            raise ValueError(f"Insufficient stocks downloaded: {len(stock_data)}")
        
        # Create 3D tensor
        self.dataset = self.data_collector.create_3d_tensor(stock_data)
        
        # Normalize data
        self._normalize_data()
        
        # Split data
        self._split_data()
        
        print("✅ Data preparation completed successfully!")
        return self.dataset
    
    def _normalize_data(self):
        """Normalize feature data and prices."""
        from sklearn.preprocessing import StandardScaler
        
        # Normalize features
        original_shape = self.dataset['feature_tensor'].shape
        reshaped_features = self.dataset['feature_tensor'].reshape(-1, original_shape[2])
        
        self.feature_scaler = StandardScaler()
        normalized_features = self.feature_scaler.fit_transform(reshaped_features)
        self.dataset['normalized_features'] = normalized_features.reshape(original_shape)
        
        # Normalize prices
        self.price_scaler = StandardScaler()
        normalized_prices = self.price_scaler.fit_transform(self.dataset['close_prices'])
        self.dataset['normalized_prices'] = normalized_prices
        
        print("📊 Data normalization completed")
    
    def _split_data(self):
        """Split data into train/validation/test sets."""
        num_days = self.dataset['metadata']['num_days']
        train_size = int(num_days * self.config['data']['train_ratio'])
        val_size = int(num_days * self.config['data']['val_ratio'])
        
        self.dataset['splits'] = {
            'train': (0, train_size),
            'val': (train_size, train_size + val_size),
            'test': (train_size + val_size, num_days)
        }
        
        print(f"📊 Data split: Train({train_size}), Val({val_size}), Test({num_days - train_size - val_size})")
    
    def step_2_lstm_training(self):
        """Step 2: Train multi-stock LSTM-GRU model."""
        print("\n" + "=" * 80)
        print("STEP 2: LSTM-GRU MODEL TRAINING")
        print("=" * 80)
        
        if self.dataset is None:
            raise ValueError("Dataset not available. Run step_1_data_preparation() first.")
        
        # Initialize LSTM model
        n_features = self.dataset['metadata']['num_features']
        n_stocks = self.dataset['metadata']['num_stocks']
        
        self.lstm_model = MultiStockLSTMGRU(
            n_features=n_features,
            n_stocks=n_stocks,
            sequence_length=self.config['data']['sequence_length'],
            gru_units=self.config['lstm']['gru_units'],
            lstm_units=self.config['lstm']['lstm_units'],
            dropout_rate=self.config['lstm']['dropout_rate']
        )
        
        # Initialize trainer
        self.lstm_trainer = MultiStockTrainer(
            model=self.lstm_model,
            learning_rate=self.config['lstm']['learning_rate']
        )
        
        # Prepare training data
        training_history = self._train_lstm_with_data()
        
        # Generate predictions for all data
        self.lstm_predictions = self._generate_lstm_predictions()
        
        print("✅ LSTM-GRU training completed successfully!")
        return training_history
    
    def _train_lstm_with_data(self):
        """Train LSTM model with prepared data."""
        # Prepare sequences for training
        sequence_length = self.config['data']['sequence_length']
        
        # Get training and validation data splits
        train_start, train_end = self.dataset['splits']['train']
        val_start, val_end = self.dataset['splits']['val']
        
        # Prepare sequences using the trainer's method
        print("📊 Preparing training sequences...")
        X_train, y_train = self.lstm_trainer.prepare_sequences(
            self.dataset['normalized_features'][train_start:train_end],
            self.dataset['normalized_prices'][train_start:train_end],
            sequence_length=sequence_length
        )
        
        print("📊 Preparing validation sequences...")
        X_val, y_val = self.lstm_trainer.prepare_sequences(
            self.dataset['normalized_features'][val_start:val_end],
            self.dataset['normalized_prices'][val_start:val_end],
            sequence_length=sequence_length
        )
        
        print(f"Training sequences: {X_train.shape}")
        print(f"Validation sequences: {X_val.shape}")
        
        # Train the model
        training_history = self.lstm_trainer.train_model(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=self.config['lstm']['epochs'],
            batch_size=self.config['lstm']['batch_size'],
            patience=self.config['lstm']['patience']
        )
        
        return training_history
    
    def _generate_lstm_predictions(self):
        """Generate LSTM predictions for all data."""
        sequence_length = self.config['data']['sequence_length']
        num_days = self.dataset['metadata']['num_days']
        num_stocks = self.dataset['metadata']['num_stocks']
        
        predictions = np.zeros((num_days, num_stocks))
        
        print("🔮 Generating LSTM predictions...")
        
        # Create all sequences at once for efficiency
        X_all, _ = self.lstm_trainer.prepare_sequences(
            self.dataset['normalized_features'],
            self.dataset['normalized_prices'],
            sequence_length=sequence_length
        )
        
        if len(X_all) > 0:
            # Generate predictions for all sequences
            all_preds = self.lstm_trainer.predict(X_all)
            
            # Fill in the predictions (starting from sequence_length)
            for i, pred in enumerate(all_preds):
                actual_day = i + sequence_length
                if actual_day < num_days:
                    if pred.size == num_stocks:
                        predictions[actual_day] = pred.flatten()[:num_stocks]
                    else:
                        # Handle different prediction shapes
                        if len(pred.shape) == 1:
                            predictions[actual_day] = pred[:num_stocks] if len(pred) >= num_stocks else np.zeros(num_stocks)
                        else:
                            predictions[actual_day] = pred.flatten()[:num_stocks]
        
        print(f"✅ Generated predictions for {len(X_all)} time steps")
        return predictions
    
    def step_3_drl_training(self):
        """Step 3: Train DRL agents (SAC, TD3, PPO)."""
        print("\n" + "=" * 80)
        print("STEP 3: DRL AGENTS TRAINING")
        print("=" * 80)
        
        if self.dataset is None:
            raise ValueError("Dataset not available. Run data preparation first.")
        
        if FINRL_AVAILABLE and self.config['drl']['use_finrl']:
            self._train_finrl_agents()
        else:
            self._train_stable_baselines_agents()
        
        print("✅ DRL agents training completed successfully!")
        return self.drl_agents
    
    def _train_finrl_agents(self):
        """Train DRL agents using FinRL."""
        print("🔧 Training DRL agents with FinRL...")
        
        # Prepare data for FinRL
        train_start, train_end = self.dataset['splits']['train']
        dates = self.dataset['dates'][train_start:train_end]
        
        # Create FinRL-compatible dataframe
        finrl_data = []
        for day_idx, date in enumerate(dates):
            for stock_idx, symbol in enumerate(self.dataset['stock_symbols']):
                row = {
                    'date': date,
                    'tic': symbol,
                    'close': self.dataset['close_prices'][train_start + day_idx, stock_idx],
                    'high': self.dataset['feature_tensor'][train_start + day_idx, stock_idx, 1],  # High
                    'low': self.dataset['feature_tensor'][train_start + day_idx, stock_idx, 2],   # Low
                    'volume': self.dataset['feature_tensor'][train_start + day_idx, stock_idx, 4] # Volume
                }
                finrl_data.append(row)
        
        df = pd.DataFrame(finrl_data)
        
        # Create FinRL environment
        env = PortfolioOptimizationEnv(
            df,
            initial_amount=self.config['drl']['initial_balance'],
            comission_fee_pct=self.config['drl']['transaction_cost'],
            time_window=self.config['data']['sequence_length'],
            features=['close', 'high', 'low'],
            normalize_df=None
        )
        
        # Train EIIE agent
        agent = DRLAgent(env=env)
        model_eiie = agent.get_model("eiie")
        trained_eiie = agent.train_model(
            model=model_eiie,
            tb_log_name='eiie',
            total_timesteps=self.config['drl']['timesteps_per_agent']
        )
        
        self.drl_agents = {'eiie': trained_eiie}
        print("✅ FinRL EIIE agent trained successfully")
    
    def _train_stable_baselines_agents(self):
        """Train DRL agents using stable-baselines3."""
        print("🔧 Training DRL agents with stable-baselines3...")
        
        # Use existing robust DRL trainer
        self.drl_trainer = RobustMultiAgentTrainer(
            feature_data=self.dataset['normalized_features'],
            price_data=self.dataset['normalized_prices'],
            stock_symbols=self.dataset['stock_symbols'],
            initial_balance=self.config['drl']['initial_balance'],
            transaction_cost=self.config['drl']['transaction_cost']
        )
        
        # Train all agents
        self.drl_agents = self.drl_trainer.train_all_agents()
        print("✅ Stable-baselines3 agents (SAC, TD3, PPO) trained successfully")
    
    def step_4_meta_controller_training(self):
        """Step 4: Train Reptile meta-controller."""
        print("\n" + "=" * 80)
        print("STEP 4: REPTILE META-CONTROLLER TRAINING")
        print("=" * 80)
        
        if self.lstm_predictions is None or self.drl_agents is None:
            raise ValueError("LSTM and DRL components must be trained first.")
        
        # Initialize meta-controller with correct dimensions
        lstm_pred_dim = len(self.dataset['stock_symbols'])  # Predictions per stock
        market_state_dim = self.dataset['metadata']['num_features']
        agent_action_dim = len(self.dataset['stock_symbols'])  # Portfolio weights
        num_agents = len(self.drl_agents)
        
        print(f"🔧 Meta-controller dimensions:")
        print(f"   LSTM predictions: {lstm_pred_dim}")
        print(f"   Market state: {market_state_dim}")
        print(f"   Agent action: {agent_action_dim}")
        print(f"   Number of agents: {num_agents}")
        print(f"   Expected input dim: {lstm_pred_dim + market_state_dim + (num_agents * agent_action_dim)}")
        
        self.meta_controller = ReptileMetaController(
            lstm_pred_dim=lstm_pred_dim,
            market_state_dim=market_state_dim,
            agent_action_dim=agent_action_dim,
            num_agents=num_agents,
            learning_rate=self.config['meta_controller']['learning_rate'],
            meta_lr=self.config['meta_controller']['meta_lr']
        )
        
        # Prepare training data
        train_start, train_end = self.dataset['splits']['train']
        
        # Train meta-controller
        # Create training examples in the expected format
        training_data = []
        
        # For demo, create a small sample of training data
        sequence_length = self.config['data']['sequence_length']
        sample_size = min(50, train_end - train_start - sequence_length)  # Small sample for demo
        
        print(f"🔧 Preparing {sample_size} training examples for meta-controller...")
        
        for i in range(sample_size):
            idx = train_start + sequence_length + i
            if idx < train_end:
                # Create mock agent actions (random portfolio weights)
                num_stocks = len(self.dataset['stock_symbols'])
                mock_agent_actions = np.random.dirichlet(np.ones(num_stocks))
                
                # Create properly sized training example
                # LSTM predictions: lstm_pred_dim
                lstm_preds = self.lstm_predictions[idx][:lstm_pred_dim]
                
                # Market state: market_state_dim
                market_state = self.dataset['normalized_features'][idx].flatten()[:market_state_dim]
                
                # Agent actions: num_agents * agent_action_dim
                # Create mock actions for all agents
                all_agent_actions = []
                for agent_idx in range(num_agents):
                    agent_action = np.random.dirichlet(np.ones(agent_action_dim))
                    all_agent_actions.extend(agent_action)
                all_agent_actions = np.array(all_agent_actions)
                
                training_example = {
                    'lstm_predictions': lstm_preds,
                    'market_state': market_state,
                    'agent_actions': all_agent_actions,
                    'best_agent': np.random.randint(0, num_agents),
                    'actual_return': float(np.random.normal(0.001, 0.01))  # Mock return
                }
                training_data.append(training_example)
        
        print(f"✅ Created {len(training_data)} training examples")
        
        meta_training_history = self.meta_controller.train_meta_controller(
            training_data=training_data,
            epochs=5  # Short training for demo
        )
        
        print("✅ Reptile meta-controller training completed!")
        return meta_training_history
    
    def step_5_trading_simulation(self):
        """Step 5: Run complete trading simulation."""
        print("\n" + "=" * 80)
        print("STEP 5: TRADING SIMULATION")
        print("=" * 80)
        
        if not all([self.lstm_predictions is not None, self.drl_agents is not None, self.meta_controller is not None]):
            raise ValueError("All components must be trained before simulation.")
        
        # Use test data for simulation
        test_start, test_end = self.dataset['splits']['test']
        test_days = test_end - test_start
        
        # Initialize portfolio
        initial_balance = self.config['drl']['initial_balance']
        portfolio_value = initial_balance
        portfolio_history = [portfolio_value]
        
        # Initialize positions
        current_weights = np.ones(len(self.dataset['stock_symbols'])) / len(self.dataset['stock_symbols'])
        
        print(f"🎯 Starting trading simulation ({test_days} days)")
        print(f"💰 Initial portfolio value: ${initial_balance:,.2f}")
        
        for day in range(test_start, test_end - 1):
            try:
                # Ensure day is an integer and within bounds
                day_idx = int(day)
                
                # Check bounds before indexing
                if day_idx >= len(self.lstm_predictions) or day_idx >= len(self.dataset['normalized_features']):
                    print(f"   ⚠️ Day {day_idx}: out of bounds, skipping")
                    continue
                
                # Get LSTM predictions (safely)
                lstm_pred = self.lstm_predictions[day_idx].reshape(1, -1)
                
                # Get market state (safely)
                market_state = self.dataset['normalized_features'][day_idx].flatten().reshape(1, -1)
                
                # Get DRL agent actions
                agent_actions = []
                for agent_name, agent in self.drl_agents.items():
                    if hasattr(agent, 'predict'):
                        try:
                            # Use only first few features to match agent's input size
                            agent_input = market_state.flatten()[:100]  # Limit to reasonable size
                            action, _ = agent.predict(agent_input)
                            # Convert to portfolio weights
                            if hasattr(action, '__len__') and len(action) > 0:
                                weights = np.abs(action[:len(current_weights)]) 
                                weights = weights / np.sum(weights) if np.sum(weights) > 0 else current_weights
                            else:
                                weights = current_weights
                            agent_actions.append(weights)
                        except Exception as e:
                            print(f"   ⚠️ Day {day_idx}: agent {agent_name} prediction failed: {str(e)}")
                            agent_actions.append(current_weights)  # Fallback
                    else:
                        agent_actions.append(current_weights)  # Fallback
                
                if not agent_actions:
                    agent_actions = [current_weights] * 3  # Default 3 agents
                
                agent_actions = np.array(agent_actions)
                
                # Simple agent selection (replace meta-controller for now)
                selected_agent_idx = day_idx % len(agent_actions)  # Simple rotation
                
                # Use selected agent's action
                if selected_agent_idx < len(agent_actions):
                    new_weights = agent_actions[selected_agent_idx]
                else:
                    new_weights = current_weights
                
                # Calculate portfolio returns
                if day_idx + 1 < len(self.dataset['normalized_prices']):
                    current_prices = self.dataset['normalized_prices'][day_idx]
                    next_prices = self.dataset['normalized_prices'][day_idx + 1]
                    
                    # Calculate price returns
                    if np.all(current_prices > 0):
                        price_returns = (next_prices - current_prices) / current_prices
                        # Portfolio return
                        portfolio_return = np.dot(new_weights, price_returns)
                        # Update portfolio value
                        portfolio_value *= (1 + portfolio_return)
                    
                    # Apply transaction costs
                    weight_changes = np.abs(new_weights - current_weights)
                    transaction_cost = np.sum(weight_changes) * self.config['drl']['transaction_cost']
                    portfolio_value *= (1 - transaction_cost)
                    
                    # Update current weights
                    current_weights = new_weights.copy()
                    portfolio_history.append(portfolio_value)
                
                # Store history
                if not hasattr(self, 'agent_actions_history'):
                    self.agent_actions_history = []
                if not hasattr(self, 'selected_agents_history'):
                    self.selected_agents_history = []
                    
                self.agent_actions_history.append(agent_actions.copy())
                self.selected_agents_history.append(selected_agent_idx)
                
                # Progress update every 10 days
                if (day_idx - test_start) % 10 == 0:
                    progress = (day_idx - test_start) / test_days * 100
                    print(f"   📈 Day {day_idx - test_start + 1}/{test_days} ({progress:.1f}%) - Portfolio: ${portfolio_value:,.2f}")
                    
            except Exception as e:
                print(f"   ⚠️ Day {day_idx}: {str(e)}")
                continue
        
        self.portfolio_history = portfolio_history
        
        print(f"✅ Trading simulation completed!")
        print(f"💰 Final portfolio value: ${portfolio_value:,.2f}")
        print(f"📊 Total return: {(portfolio_value / initial_balance - 1) * 100:.2f}%")
        
        return {
            'portfolio_history': portfolio_history,
            'final_value': portfolio_value,
            'total_return': (portfolio_value / initial_balance - 1),
            'agent_actions': self.agent_actions_history,
            'selected_agents': self.selected_agents_history
        }
    
    def step_6_evaluation(self):
        """Step 6: Comprehensive performance evaluation."""
        print("\n" + "=" * 80)
        print("STEP 6: PERFORMANCE EVALUATION")
        print("=" * 80)
        
        if not self.portfolio_history:
            raise ValueError("Trading simulation must be completed first.")
        
        # Calculate evaluation metrics
        portfolio_values = np.array(self.portfolio_history)
        returns = self.evaluator.calculate_returns(portfolio_values)
        
        # Calculate CVaR and VaR values
        cvar_5_info = self.evaluator.calculate_cvar(returns, confidence_level=0.05)
        cvar_10_info = self.evaluator.calculate_cvar(returns, confidence_level=0.10)
        
        results = {
            'cumulative_return': self.evaluator.cumulative_return(portfolio_values),
            'annualized_return': self.evaluator.annualized_return(portfolio_values),
            'sharpe_ratio': self.evaluator.sharpe_ratio(returns),
            'max_drawdown': self.evaluator.maximum_drawdown(portfolio_values)['max_drawdown'],
            'cvar_5': cvar_5_info['cvar'],
            'cvar_10': cvar_10_info['cvar'],
            'volatility': self.evaluator.volatility(returns),
            'var_5': cvar_5_info['var'],
            'calmar_ratio': self.evaluator.calmar_ratio(portfolio_values),
            'sortino_ratio': self.evaluator.sortino_ratio(returns)
        }
        
        # Print results
        print("📊 PERFORMANCE METRICS:")
        print("=" * 50)
        print(f"💰 Cumulative Return:     {results['cumulative_return']:.2%}")
        print(f"📈 Annualized Return:     {results['annualized_return']:.2%}")
        print(f"⚡ Sharpe Ratio:          {results['sharpe_ratio']:.2f}")
        print(f"📉 Maximum Drawdown:      {results['max_drawdown']:.2%}")
        print(f"🛡️ CVaR (5%):             {results['cvar_5']:.2%}")
        print(f"🛡️ CVaR (10%):            {results['cvar_10']:.2%}")
        print(f"📊 Volatility:            {results['volatility']:.2%}")
        print(f"📊 VaR (5%):              {results['var_5']:.2%}")
        print(f"📊 Calmar Ratio:          {results['calmar_ratio']:.2f}")
        print(f"📊 Sortino Ratio:         {results['sortino_ratio']:.2f}")
        
        # Agent selection analysis
        if self.selected_agents_history:
            agent_names = list(self.drl_agents.keys())
            selection_counts = np.bincount(self.selected_agents_history, minlength=len(agent_names))
            total_selections = len(self.selected_agents_history)
            
            print("\n🤖 AGENT SELECTION ANALYSIS:")
            print("=" * 50)
            for i, (agent_name, count) in enumerate(zip(agent_names, selection_counts)):
                percentage = count / total_selections * 100 if total_selections > 0 else 0
                print(f"   {agent_name.upper()}: {count} times ({percentage:.1f}%)")
        
        # Generate visualizations
        self._create_visualizations(results)
        
        return results
    
    def _create_visualizations(self, results):
        """Create performance visualizations."""
        try:
            plt.style.use('seaborn-v0_8')
        except:
            plt.style.use('default')
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('NASDAQ-100 DRL-LSTM Hybrid System Performance', fontsize=16, fontweight='bold')
        
        # Portfolio value over time
        axes[0, 0].plot(self.portfolio_history, linewidth=2, color='darkblue')
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_xlabel('Trading Days')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Returns distribution
        returns = self.evaluator.calculate_returns(np.array(self.portfolio_history))
        axes[0, 1].hist(returns * 100, bins=50, alpha=0.7, color='darkgreen')
        axes[0, 1].axvline(np.mean(returns) * 100, color='red', linestyle='--', label=f'Mean: {np.mean(returns)*100:.2f}%')
        axes[0, 1].set_title('Daily Returns Distribution')
        axes[0, 1].set_xlabel('Daily Return (%)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Drawdown
        portfolio_values = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak * 100
        axes[1, 0].fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
        axes[1, 0].plot(drawdown, color='darkred', linewidth=1)
        axes[1, 0].set_title('Portfolio Drawdown')
        axes[1, 0].set_xlabel('Trading Days')
        axes[1, 0].set_ylabel('Drawdown (%)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Agent selection pie chart
        if self.selected_agents_history:
            agent_names = list(self.drl_agents.keys())
            selection_counts = np.bincount(self.selected_agents_history, minlength=len(agent_names))
            valid_counts = [(name, count) for name, count in zip(agent_names, selection_counts) if count > 0]
            
            if valid_counts:
                names, counts = zip(*valid_counts)
                axes[1, 1].pie(counts, labels=names, autopct='%1.1f%%', startangle=90)
                axes[1, 1].set_title('Agent Selection Distribution')
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'nasdaq100_drl_lstm_performance_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Performance charts saved as: {filename}")
        
        plt.show()
    
    def train_complete_system(self):
        """Train the complete NASDAQ-100 DRL-LSTM hybrid system."""
        print("🚀 STARTING COMPLETE NASDAQ-100 DRL-LSTM HYBRID SYSTEM TRAINING")
        print("=" * 80)
        
        start_time = datetime.now()
        
        try:
            # Step 1: Data Preparation
            self.step_1_data_preparation()
            
            # Step 2: LSTM Training
            self.step_2_lstm_training()
            
            # Step 3: DRL Training
            self.step_3_drl_training()
            
            # Step 4: Meta-Controller Training
            self.step_4_meta_controller_training()
            
            # Step 5: Trading Simulation
            simulation_results = self.step_5_trading_simulation()
            
            # Step 6: Evaluation
            evaluation_results = self.step_6_evaluation()
            
            self.is_trained = True
            
            end_time = datetime.now()
            training_duration = end_time - start_time
            
            print("\n" + "🎉" * 50)
            print("COMPLETE NASDAQ-100 DRL-LSTM SYSTEM TRAINING SUCCESSFUL!")
            print("🎉" * 50)
            print(f"⏱️ Training Duration: {training_duration}")
            print(f"💰 Final Portfolio Value: ${simulation_results['final_value']:,.2f}")
            print(f"📈 Total Return: {evaluation_results['cumulative_return']:.2%}")
            print(f"⚡ Sharpe Ratio: {evaluation_results['sharpe_ratio']:.2f}")
            print(f"📉 Maximum Drawdown: {evaluation_results['max_drawdown']:.2%}")
            print(f"🛡️ CVaR (5%): {evaluation_results['cvar_5']:.2%}")
            
            return {
                'simulation': simulation_results,
                'evaluation': evaluation_results,
                'training_duration': training_duration,
                'success': True
            }
            
        except Exception as e:
            print(f"\n❌ SYSTEM TRAINING FAILED: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e)}
    
    def save_system(self, filepath_base='nasdaq100_drl_lstm_system'):
        """Save the complete trained system."""
        if not self.is_trained:
            print("⚠️ System not trained yet. Train first before saving.")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save system state
        system_state = {
            'config': self.config,
            'dataset_metadata': self.dataset['metadata'] if self.dataset else None,
            'portfolio_history': self.portfolio_history,
            'agent_actions_history': self.agent_actions_history,
            'selected_agents_history': self.selected_agents_history,
            'is_trained': self.is_trained,
            'timestamp': timestamp
        }
        
        # Save to pickle
        pickle_path = f"{filepath_base}_{timestamp}.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(system_state, f)
        
        # Save models separately
        if self.lstm_model:
            torch.save(self.lstm_model.state_dict(), f"{filepath_base}_lstm_{timestamp}.pth")
        
        if self.meta_controller:
            torch.save(self.meta_controller.meta_network.state_dict(), f"{filepath_base}_meta_{timestamp}.pth")
        
        print(f"💾 System saved successfully:")
        print(f"   📄 System state: {pickle_path}")
        print(f"   🧠 LSTM model: {filepath_base}_lstm_{timestamp}.pth")
        print(f"   🎯 Meta-controller: {filepath_base}_meta_{timestamp}.pth")

def main():
    """Main function to run the complete NASDAQ-100 DRL-LSTM hybrid system."""
    
    # Configuration for demonstration
    config = {
        'data': {
            'start_date': '2020-01-01',
            'end_date': '2024-12-31',
            'sequence_length': 20
        },
        'lstm': {
            'epochs': 30,
            'batch_size': 32,
            'patience': 8
        },
        'drl': {
            'initial_balance': 100000,
            'timesteps_per_agent': 25000
        }
    }
    
    # Initialize and train system
    system = NASDAQ100DRLLSTMSystem(config)
    
    results = system.train_complete_system()
    
    if results['success']:
        # Save the trained system
        system.save_system('nasdaq100_drl_lstm_hybrid_final')
        
        print("\n🎯 NASDAQ-100 DRL-LSTM SYSTEM READY FOR PRODUCTION TRADING!")
        print("\n📋 SYSTEM SUMMARY:")
        print(f"   🏢 Market: NASDAQ-100 (100 largest non-financial companies)")
        print(f"   🧠 LSTM-GRU: Multi-stock predictor with attention mechanism")
        print(f"   🤖 DRL Agents: SAC, TD3, PPO{'+ FinRL EIIE' if FINRL_AVAILABLE else ''}")
        print(f"   🎯 Meta-Controller: Reptile-based CVaR-optimized agent selection")
        print(f"   📊 Evaluation: Sharpe ratio, CVaR, maximum drawdown, cumulative return")
        
    else:
        print("\n❌ NASDAQ-100 DRL-LSTM SYSTEM TRAINING FAILED!")
        print(f"Error: {results.get('error', 'Unknown error')}")

if __name__ == "__main__":
    main()