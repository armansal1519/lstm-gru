#!/usr/bin/env python3
"""
Deep Reinforcement Learning Agents for Stock Trading
Implements SAC, TD3, and PPO agents using stable-baselines3.
"""

import gym
from gym import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import SAC, TD3, PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class TradingEnvironment(gym.Env):
    """
    Custom trading environment for DRL agents.
    State: [normalized_features, portfolio_state, market_state]
    Action: [stock_weights] - portfolio allocation weights
    """
    
    def __init__(self, feature_data, price_data, stock_symbols, initial_balance=100000, 
                 transaction_cost=0.001, sequence_length=30):
        """
        Initialize trading environment.
        
        Args:
            feature_data (np.array): Normalized features (days × stocks × features)
            price_data (np.array): Normalized prices (days × stocks)
            stock_symbols (list): List of stock symbols
            initial_balance (float): Initial portfolio balance
            transaction_cost (float): Transaction cost rate
            sequence_length (int): Lookback window for features
        """
        super(TradingEnvironment, self).__init__()
        
        self.feature_data = feature_data
        self.price_data = price_data
        self.stock_symbols = stock_symbols
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.sequence_length = sequence_length
        
        self.num_stocks = len(stock_symbols)
        self.num_features = feature_data.shape[2]
        self.num_days = feature_data.shape[0]
        
        # Action space: portfolio weights for each stock (continuous)
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_stocks,), dtype=np.float32
        )
        
        # Observation space: [features_sequence, portfolio_state, market_state]
        # Features: sequence_length × stocks × features
        # Portfolio: [current_weights, cash_ratio, portfolio_value, daily_return]
        # Market: [market_return, volatility, momentum]
        obs_dim = (self.sequence_length * self.num_stocks * self.num_features + 
                  self.num_stocks + 1 + 1 + 1 + 3)  # portfolio + market states
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # Initialize state
        self.reset()
    
    def reset(self):
        """Reset environment to initial state."""
        self.current_step = self.sequence_length
        self.portfolio_value = self.initial_balance
        self.cash = self.initial_balance
        self.holdings = np.zeros(self.num_stocks)  # Number of shares
        self.portfolio_weights = np.zeros(self.num_stocks)  # Portfolio weights
        self.portfolio_history = [self.initial_balance]
        self.return_history = [0.0]
        
        return self._get_observation()
    
    def _get_observation(self):
        """
        Get current observation state.
        
        Returns:
            np.array: Current observation
        """
        if self.current_step < self.sequence_length:
            # Pad with zeros if not enough history
            feature_sequence = np.zeros((self.sequence_length, self.num_stocks, self.num_features))
            available_steps = self.current_step
            if available_steps > 0:
                feature_sequence[-available_steps:] = self.feature_data[:available_steps]
        else:
            # Get sequence of features
            start_idx = self.current_step - self.sequence_length
            feature_sequence = self.feature_data[start_idx:self.current_step]
        
        # Flatten feature sequence
        features_flat = feature_sequence.flatten()
        
        # Portfolio state
        portfolio_state = np.concatenate([
            self.portfolio_weights,  # Current weights
            [self.cash / self.portfolio_value],  # Cash ratio
            [self.portfolio_value / self.initial_balance],  # Normalized portfolio value
            [self.return_history[-1]]  # Last return
        ])
        
        # Market state (simple momentum and volatility indicators)
        if len(self.return_history) >= 5:
            recent_returns = np.array(self.return_history[-5:])
            market_return = np.mean(recent_returns)
            market_volatility = np.std(recent_returns)
            market_momentum = recent_returns[-1] - recent_returns[0]
        else:
            market_return = 0.0
            market_volatility = 0.0
            market_momentum = 0.0
        
        market_state = np.array([market_return, market_volatility, market_momentum])
        
        # Combine all states
        observation = np.concatenate([features_flat, portfolio_state, market_state])
        
        return observation.astype(np.float32)
    
    def step(self, action):
        """
        Execute one trading step.
        
        Args:
            action (np.array): Portfolio weights for each stock
            
        Returns:
            tuple: (observation, reward, done, info)
        """
        # Normalize action to ensure sum = 1
        action = np.clip(action, 0, 1)
        if np.sum(action) > 0:
            action = action / np.sum(action)
        
        # Calculate target portfolio value for each stock
        target_values = action * self.portfolio_value
        
        # Get current prices (denormalized)
        current_prices = self.price_data[self.current_step]
        
        # Calculate required trades
        current_values = self.holdings * current_prices
        trades = target_values - current_values
        
        # Calculate transaction costs
        transaction_costs = np.sum(np.abs(trades)) * self.transaction_cost
        
        # Update holdings
        new_holdings = target_values / (current_prices + 1e-8)  # Avoid division by zero
        self.holdings = new_holdings
        
        # Update cash (account for transaction costs)
        self.cash = self.portfolio_value - np.sum(target_values) - transaction_costs
        
        # Move to next step
        self.current_step += 1
        
        # Calculate new portfolio value
        if self.current_step < self.num_days:
            next_prices = self.price_data[self.current_step]
            new_portfolio_value = self.cash + np.sum(self.holdings * next_prices)
        else:
            new_portfolio_value = self.cash + np.sum(self.holdings * current_prices)
        
        # Calculate return
        daily_return = (new_portfolio_value - self.portfolio_value) / self.portfolio_value
        self.portfolio_value = new_portfolio_value
        self.portfolio_weights = action.copy()
        
        # Update history
        self.portfolio_history.append(self.portfolio_value)
        self.return_history.append(daily_return)
        
        # Calculate reward (risk-adjusted return)
        reward = self._calculate_reward(daily_return)
        
        # Check if episode is done
        done = (self.current_step >= self.num_days - 1) or (self.portfolio_value <= 0)
        
        # Info dictionary
        info = {
            'portfolio_value': self.portfolio_value,
            'daily_return': daily_return,
            'transaction_costs': transaction_costs,
            'weights': action.copy()
        }
        
        return self._get_observation(), reward, done, info
    
    def _calculate_reward(self, daily_return):
        """
        Calculate reward based on risk-adjusted return.
        
        Args:
            daily_return (float): Daily portfolio return
            
        Returns:
            float: Calculated reward
        """
        # Base reward: daily return
        reward = daily_return
        
        # Risk adjustment using recent volatility
        if len(self.return_history) >= 10:
            recent_returns = np.array(self.return_history[-10:])
            volatility = np.std(recent_returns)
            
            # Sharpe-like adjustment
            if volatility > 0:
                reward = daily_return / (volatility + 1e-8)
        
        # Penalty for large drawdowns
        if len(self.portfolio_history) >= 2:
            current_dd = self._calculate_current_drawdown()
            if current_dd > 0.1:  # 10% drawdown threshold
                reward -= current_dd * 0.5
        
        return reward
    
    def _calculate_current_drawdown(self):
        """Calculate current drawdown from peak."""
        peak = max(self.portfolio_history)
        current = self.portfolio_history[-1]
        return (peak - current) / peak if peak > 0 else 0.0
    
    def get_portfolio_metrics(self):
        """
        Calculate portfolio performance metrics.
        
        Returns:
            dict: Portfolio metrics
        """
        if len(self.portfolio_history) < 2:
            return {}
        
        returns = np.array(self.return_history[1:])  # Skip first zero
        portfolio_values = np.array(self.portfolio_history)
        
        # Total return
        total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
        
        # Sharpe ratio (assuming 252 trading days)
        if len(returns) > 1:
            sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        max_drawdown = np.max(drawdown)
        
        # CVaR (Conditional Value at Risk) at 5% level
        sorted_returns = np.sort(returns)
        cvar_index = int(0.05 * len(sorted_returns))
        cvar = np.mean(sorted_returns[:cvar_index]) if cvar_index > 0 else 0.0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'cvar': cvar,
            'final_value': portfolio_values[-1],
            'num_trades': len(returns)
        }

class DRLAgent:
    """Base class for DRL agents."""
    
    def __init__(self, agent_type='SAC', env=None, **kwargs):
        """
        Initialize DRL agent.
        
        Args:
            agent_type (str): Type of agent ('SAC', 'TD3', 'PPO')
            env: Trading environment
            **kwargs: Additional arguments for the agent
        """
        self.agent_type = agent_type
        self.env = env
        self.model = None
        self.training_history = []
        
        # Default hyperparameters
        self.default_params = {
            'SAC': {
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'batch_size': 256,
                'tau': 0.005,
                'gamma': 0.99,
                'ent_coef': 'auto'
            },
            'TD3': {
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'batch_size': 256,
                'tau': 0.005,
                'gamma': 0.99,
                'policy_delay': 2
            },
            'PPO': {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2
            }
        }
        
        # Merge with user parameters
        self.params = self.default_params[agent_type].copy()
        self.params.update(kwargs)
        
        self._initialize_agent()
    
    def _initialize_agent(self):
        """Initialize the specific agent."""
        if self.env is None:
            raise ValueError("Environment must be provided")
        
        # Wrap environment
        vec_env = DummyVecEnv([lambda: self.env])
        
        if self.agent_type == 'SAC':
            self.model = SAC(
                'MlpPolicy',
                vec_env,
                learning_rate=self.params['learning_rate'],
                buffer_size=self.params['buffer_size'],
                batch_size=self.params['batch_size'],
                tau=self.params['tau'],
                gamma=self.params['gamma'],
                ent_coef=self.params['ent_coef'],
                verbose=1
            )
        
        elif self.agent_type == 'TD3':
            # Action noise for TD3
            action_noise = NormalActionNoise(
                mean=np.zeros(self.env.action_space.shape[0]),
                sigma=0.1 * np.ones(self.env.action_space.shape[0])
            )
            
            self.model = TD3(
                'MlpPolicy',
                vec_env,
                learning_rate=self.params['learning_rate'],
                buffer_size=self.params['buffer_size'],
                batch_size=self.params['batch_size'],
                tau=self.params['tau'],
                gamma=self.params['gamma'],
                policy_delay=self.params['policy_delay'],
                action_noise=action_noise,
                verbose=1
            )
        
        elif self.agent_type == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                vec_env,
                learning_rate=self.params['learning_rate'],
                n_steps=self.params['n_steps'],
                batch_size=self.params['batch_size'],
                gamma=self.params['gamma'],
                gae_lambda=self.params['gae_lambda'],
                clip_range=self.params['clip_range'],
                verbose=1
            )
        
        else:
            raise ValueError(f"Unknown agent type: {self.agent_type}")
    
    def train(self, total_timesteps=100000, callback=None):
        """
        Train the agent.
        
        Args:
            total_timesteps (int): Total training timesteps
            callback: Training callback
        """
        print(f"Training {self.agent_type} agent for {total_timesteps} timesteps...")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback
        )
        
        print(f"{self.agent_type} training completed!")
    
    def predict(self, observation, deterministic=True):
        """
        Make prediction/action.
        
        Args:
            observation: Current observation
            deterministic (bool): Whether to use deterministic policy
            
        Returns:
            tuple: (action, _)
        """
        return self.model.predict(observation, deterministic=deterministic)
    
    def save(self, filepath):
        """Save the trained model."""
        self.model.save(filepath)
        print(f"{self.agent_type} model saved to {filepath}")
    
    def load(self, filepath):
        """Load a trained model."""
        if self.agent_type == 'SAC':
            self.model = SAC.load(filepath)
        elif self.agent_type == 'TD3':
            self.model = TD3.load(filepath)
        elif self.agent_type == 'PPO':
            self.model = PPO.load(filepath)
        
        print(f"{self.agent_type} model loaded from {filepath}")

class MultiAgentTrainer:
    """
    Trainer for multiple DRL agents.
    """
    
    def __init__(self, feature_data, price_data, stock_symbols, **env_kwargs):
        """
        Initialize multi-agent trainer.
        
        Args:
            feature_data (np.array): Feature tensor
            price_data (np.array): Price data
            stock_symbols (list): Stock symbols
            **env_kwargs: Environment parameters
        """
        self.feature_data = feature_data
        self.price_data = price_data
        self.stock_symbols = stock_symbols
        self.env_kwargs = env_kwargs
        
        # Create training environment
        self.train_env = TradingEnvironment(
            feature_data, price_data, stock_symbols, **env_kwargs
        )
        
        # Initialize agents
        self.agents = {
            'SAC': DRLAgent('SAC', self.train_env),
            'TD3': DRLAgent('TD3', self.train_env),
            'PPO': DRLAgent('PPO', self.train_env)
        }
        
        self.training_results = {}
    
    def train_all_agents(self, timesteps_per_agent=50000):
        """
        Train all agents independently.
        
        Args:
            timesteps_per_agent (int): Training timesteps per agent
        """
        print("=" * 60)
        print("Training Multiple DRL Agents")
        print("=" * 60)
        
        for agent_name, agent in self.agents.items():
            print(f"\nTraining {agent_name} agent...")
            
            # Reset environment for each agent
            self.train_env.reset()
            
            # Train agent
            agent.train(total_timesteps=timesteps_per_agent)
            
            # Evaluate on training data
            metrics = self.evaluate_agent(agent, self.train_env)
            self.training_results[agent_name] = metrics
            
            print(f"{agent_name} training metrics:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
        
        print("\n" + "=" * 60)
        print("All agents training completed!")
        print("=" * 60)
    
    def evaluate_agent(self, agent, env):
        """
        Evaluate agent performance.
        
        Args:
            agent (DRLAgent): Agent to evaluate
            env (TradingEnvironment): Environment
            
        Returns:
            dict: Performance metrics
        """
        obs = env.reset()
        done = False
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
        
        return env.get_portfolio_metrics()
    
    def get_agent_predictions(self, observation):
        """
        Get predictions from all agents.
        
        Args:
            observation: Current observation
            
        Returns:
            dict: Predictions from each agent
        """
        predictions = {}
        
        for agent_name, agent in self.agents.items():
            action, _ = agent.predict(observation, deterministic=True)
            predictions[agent_name] = action
        
        return predictions
    
    def save_all_agents(self, base_path='models'):
        """Save all trained agents."""
        for agent_name, agent in self.agents.items():
            filepath = f"{base_path}/{agent_name.lower()}_trading_agent"
            agent.save(filepath)

if __name__ == "__main__":
    # Example usage
    print("DRL Agents for Stock Trading")
    print("Supports SAC, TD3, and PPO agents")
    
    # This would typically be called from the main system
    # with real data from DRLDataCollector