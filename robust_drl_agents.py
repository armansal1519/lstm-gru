#!/usr/bin/env python3
"""
Robust DRL Agents with NaN handling and improved stability.
"""

import gym
from gym import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import SAC, TD3, PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.noise import NormalActionNoise
import torch
import warnings
warnings.filterwarnings('ignore')

class RobustTradingEnvironment(gym.Env):
    """
    Robust trading environment with NaN handling and stability improvements.
    """
    
    def __init__(self, feature_data, price_data, stock_symbols, initial_balance=100000, 
                 transaction_cost=0.001, sequence_length=30):
        """Initialize robust trading environment."""
        super(RobustTradingEnvironment, self).__init__()
        
        # Clean and validate input data
        self.feature_data = self._clean_data(feature_data, "features")
        self.price_data = self._clean_data(price_data, "prices")
        self.stock_symbols = stock_symbols
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.sequence_length = sequence_length
        
        self.num_stocks = len(stock_symbols)
        self.num_features = self.feature_data.shape[2]
        self.num_days = self.feature_data.shape[0]
        
        print(f"Robust Trading Environment initialized:")
        print(f"  - Stocks: {self.num_stocks}")
        print(f"  - Features: {self.num_features}")
        print(f"  - Trading days: {self.num_days}")
        print(f"  - Data range: {np.min(self.price_data):.4f} to {np.max(self.price_data):.4f}")
        
        # Action space: portfolio weights for each stock
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_stocks,), dtype=np.float32
        )
        
        # Simplified observation space
        obs_dim = self.num_stocks * 5  # 5 features per stock (simpler)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )
        
        self.reset()
    
    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        if seed is not None:
            np.random.seed(seed)
        return [seed]
    
    def _clean_data(self, data, data_type):
        """Clean data by removing NaN and infinite values."""
        data = np.array(data)
        
        # Check for NaN values
        nan_count = np.sum(np.isnan(data))
        inf_count = np.sum(np.isinf(data))
        
        if nan_count > 0:
            print(f"Warning: Found {nan_count} NaN values in {data_type}, replacing with median")
            data = np.nan_to_num(data, nan=np.nanmedian(data))
        
        if inf_count > 0:
            print(f"Warning: Found {inf_count} infinite values in {data_type}, clipping")
            data = np.nan_to_num(data, posinf=np.nanmax(data[np.isfinite(data)]), 
                                neginf=np.nanmin(data[np.isfinite(data)]))
        
        # Clip extreme values
        if data_type == "prices":
            # For prices, ensure they're positive and reasonable
            data = np.clip(data, 0.01, 100.0)  # Normalized prices should be in [0, 1] range
        else:
            # For features, clip to reasonable range
            data = np.clip(data, -10.0, 10.0)
        
        return data
    
    def reset(self):
        """Reset environment to initial state."""
        self.current_step = max(self.sequence_length, 1)
        self.portfolio_value = self.initial_balance
        self.cash = self.initial_balance
        self.holdings = np.zeros(self.num_stocks)
        self.portfolio_weights = np.ones(self.num_stocks) / self.num_stocks  # Equal weights
        self.portfolio_history = [self.initial_balance]
        self.return_history = [0.0]
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get simplified and robust observation."""
        # Use current step, but ensure it's within bounds
        step = min(self.current_step, self.num_days - 1)
        
        # Get current prices and features for all stocks
        current_prices = self.price_data[step]  # Shape: (num_stocks,)
        
        # Create simplified observation: 5 features per stock
        obs_features = []
        
        for stock_idx in range(self.num_stocks):
            stock_price = current_prices[stock_idx]
            
            # Calculate simple features
            price_feature = stock_price
            weight_feature = self.portfolio_weights[stock_idx]
            
            # Portfolio features
            portfolio_ratio = self.portfolio_value / self.initial_balance
            cash_ratio = self.cash / self.portfolio_value if self.portfolio_value > 0 else 0.0
            
            # Recent return
            recent_return = self.return_history[-1] if self.return_history else 0.0
            
            # Combine features for this stock
            stock_features = [price_feature, weight_feature, portfolio_ratio, cash_ratio, recent_return]
            obs_features.extend(stock_features)
        
        observation = np.array(obs_features, dtype=np.float32)
        
        # Final safety check
        observation = self._sanitize_observation(observation)
        
        return observation
    
    def _sanitize_observation(self, obs):
        """Ensure observation is clean and within bounds."""
        # Replace any remaining NaN or inf values
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Clip to observation space bounds
        obs = np.clip(obs, self.observation_space.low, self.observation_space.high)
        
        return obs
    
    def step(self, action):
        """Execute trading step with robust error handling."""
        try:
            # Sanitize action
            action = np.array(action, dtype=np.float32)
            action = np.nan_to_num(action, nan=0.0)
            action = np.clip(action, 0.0, 1.0)
            
            # Normalize action to ensure sum = 1
            action_sum = np.sum(action)
            if action_sum > 0:
                action = action / action_sum
            else:
                action = np.ones(self.num_stocks) / self.num_stocks
            
            # Get current prices
            step = min(self.current_step, self.num_days - 1)
            current_prices = self.price_data[step]
            
            # Calculate target values
            target_values = action * self.portfolio_value
            
            # Update holdings (with safety checks)
            safe_prices = np.maximum(current_prices, 1e-6)  # Avoid division by zero
            new_holdings = target_values / safe_prices
            
            # Calculate transaction costs
            current_values = self.holdings * current_prices
            trades = target_values - current_values
            transaction_costs = np.sum(np.abs(trades)) * self.transaction_cost
            
            # Update state
            self.holdings = new_holdings
            self.portfolio_weights = action.copy()
            self.cash = self.portfolio_value - np.sum(target_values) - transaction_costs
            
            # Move to next step
            self.current_step += 1
            
            # Calculate new portfolio value
            if self.current_step < self.num_days:
                next_step = min(self.current_step, self.num_days - 1)
                next_prices = self.price_data[next_step]
                new_portfolio_value = max(0.0, self.cash + np.sum(self.holdings * next_prices))
            else:
                new_portfolio_value = max(0.0, self.cash + np.sum(self.holdings * current_prices))
            
            # Calculate return
            if self.portfolio_value > 0:
                daily_return = (new_portfolio_value - self.portfolio_value) / self.portfolio_value
            else:
                daily_return = 0.0
            
            # Update state
            self.portfolio_value = new_portfolio_value
            self.portfolio_history.append(self.portfolio_value)
            self.return_history.append(daily_return)
            
            # Calculate reward
            reward = self._calculate_reward(daily_return)
            
            # Check if done
            done = (self.current_step >= self.num_days - 1) or (self.portfolio_value <= 0.1 * self.initial_balance)
            
            # Get next observation
            next_obs = self._get_observation()
            
            info = {
                'portfolio_value': self.portfolio_value,
                'daily_return': daily_return,
                'step': self.current_step
            }
            
            return next_obs, reward, done, info
            
        except Exception as e:
            print(f"Error in step function: {e}")
            # Return safe defaults
            obs = self._get_observation()
            return obs, 0.0, True, {'error': str(e)}
    
    def _calculate_reward(self, daily_return):
        """Calculate robust reward."""
        # Simple reward based on return
        reward = daily_return
        
        # Add small penalty for extreme portfolio values
        if self.portfolio_value < 0.5 * self.initial_balance:
            reward -= 0.01
        
        # Clip reward to reasonable range
        reward = np.clip(reward, -0.1, 0.1)
        
        return float(reward)

class RobustMultiAgentTrainer:
    """Robust trainer for multiple DRL agents."""
    
    def __init__(self, feature_data, price_data, stock_symbols, **env_kwargs):
        """Initialize robust multi-agent trainer."""
        self.feature_data = feature_data
        self.price_data = price_data
        self.stock_symbols = stock_symbols
        self.env_kwargs = env_kwargs
        
        # Create robust training environment
        self.train_env = RobustTradingEnvironment(
            feature_data, price_data, stock_symbols, **env_kwargs
        )
        
        # Test environment
        print("Testing environment...")
        obs = self.train_env.reset()
        print(f"✓ Environment reset successful, observation shape: {obs.shape}")
        
        test_action = np.ones(len(stock_symbols)) / len(stock_symbols)
        obs, reward, done, info = self.train_env.step(test_action)
        print(f"✓ Environment step successful, reward: {reward}")
        
        # Initialize agents with simpler configurations
        self.agents = {
            'SAC': self._create_sac_agent(),
            'TD3': self._create_td3_agent(),
            'PPO': self._create_ppo_agent()
        }
        
        self.training_results = {}
    
    def _create_sac_agent(self):
        """Create SAC agent with robust configuration."""
        env = DummyVecEnv([lambda: self.train_env])
        
        return SAC(
            'MlpPolicy',
            env,
            learning_rate=0.0003,
            buffer_size=10000,  # Smaller buffer
            batch_size=64,
            tau=0.005,
            gamma=0.99,
            ent_coef=0.1,  # Fixed entropy coefficient
            verbose=1,
            seed=42
        )
    
    def _create_td3_agent(self):
        """Create TD3 agent with robust configuration."""
        env = DummyVecEnv([lambda: self.train_env])
        
        action_noise = NormalActionNoise(
            mean=np.zeros(len(self.stock_symbols)),
            sigma=0.05 * np.ones(len(self.stock_symbols))  # Smaller noise
        )
        
        return TD3(
            'MlpPolicy',
            env,
            learning_rate=0.0003,
            buffer_size=10000,
            batch_size=64,
            tau=0.005,
            gamma=0.99,
            action_noise=action_noise,
            verbose=1,
            seed=42
        )
    
    def _create_ppo_agent(self):
        """Create PPO agent with robust configuration."""
        env = DummyVecEnv([lambda: self.train_env])
        
        return PPO(
            'MlpPolicy',
            env,
            learning_rate=0.0003,
            n_steps=256,  # Smaller steps
            batch_size=32,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            seed=42
        )
    
    def train_all_agents(self, timesteps_per_agent=5000):
        """Train all agents with robust error handling."""
        print("=" * 60)
        print("Training Robust DRL Agents")
        print("=" * 60)
        
        for agent_name, agent in self.agents.items():
            print(f"\n🤖 Training {agent_name} agent...")
            
            try:
                # Reset environment
                self.train_env.reset()
                
                # Train agent
                agent.learn(total_timesteps=timesteps_per_agent)
                
                print(f"✅ {agent_name} training completed successfully!")
                self.training_results[agent_name] = {'status': 'success'}
                
            except Exception as e:
                print(f"❌ {agent_name} training failed: {str(e)}")
                self.training_results[agent_name] = {'status': 'failed', 'error': str(e)}
        
        print(f"\n🏁 Training Summary:")
        for agent_name, result in self.training_results.items():
            status = result['status']
            print(f"  {agent_name}: {status}")
        
        return self.training_results
    
    def save_all_agents(self, base_path='models'):
        """Save all trained agents."""
        import os
        os.makedirs(base_path, exist_ok=True)
        
        saved_agents = []
        for agent_name, agent in self.agents.items():
            try:
                filepath = f"{base_path}/{agent_name.lower()}_trading_agent"
                agent.save(filepath)
                saved_agents.append(agent_name)
                print(f"✅ Saved {agent_name} to {filepath}")
            except Exception as e:
                print(f"❌ Failed to save {agent_name}: {str(e)}")
        
        print(f"💾 Saved {len(saved_agents)} agents: {saved_agents}")
        return saved_agents

if __name__ == "__main__":
    print("Robust DRL Agents Implementation")
    print("Enhanced with NaN handling and stability improvements")