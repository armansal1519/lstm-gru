#!/usr/bin/env python3
"""
Reptile-Based Meta-Controller for DRL Agent Selection
Dynamically selects the best DRL agent based on LSTM-GRU predictions and CVaR optimization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from collections import deque
import math
import copy
import warnings
warnings.filterwarnings('ignore')

class MetaControllerNetwork(nn.Module):
    """
    Neural network for the meta-controller that selects DRL agents.
    Takes LSTM predictions + market state as input, outputs agent selection probabilities.
    """
    
    def __init__(self, lstm_pred_dim, market_state_dim, agent_action_dim, 
                 num_agents=3, hidden_dims=[128, 64, 32]):
        """
        Initialize meta-controller network.
        
        Args:
            lstm_pred_dim (int): Dimension of LSTM predictions
            market_state_dim (int): Dimension of market state features
            agent_action_dim (int): Dimension of each agent's action
            num_agents (int): Number of DRL agents (SAC, TD3, PPO)
            hidden_dims (list): Hidden layer dimensions
        """
        super(MetaControllerNetwork, self).__init__()
        
        self.num_agents = num_agents
        self.lstm_pred_dim = lstm_pred_dim
        self.market_state_dim = market_state_dim
        self.agent_action_dim = agent_action_dim
        
        # Input dimension: LSTM predictions + market state + agent actions
        input_dim = lstm_pred_dim + market_state_dim + (num_agents * agent_action_dim)
        
        # Feature extraction layers
        self.feature_layers = nn.ModuleList()
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            self.feature_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Agent selection head (outputs selection probabilities)
        self.agent_selector = nn.Linear(prev_dim, num_agents)
        
        # Value estimation head (estimates expected return for CVaR calculation)
        self.value_estimator = nn.Linear(prev_dim, 1)
        
        # Risk estimation head (estimates volatility for CVaR)
        self.risk_estimator = nn.Linear(prev_dim, 1)
        
    def forward(self, lstm_predictions, market_state, agent_actions):
        """
        Forward pass through the meta-controller.
        
        Args:
            lstm_predictions (torch.Tensor): LSTM model predictions
            market_state (torch.Tensor): Current market state
            agent_actions (torch.Tensor): Actions from all DRL agents
            
        Returns:
            dict: Selection probabilities, value estimate, and risk estimate
        """
        # Flatten agent actions
        agent_actions_flat = agent_actions.view(agent_actions.size(0), -1)
        
        # Concatenate all inputs
        combined_input = torch.cat([lstm_predictions, market_state, agent_actions_flat], dim=1)
        
        # Pass through feature layers
        x = combined_input
        for layer in self.feature_layers:
            x = layer(x)
        
        # Get outputs
        agent_logits = self.agent_selector(x)
        agent_probs = F.softmax(agent_logits, dim=1)
        
        value_estimate = self.value_estimator(x)
        risk_estimate = F.softplus(self.risk_estimator(x))  # Ensure positive risk
        
        return {
            'agent_probs': agent_probs,
            'value_estimate': value_estimate,
            'risk_estimate': risk_estimate,
            'agent_logits': agent_logits
        }

class CVaRCalculator:
    """
    Conditional Value at Risk (CVaR) calculator for risk-adjusted decision making.
    """
    
    def __init__(self, confidence_level=0.05, window_size=100):
        """
        Initialize CVaR calculator.
        
        Args:
            confidence_level (float): CVaR confidence level (e.g., 0.05 for 5% CVaR)
            window_size (int): Rolling window size for CVaR calculation
        """
        self.confidence_level = confidence_level
        self.window_size = window_size
        self.return_history = deque(maxlen=window_size)
        
    def update_returns(self, returns):
        """
        Update return history.
        
        Args:
            returns (list or np.array): New returns to add
        """
        if isinstance(returns, (list, np.ndarray)):
            self.return_history.extend(returns)
        else:
            self.return_history.append(returns)
    
    def calculate_cvar(self, returns=None):
        """
        Calculate Conditional Value at Risk.
        
        Args:
            returns (np.array, optional): Returns to calculate CVaR for
            
        Returns:
            float: CVaR value
        """
        if returns is None:
            if len(self.return_history) == 0:
                return 0.0
            returns = np.array(list(self.return_history))
        
        if len(returns) < 10:  # Need sufficient data
            return np.mean(returns) if len(returns) > 0 else 0.0
        
        # Sort returns in ascending order
        sorted_returns = np.sort(returns)
        
        # Calculate VaR (Value at Risk)
        var_index = int(self.confidence_level * len(sorted_returns))
        var = sorted_returns[var_index] if var_index < len(sorted_returns) else sorted_returns[-1]
        
        # Calculate CVaR (expected return of worst cases)
        cvar_returns = sorted_returns[:var_index+1]
        cvar = np.mean(cvar_returns) if len(cvar_returns) > 0 else var
        
        return cvar
    
    def calculate_risk_adjusted_return(self, expected_return, expected_risk):
        """
        Calculate risk-adjusted return using CVaR.
        
        Args:
            expected_return (float): Expected return
            expected_risk (float): Expected risk (volatility)
            
        Returns:
            float: Risk-adjusted return
        """
        # Use CVaR as downside risk adjustment
        cvar = self.calculate_cvar()
        
        # Risk adjustment factor
        risk_adjustment = max(0.1, 1.0 + cvar)  # Minimum adjustment of 0.1
        
        # Combine expected return with risk considerations
        risk_adjusted = expected_return / (1.0 + expected_risk) * risk_adjustment
        
        return risk_adjusted

class ReptileMetaController:
    """
    Reptile-based meta-controller for dynamic DRL agent selection.
    Uses meta-learning to adapt agent selection strategy.
    """
    
    def __init__(self, lstm_pred_dim, market_state_dim, agent_action_dim, 
                 num_agents=3, learning_rate=0.001, meta_lr=0.01, device=None):
        """
        Initialize Reptile meta-controller.
        
        Args:
            lstm_pred_dim (int): Dimension of LSTM predictions
            market_state_dim (int): Dimension of market state
            agent_action_dim (int): Dimension of agent actions
            num_agents (int): Number of DRL agents
            learning_rate (float): Base learning rate
            meta_lr (float): Meta-learning rate for Reptile
            device (str): Computing device
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_agents = num_agents
        self.meta_lr = meta_lr
        
        # Initialize meta-controller network
        self.meta_network = MetaControllerNetwork(
            lstm_pred_dim, market_state_dim, agent_action_dim, num_agents
        ).to(self.device)
        
        # Meta-network for Reptile (copy of main network)
        self.meta_network_copy = copy.deepcopy(self.meta_network)
        
        # Optimizers
        self.optimizer = optim.Adam(self.meta_network.parameters(), lr=learning_rate)
        self.meta_optimizer = optim.SGD(self.meta_network.parameters(), lr=meta_lr)
        
        # CVaR calculator
        self.cvar_calculator = CVaRCalculator()
        
        # Agent performance tracking
        self.agent_performance = {i: deque(maxlen=100) for i in range(num_agents)}
        self.selection_history = deque(maxlen=1000)
        self.return_history = deque(maxlen=1000)
        
        # Reptile meta-learning components
        self.task_networks = []  # Store networks for different tasks/periods
        self.meta_loss_history = []
        
        print(f"Reptile Meta-Controller initialized on device: {self.device}")
        print(f"Network parameters: {sum(p.numel() for p in self.meta_network.parameters()):,}")
    
    def select_agent(self, lstm_predictions, market_state, agent_actions, 
                    use_cvar=True, exploration_rate=0.1):
        """
        Select the best DRL agent based on LSTM predictions and CVaR.
        
        Args:
            lstm_predictions (np.array): Predictions from LSTM model
            market_state (np.array): Current market state
            agent_actions (dict): Actions from all DRL agents
            use_cvar (bool): Whether to use CVaR for selection
            exploration_rate (float): Exploration rate for agent selection
            
        Returns:
            dict: Selected agent info and prediction details
        """
        self.meta_network.eval()
        
        # Convert inputs to tensors
        lstm_pred_tensor = torch.FloatTensor(lstm_predictions).unsqueeze(0).to(self.device)
        market_state_tensor = torch.FloatTensor(market_state).unsqueeze(0).to(self.device)
        
        # Convert agent actions to tensor
        agent_action_list = [agent_actions[f'agent_{i}'] for i in range(self.num_agents)]
        agent_action_tensor = torch.FloatTensor(np.array(agent_action_list)).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Get meta-controller outputs
            outputs = self.meta_network(lstm_pred_tensor, market_state_tensor, agent_action_tensor)
            
            agent_probs = outputs['agent_probs'].cpu().numpy()[0]
            value_estimate = outputs['value_estimate'].cpu().numpy()[0, 0]
            risk_estimate = outputs['risk_estimate'].cpu().numpy()[0, 0]
        
        # Calculate risk-adjusted scores for each agent
        if use_cvar:
            risk_adjusted_scores = []
            
            for i in range(self.num_agents):
                # Get agent's expected performance
                agent_expected_return = value_estimate * agent_probs[i]
                
                # Calculate risk-adjusted return
                risk_adjusted_return = self.cvar_calculator.calculate_risk_adjusted_return(
                    agent_expected_return, risk_estimate
                )
                
                risk_adjusted_scores.append(risk_adjusted_return)
            
            # Select agent with highest risk-adjusted score
            if np.random.random() < exploration_rate:
                # Exploration: select randomly
                selected_agent = np.random.choice(self.num_agents)
            else:
                # Exploitation: select best agent
                selected_agent = np.argmax(risk_adjusted_scores)
        
        else:
            # Select based on raw probabilities
            if np.random.random() < exploration_rate:
                selected_agent = np.random.choice(self.num_agents)
            else:
                selected_agent = np.argmax(agent_probs)
        
        # Get selected agent's action
        selected_action = agent_actions[f'agent_{selected_agent}']
        
        # Update selection history
        self.selection_history.append(selected_agent)
        
        return {
            'selected_agent': selected_agent,
            'selected_action': selected_action,
            'agent_probs': agent_probs,
            'value_estimate': value_estimate,
            'risk_estimate': risk_estimate,
            'lstm_predictions': lstm_predictions,
            'cvar': self.cvar_calculator.calculate_cvar()
        }
    
    def update_performance(self, selected_agent, actual_return, predicted_return=None):
        """
        Update agent performance tracking.
        
        Args:
            selected_agent (int): Selected agent index
            actual_return (float): Actual portfolio return
            predicted_return (float): Predicted return (optional)
        """
        # Update agent performance
        self.agent_performance[selected_agent].append(actual_return)
        
        # Update return history for CVaR calculation
        self.return_history.append(actual_return)
        self.cvar_calculator.update_returns([actual_return])
    
    def train_meta_controller(self, training_data, epochs=100):
        """
        Train the meta-controller using supervised learning.
        
        Args:
            training_data (list): List of training examples
            epochs (int): Number of training epochs
        """
        self.meta_network.train()
        
        print(f"Training meta-controller for {epochs} epochs...")
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            for batch in training_data:
                lstm_pred = torch.FloatTensor(batch['lstm_predictions']).to(self.device)
                market_state = torch.FloatTensor(batch['market_state']).to(self.device)
                agent_actions = torch.FloatTensor(batch['agent_actions']).to(self.device)
                target_agent = torch.LongTensor([batch['best_agent']]).to(self.device)
                actual_return = torch.FloatTensor([batch['actual_return']]).to(self.device)
                
                # Forward pass
                outputs = self.meta_network(lstm_pred.unsqueeze(0), 
                                          market_state.unsqueeze(0), 
                                          agent_actions.unsqueeze(0))
                
                # Calculate losses
                agent_loss = F.cross_entropy(outputs['agent_logits'], target_agent)
                value_loss = F.mse_loss(outputs['value_estimate'], actual_return.unsqueeze(0))
                
                # Combined loss
                total_loss_batch = agent_loss + value_loss
                
                # Backward pass
                self.optimizer.zero_grad()
                total_loss_batch.backward()
                self.optimizer.step()
                
                total_loss += total_loss_batch.item()
                num_batches += 1
            
            if (epoch + 1) % 20 == 0:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.6f}")
    
    def reptile_meta_update(self, task_networks, num_inner_steps=5):
        """
        Perform Reptile meta-learning update.
        
        Args:
            task_networks (list): List of networks trained on different tasks
            num_inner_steps (int): Number of inner optimization steps
        """
        if len(task_networks) < 2:
            return
        
        print("Performing Reptile meta-update...")
        
        # Store original parameters
        original_params = {name: param.clone() for name, param in self.meta_network.named_parameters()}
        
        # Calculate average of task-specific parameters
        avg_params = {}
        for name, param in self.meta_network.named_parameters():
            avg_params[name] = torch.zeros_like(param)
        
        for task_network in task_networks:
            for name, param in task_network.named_parameters():
                if name in avg_params:
                    avg_params[name] += param
        
        # Average the parameters
        for name in avg_params:
            avg_params[name] /= len(task_networks)
        
        # Reptile update: move towards average of task-specific parameters
        for name, param in self.meta_network.named_parameters():
            if name in avg_params:
                param.data += self.meta_lr * (avg_params[name] - param.data)
        
        print("Reptile meta-update completed")
    
    def adapt_to_new_task(self, task_data, num_steps=10):
        """
        Adapt the meta-controller to a new task (market regime).
        
        Args:
            task_data (list): Training data for the new task
            num_steps (int): Number of adaptation steps
            
        Returns:
            nn.Module: Adapted network for the task
        """
        # Create a copy of the meta-network for task-specific adaptation
        task_network = copy.deepcopy(self.meta_network)
        task_optimizer = optim.Adam(task_network.parameters(), lr=0.001)
        
        task_network.train()
        
        for step in range(num_steps):
            total_loss = 0
            
            for batch in task_data:
                lstm_pred = torch.FloatTensor(batch['lstm_predictions']).to(self.device)
                market_state = torch.FloatTensor(batch['market_state']).to(self.device)
                agent_actions = torch.FloatTensor(batch['agent_actions']).to(self.device)
                target_agent = torch.LongTensor([batch['best_agent']]).to(self.device)
                actual_return = torch.FloatTensor([batch['actual_return']]).to(self.device)
                
                outputs = task_network(lstm_pred.unsqueeze(0), 
                                     market_state.unsqueeze(0), 
                                     agent_actions.unsqueeze(0))
                
                agent_loss = F.cross_entropy(outputs['agent_logits'], target_agent)
                value_loss = F.mse_loss(outputs['value_estimate'], actual_return.unsqueeze(0))
                
                loss = agent_loss + value_loss
                
                task_optimizer.zero_grad()
                loss.backward()
                task_optimizer.step()
                
                total_loss += loss.item()
        
        return task_network
    
    def get_agent_statistics(self):
        """
        Get performance statistics for all agents.
        
        Returns:
            dict: Agent performance statistics
        """
        stats = {}
        
        for agent_id in range(self.num_agents):
            performance = list(self.agent_performance[agent_id])
            
            if len(performance) > 0:
                stats[f'agent_{agent_id}'] = {
                    'mean_return': np.mean(performance),
                    'std_return': np.std(performance),
                    'sharpe_ratio': np.mean(performance) / (np.std(performance) + 1e-8) * np.sqrt(252),
                    'num_selections': len(performance),
                    'selection_rate': len(performance) / max(1, len(self.selection_history))
                }
            else:
                stats[f'agent_{agent_id}'] = {
                    'mean_return': 0.0,
                    'std_return': 0.0,
                    'sharpe_ratio': 0.0,
                    'num_selections': 0,
                    'selection_rate': 0.0
                }
        
        return stats
    
    def save_meta_controller(self, filepath):
        """Save the meta-controller."""
        torch.save({
            'meta_network_state_dict': self.meta_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'agent_performance': dict(self.agent_performance),
            'cvar_history': list(self.cvar_calculator.return_history)
        }, filepath)
        print(f"Meta-controller saved to {filepath}")
    
    def load_meta_controller(self, filepath):
        """Load the meta-controller."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.meta_network.load_state_dict(checkpoint['meta_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Restore performance tracking
        for agent_id, performance in checkpoint['agent_performance'].items():
            self.agent_performance[int(agent_id)] = deque(performance, maxlen=100)
        
        self.cvar_calculator.return_history = deque(checkpoint['cvar_history'], maxlen=100)
        
        print(f"Meta-controller loaded from {filepath}")

if __name__ == "__main__":
    # Example usage
    print("Reptile-Based Meta-Controller for DRL Agent Selection")
    print("Optimizes for risk-adjusted returns using CVaR")
    
    # Example parameters
    lstm_pred_dim = 30  # Number of stocks in prediction
    market_state_dim = 10  # Market state features
    agent_action_dim = 30  # Portfolio weights (one per stock)
    num_agents = 3  # SAC, TD3, PPO
    
    # Create meta-controller
    meta_controller = ReptileMetaController(
        lstm_pred_dim=lstm_pred_dim,
        market_state_dim=market_state_dim,
        agent_action_dim=agent_action_dim,
        num_agents=num_agents
    )
    
    print(f"Meta-controller created with {sum(p.numel() for p in meta_controller.meta_network.parameters()):,} parameters")
    print("Ready for DRL agent selection with CVaR optimization")