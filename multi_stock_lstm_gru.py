#!/usr/bin/env python3
"""
Multi-Stock LSTM-GRU Hybrid Model for DRL-LSTM System
Enhanced version of the LSTM-GRU model to work with multiple stocks simultaneously.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import pandas as pd
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class MultiStockLSTMGRU(nn.Module):
    """
    Multi-Stock LSTM-GRU Hybrid Model.
    Processes multiple stocks simultaneously and outputs predictions for each stock.
    """
    
    def __init__(self, n_features, n_stocks, sequence_length=30, 
                 gru_units=128, lstm_units=128, dropout_rate=0.2, 
                 dense_units=[64, 32], stock_embedding_dim=16):
        """
        Initialize the multi-stock hybrid LSTM-GRU model.
        
        Args:
            n_features (int): Number of input features per stock
            n_stocks (int): Number of stocks
            sequence_length (int): Number of time steps
            gru_units (int): Number of units in GRU layer
            lstm_units (int): Number of units in LSTM layer
            dropout_rate (float): Dropout rate for regularization
            dense_units (list): Units in dense layers
            stock_embedding_dim (int): Dimension for stock embedding
        """
        super(MultiStockLSTMGRU, self).__init__()
        
        self.n_features = n_features
        self.n_stocks = n_stocks
        self.sequence_length = sequence_length
        self.gru_units = gru_units
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.stock_embedding_dim = stock_embedding_dim
        
        # Stock embedding layer to capture stock-specific patterns
        self.stock_embedding = nn.Embedding(n_stocks, stock_embedding_dim)
        
        # Input projection layer
        self.input_projection = nn.Linear(n_features + stock_embedding_dim, gru_units)
        
        # GRU Layer - captures short and medium-term dependencies
        self.gru = nn.GRU(
            input_size=gru_units,
            hidden_size=gru_units,
            batch_first=True,
            dropout=dropout_rate if dropout_rate > 0 else 0
        )
        
        # Dropout after GRU
        self.gru_dropout = nn.Dropout(dropout_rate)
        
        # LSTM Layer - captures long-term dependencies
        self.lstm = nn.LSTM(
            input_size=gru_units,
            hidden_size=lstm_units,
            batch_first=True,
            dropout=dropout_rate if dropout_rate > 0 else 0
        )
        
        # Dropout after LSTM
        self.lstm_dropout = nn.Dropout(dropout_rate)
        
        # Attention mechanism for multi-stock interaction
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_units,
            num_heads=8,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # Dense layers for final prediction
        self.dense_layers = nn.ModuleList()
        
        # First dense layer
        self.dense_layers.append(nn.Linear(lstm_units, dense_units[0]))
        self.dense_layers.append(nn.ReLU())
        self.dense_layers.append(nn.Dropout(dropout_rate))
        
        # Second dense layer
        self.dense_layers.append(nn.Linear(dense_units[0], dense_units[1]))
        self.dense_layers.append(nn.ReLU())
        self.dense_layers.append(nn.Dropout(dropout_rate))
        
        # Output layer - regression for stock price prediction (one per stock)
        self.output_layer = nn.Linear(dense_units[1], 1)
        
        # Global output layer that considers all stocks
        self.global_output = nn.Linear(dense_units[1], n_stocks)
        
    def forward(self, x, stock_indices=None):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, n_stocks, n_features)
            stock_indices (torch.Tensor): Stock indices for embedding
            
        Returns:
            torch.Tensor: Output predictions for each stock
        """
        batch_size, seq_len, n_stocks, n_features = x.shape
        
        # Generate stock indices if not provided
        if stock_indices is None:
            stock_indices = torch.arange(n_stocks, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # Get stock embeddings
        stock_embeds = self.stock_embedding(stock_indices)  # (batch_size, n_stocks, embedding_dim)
        
        # Reshape for processing
        x_reshaped = x.view(batch_size * seq_len, n_stocks, n_features)
        stock_embeds_expanded = stock_embeds.unsqueeze(1).expand(-1, seq_len, -1, -1)
        stock_embeds_reshaped = stock_embeds_expanded.reshape(batch_size * seq_len, n_stocks, -1)
        
        # Concatenate features with stock embeddings
        x_with_embeds = torch.cat([x_reshaped, stock_embeds_reshaped], dim=2)
        
        # Process each stock separately through initial layers
        stock_outputs = []
        
        for stock_idx in range(n_stocks):
            # Extract features for this stock
            stock_features = x_with_embeds[:, stock_idx, :]  # (batch_size * seq_len, features + embedding)
            
            # Project to GRU input size
            stock_projected = self.input_projection(stock_features)
            
            # Reshape back to sequence format
            stock_projected = stock_projected.view(batch_size, seq_len, -1)
            
            # GRU layer
            gru_out, _ = self.gru(stock_projected)
            gru_out = self.gru_dropout(gru_out)
            
            # LSTM layer
            lstm_out, _ = self.lstm(gru_out)
            
            # Take the last output from LSTM
            lstm_final = lstm_out[:, -1, :]  # (batch_size, lstm_units)
            lstm_final = self.lstm_dropout(lstm_final)
            
            stock_outputs.append(lstm_final)
        
        # Stack stock outputs for attention
        stacked_outputs = torch.stack(stock_outputs, dim=1)  # (batch_size, n_stocks, lstm_units)
        
        # Apply attention to capture inter-stock relationships
        attended_outputs, _ = self.attention(
            stacked_outputs, stacked_outputs, stacked_outputs
        )
        
        # Process each stock's attended output through dense layers
        final_outputs = []
        
        for stock_idx in range(n_stocks):
            stock_attended = attended_outputs[:, stock_idx, :]
            
            # Pass through dense layers
            x_dense = stock_attended
            for layer in self.dense_layers:
                x_dense = layer(x_dense)
            
            # Individual stock output
            stock_output = self.output_layer(x_dense)
            final_outputs.append(stock_output)
        
        # Stack individual outputs
        individual_outputs = torch.cat(final_outputs, dim=1)  # (batch_size, n_stocks)
        
        # Global output considering all stocks (use average pooling instead of concatenation)
        global_input = torch.mean(attended_outputs, dim=1)  # (batch_size, lstm_units)
        global_dense = global_input
        for layer in self.dense_layers:
            global_dense = layer(global_dense)
        
        # Global output layer for all stocks
        global_outputs = self.global_output(global_dense)  # (batch_size, n_stocks)
        
        # Combine individual and global outputs
        combined_outputs = 0.7 * individual_outputs + 0.3 * global_outputs
        
        return combined_outputs

class MultiStockTrainer:
    """
    Training and evaluation utilities for the Multi-Stock LSTM-GRU model.
    """
    
    def __init__(self, model, learning_rate=0.001, device=None):
        """
        Initialize trainer.
        
        Args:
            model (MultiStockLSTMGRU): The model to train
            learning_rate (float): Learning rate for optimizer
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Adam optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Mean Squared Error loss for regression
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_maes = []
        self.val_maes = []
        
        print(f"Multi-Stock model initialized on device: {self.device}")
    
    def prepare_sequences(self, feature_tensor, price_tensor, sequence_length=30):
        """
        Prepare sequences for training.
        
        Args:
            feature_tensor (np.array): Features (days × stocks × features)
            price_tensor (np.array): Prices (days × stocks)
            sequence_length (int): Sequence length
            
        Returns:
            tuple: (X, y) sequences
        """
        num_days, num_stocks, num_features = feature_tensor.shape
        
        X = []
        y = []
        
        for i in range(sequence_length, num_days):
            # Features sequence
            X.append(feature_tensor[i-sequence_length:i])
            
            # Target: next day prices for all stocks
            y.append(price_tensor[i])
        
        return np.array(X), np.array(y)
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch.
        
        Args:
            train_loader (DataLoader): Training data loader
            
        Returns:
            tuple: (average_loss, average_mae)
        """
        self.model.train()
        total_loss = 0
        total_mae = 0
        num_batches = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(batch_x)
            loss = self.criterion(predictions, batch_y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            total_loss += loss.item()
            with torch.no_grad():
                mae = torch.mean(torch.abs(predictions - batch_y))
                total_mae += mae.item()
            
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_mae = total_mae / num_batches
        
        return avg_loss, avg_mae
    
    def validate_epoch(self, val_loader):
        """
        Validate for one epoch.
        
        Args:
            val_loader (DataLoader): Validation data loader
            
        Returns:
            tuple: (average_loss, average_mae)
        """
        self.model.eval()
        total_loss = 0
        total_mae = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Forward pass
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                
                # Calculate metrics
                total_loss += loss.item()
                mae = torch.mean(torch.abs(predictions - batch_y))
                total_mae += mae.item()
                
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_mae = total_mae / num_batches
        
        return avg_loss, avg_mae
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=100, 
                   batch_size=64, patience=15):
        """
        Train the model with early stopping.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training targets
            X_val (np.array): Validation features
            y_val (np.array): Validation targets
            epochs (int): Maximum number of epochs
            batch_size (int): Batch size
            patience (int): Early stopping patience
            
        Returns:
            dict: Training history
        """
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        print("Starting multi-stock model training...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Stocks: {X_train.shape[2]}")
        print(f"Features per stock: {X_train.shape[3]}")
        
        for epoch in range(epochs):
            # Train
            train_loss, train_mae = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_mae = self.validate_epoch(val_loader)
            
            # Store history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_maes.append(train_mae)
            self.val_maes.append(val_mae)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_loss:.6f}, Train MAE: {train_mae:.6f}")
                print(f"  Val Loss: {val_loss:.6f}, Val MAE: {val_mae:.6f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_multi_stock_model.pth')
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                # Load best model
                self.model.load_state_dict(torch.load('best_multi_stock_model.pth'))
                break
        
        print("Multi-stock training completed!")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_maes': self.train_maes,
            'val_maes': self.val_maes
        }
    
    def predict(self, X):
        """
        Make predictions for all stocks.
        
        Args:
            X (np.array): Input features
            
        Returns:
            np.array: Predictions for all stocks
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = predictions.cpu().numpy()
        
        return predictions
    
    def evaluate_model(self, X_test, y_test, stock_symbols, price_scalers=None):
        """
        Evaluate the model for all stocks.
        
        Args:
            X_test (np.array): Test features
            y_test (np.array): Test targets
            stock_symbols (list): Stock symbols
            price_scalers (dict): Price scalers for denormalization
            
        Returns:
            dict: Evaluation metrics for each stock
        """
        # Make predictions
        y_pred = self.predict(X_test)
        
        # Initialize results
        results = {}
        
        # Evaluate each stock separately
        for stock_idx, symbol in enumerate(stock_symbols):
            y_true_stock = y_test[:, stock_idx]
            y_pred_stock = y_pred[:, stock_idx]
            
            # Denormalize if scaler provided
            if price_scalers and stock_idx in price_scalers:
                scaler = price_scalers[stock_idx]
                y_true_denorm = scaler.inverse_transform(y_true_stock.reshape(-1, 1)).flatten()
                y_pred_denorm = scaler.inverse_transform(y_pred_stock.reshape(-1, 1)).flatten()
            else:
                y_true_denorm = y_true_stock
                y_pred_denorm = y_pred_stock
            
            # Calculate metrics
            mse = mean_squared_error(y_true_denorm, y_pred_denorm)
            mae = mean_absolute_error(y_true_denorm, y_pred_denorm)
            
            # Calculate MAPE
            mape = np.mean(np.abs((y_true_denorm - y_pred_denorm) / (y_true_denorm + 1e-8))) * 100
            
            # Calculate RMSE
            rmse = math.sqrt(mse)
            
            # Calculate R-squared
            ss_res = np.sum((y_true_denorm - y_pred_denorm) ** 2)
            ss_tot = np.sum((y_true_denorm - np.mean(y_true_denorm)) ** 2)
            r_squared = 1 - (ss_res / (ss_tot + 1e-8))
            
            results[symbol] = {
                'MSE': mse,
                'MAE': mae,
                'MAPE': mape,
                'RMSE': rmse,
                'R_squared': r_squared,
                'predictions': y_pred_denorm,
                'actual': y_true_denorm
            }
        
        # Print summary
        print("Multi-Stock Model Evaluation Results:")
        print("-" * 60)
        avg_metrics = {'MSE': 0, 'MAE': 0, 'MAPE': 0, 'RMSE': 0, 'R_squared': 0}
        
        for symbol, metrics in results.items():
            print(f"{symbol}: MSE={metrics['MSE']:.4f}, MAE={metrics['MAE']:.4f}, "
                  f"MAPE={metrics['MAPE']:.2f}%, R²={metrics['R_squared']:.4f}")
            
            for metric in avg_metrics:
                avg_metrics[metric] += metrics[metric]
        
        # Calculate averages
        num_stocks = len(results)
        for metric in avg_metrics:
            avg_metrics[metric] /= num_stocks
        
        print("-" * 60)
        print(f"Average: MSE={avg_metrics['MSE']:.4f}, MAE={avg_metrics['MAE']:.4f}, "
              f"MAPE={avg_metrics['MAPE']:.2f}%, R²={avg_metrics['R_squared']:.4f}")
        
        results['average'] = avg_metrics
        return results
    
    def get_stock_predictions(self, observation, stock_symbols):
        """
        Get predictions for DRL integration.
        
        Args:
            observation (np.array): Current observation
            stock_symbols (list): Stock symbols
            
        Returns:
            dict: Predictions for each stock
        """
        predictions = self.predict(observation.reshape(1, *observation.shape))
        
        pred_dict = {}
        for i, symbol in enumerate(stock_symbols):
            pred_dict[symbol] = predictions[0, i]
        
        return pred_dict
    
    def save_model(self, filepath):
        """Save the trained model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_config': {
                'n_features': self.model.n_features,
                'n_stocks': self.model.n_stocks,
                'sequence_length': self.model.sequence_length,
                'gru_units': self.model.gru_units,
                'lstm_units': self.model.lstm_units,
                'dropout_rate': self.model.dropout_rate
            }
        }, filepath)
        print(f"Multi-stock model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Multi-stock model loaded from {filepath}")

if __name__ == "__main__":
    # Example usage
    print("Multi-Stock LSTM-GRU Hybrid Model")
    print("Enhanced for DRL-LSTM integration")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Example model creation
    n_features = 47  # 5 OHLCV + 42 technical indicators
    n_stocks = 30    # DOW30
    sequence_length = 30
    
    model = MultiStockLSTMGRU(
        n_features=n_features,
        n_stocks=n_stocks,
        sequence_length=sequence_length
    )
    
    print(f"Model created for {n_stocks} stocks with {n_features} features each")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")