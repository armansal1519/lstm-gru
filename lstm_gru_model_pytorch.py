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

class LSTMGRUHybridPyTorch(nn.Module):
    """
    PyTorch implementation of the hybrid LSTM-GRU model for stock price prediction.
    Sequential four-layer structure: Input -> GRU -> LSTM -> Dense -> Output
    """
    
    def __init__(self, n_features, sequence_length=30, gru_units=128, lstm_units=128, 
                 dropout_rate=0.2, dense_units=[64, 32]):
        """
        Initialize the hybrid LSTM-GRU model.
        
        Args:
            n_features (int): Number of input features
            sequence_length (int): Number of time steps (30 days as per paper)
            gru_units (int): Number of units in GRU layer (128 as per paper)
            lstm_units (int): Number of units in LSTM layer (128 as per paper)
            dropout_rate (float): Dropout rate for regularization (0.2 as per paper)
            dense_units (list): Units in dense layers
        """
        super(LSTMGRUHybridPyTorch, self).__init__()
        
        self.n_features = n_features
        self.sequence_length = sequence_length
        self.gru_units = gru_units
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        
        # GRU Layer - captures short and medium-term dependencies
        self.gru = nn.GRU(
            input_size=n_features,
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
        
        # Output layer - regression for stock price prediction
        self.output_layer = nn.Linear(dense_units[1], 1)
        
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, n_features)
            
        Returns:
            torch.Tensor: Output predictions
        """
        # GRU layer
        gru_out, _ = self.gru(x)
        gru_out = self.gru_dropout(gru_out)
        
        # LSTM layer (takes GRU output as input)
        lstm_out, _ = self.lstm(gru_out)
        
        # Take the last output from LSTM
        lstm_final = lstm_out[:, -1, :]  # Shape: (batch_size, lstm_units)
        lstm_final = self.lstm_dropout(lstm_final)
        
        # Pass through dense layers
        x = lstm_final
        for layer in self.dense_layers:
            x = layer(x)
        
        # Output layer
        output = self.output_layer(x)
        
        return output

class LSTMGRUTrainer:
    """
    Training and evaluation utilities for the LSTM-GRU hybrid model.
    """
    
    def __init__(self, model, learning_rate=0.001, device=None):
        """
        Initialize trainer.
        
        Args:
            model (LSTMGRUHybridPyTorch): The model to train
            learning_rate (float): Learning rate for optimizer (0.001 as per paper)
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Adam optimizer as specified in paper
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Mean Squared Error loss for regression
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_maes = []
        self.val_maes = []
        
        print(f"Model initialized on device: {self.device}")
    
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
            loss = self.criterion(predictions.squeeze(), batch_y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            total_loss += loss.item()
            with torch.no_grad():
                mae = torch.mean(torch.abs(predictions.squeeze() - batch_y))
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
                loss = self.criterion(predictions.squeeze(), batch_y)
                
                # Calculate metrics
                total_loss += loss.item()
                mae = torch.mean(torch.abs(predictions.squeeze() - batch_y))
                total_mae += mae.item()
                
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_mae = total_mae / num_batches
        
        return avg_loss, avg_mae
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=64, patience=15):
        """
        Train the model with early stopping.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training targets
            X_val (np.array): Validation features
            y_val (np.array): Validation targets
            epochs (int): Maximum number of epochs
            batch_size (int): Batch size (64 as per paper)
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
        
        print("Starting model training...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Batch size: {batch_size}")
        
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
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                # Load best model
                self.model.load_state_dict(torch.load('best_model.pth'))
                break
        
        print("Training completed!")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_maes': self.train_maes,
            'val_maes': self.val_maes
        }
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X (np.array): Input features
            
        Returns:
            np.array: Predictions
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = predictions.cpu().numpy()
        
        return predictions
    
    def evaluate_model(self, X_test, y_test, scaler_info=None):
        """
        Evaluate the model using multiple metrics.
        
        Args:
            X_test (np.array): Test features
            y_test (np.array): Test targets
            scaler_info (dict): Scaler information for denormalization
            
        Returns:
            dict: Evaluation metrics
        """
        # Make predictions
        y_pred = self.predict(X_test)
        
        # Denormalize predictions if scaler is provided
        if scaler_info and 'target_scaler' in scaler_info:
            y_pred_denorm = scaler_info['target_scaler'].inverse_transform(y_pred)
            y_test_denorm = scaler_info['target_scaler'].inverse_transform(y_test.reshape(-1, 1))
        else:
            y_pred_denorm = y_pred
            y_test_denorm = y_test.reshape(-1, 1)
        
        # Calculate metrics
        mse = mean_squared_error(y_test_denorm, y_pred_denorm)
        mae = mean_absolute_error(y_test_denorm, y_pred_denorm)
        
        # Calculate MAPE
        mape = np.mean(np.abs((y_test_denorm - y_pred_denorm) / y_test_denorm)) * 100
        
        # Calculate RMSE
        rmse = math.sqrt(mse)
        
        # Calculate R-squared
        ss_res = np.sum((y_test_denorm - y_pred_denorm) ** 2)
        ss_tot = np.sum((y_test_denorm - np.mean(y_test_denorm)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        metrics = {
            'MSE': mse,
            'MAE': mae,
            'MAPE': mape,
            'RMSE': rmse,
            'R_squared': r_squared
        }
        
        print("Model Evaluation Metrics:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return metrics, y_pred_denorm, y_test_denorm
    
    def plot_training_history(self):
        """
        Plot training history (loss and metrics).
        """
        if not self.train_losses:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        axes[0].plot(self.train_losses, label='Training Loss')
        axes[0].plot(self.val_losses, label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot MAE
        axes[1].plot(self.train_maes, label='Training MAE')
        axes[1].plot(self.val_maes, label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions(self, y_true, y_pred, title="Stock Price Predictions"):
        """
        Plot actual vs predicted values.
        
        Args:
            y_true (np.array): Actual values
            y_pred (np.array): Predicted values
            title (str): Plot title
        """
        plt.figure(figsize=(12, 6))
        
        # Plot actual vs predicted
        plt.plot(y_true, label='Actual', color='blue', alpha=0.7)
        plt.plot(y_pred, label='Predicted', color='red', alpha=0.7)
        
        plt.title(title)
        plt.xlabel('Time')
        plt.ylabel('Stock Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Scatter plot
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted Values')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def save_model(self, filepath):
        """
        Save the trained model.
        
        Args:
            filepath (str): Path to save the model
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_config': {
                'n_features': self.model.n_features,
                'sequence_length': self.model.sequence_length,
                'gru_units': self.model.gru_units,
                'lstm_units': self.model.lstm_units,
                'dropout_rate': self.model.dropout_rate
            }
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model.
        
        Args:
            filepath (str): Path to the saved model
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {filepath}")

class FeatureSelectorPyTorch:
    """
    Feature selection using Random Forest as mentioned in the paper.
    """
    
    def __init__(self, n_estimators=100, max_features='sqrt'):
        """
        Initialize feature selector.
        
        Args:
            n_estimators (int): Number of trees in Random Forest
            max_features (str): Maximum features for each tree
        """
        from sklearn.ensemble import RandomForestRegressor
        self.rf = RandomForestRegressor(n_estimators=n_estimators, 
                                      max_features=max_features,
                                      random_state=42)
        self.feature_importance = None
        self.selected_features = None
    
    def select_features(self, X_train, y_train, feature_names, threshold=0.01):
        """
        Select features using Random Forest importance.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training targets
            feature_names (list): List of feature names
            threshold (float): Importance threshold for feature selection
            
        Returns:
            tuple: (selected_X_train, selected_feature_names, feature_importance)
        """
        # Reshape data for Random Forest (flatten time dimension)
        X_flat = X_train.reshape(X_train.shape[0], -1)
        
        # Fit Random Forest
        self.rf.fit(X_flat, y_train)
        
        # Get feature importance
        self.feature_importance = self.rf.feature_importances_
        
        # Select features above threshold
        important_features = self.feature_importance > threshold
        self.selected_features = important_features
        
        # Get selected feature names
        selected_feature_names = [feature_names[i] for i in range(len(feature_names)) 
                                if important_features[i]]
        
        # Select features from original data
        selected_X_train = X_train[:, :, important_features]
        
        print(f"Selected {len(selected_feature_names)} features out of {len(feature_names)}")
        print(f"Selected features: {selected_feature_names}")
        
        return selected_X_train, selected_feature_names, self.feature_importance

if __name__ == "__main__":
    # Example usage
    print("PyTorch LSTM-GRU Hybrid Model Implementation")
    print("This module contains the hybrid LSTM-GRU model architecture")
    print("and feature selection capabilities using PyTorch.")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")