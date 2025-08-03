import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

class LSTMGRUHybridModel:
    """
    Hybrid LSTM-GRU model for stock price prediction as described in the paper.
    Sequential four-layer structure: Input -> GRU -> LSTM -> Dense -> Output
    """
    
    def __init__(self, sequence_length=30, n_features=None, units=128, dropout_rate=0.2, 
                 learning_rate=0.001, batch_size=64):
        """
        Initialize the hybrid LSTM-GRU model.
        
        Args:
            sequence_length (int): Number of time steps (30 days as per paper)
            n_features (int): Number of input features
            units (int): Number of units in each layer (128 as per paper)
            dropout_rate (float): Dropout rate for regularization (0.2 as per paper)
            learning_rate (float): Learning rate for Adam optimizer (0.001 as per paper)
            batch_size (int): Batch size for training (64 as per paper)
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.units = units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build the hybrid LSTM-GRU model architecture.
        
        Returns:
            tf.keras.Model: Compiled model
        """
        if self.n_features is None:
            raise ValueError("n_features must be specified before building the model")
        
        model = Sequential([
            # Input layer receives preprocessed features
            # GRU Layer - captures short and medium-term dependencies
            GRU(units=self.units, 
                return_sequences=True,  # Set to true to connect to LSTM layer
                input_shape=(self.sequence_length, self.n_features),
                name='gru_layer'),
            Dropout(rate=self.dropout_rate, name='gru_dropout'),
            
            # LSTM Layer - captures long-term dependencies
            LSTM(units=self.units, 
                 return_sequences=False,  # False for final LSTM layer
                 name='lstm_layer'),
            Dropout(rate=self.dropout_rate, name='lstm_dropout'),
            
            # Flatten layer to prepare for dense layers
            Flatten(name='flatten_layer'),
            
            # Dense layers for final prediction
            Dense(units=64, activation='relu', name='dense_1'),
            Dropout(rate=self.dropout_rate, name='dense_dropout_1'),
            
            Dense(units=32, activation='relu', name='dense_2'),
            Dropout(rate=self.dropout_rate, name='dense_dropout_2'),
            
            # Output layer - regression for stock price prediction
            Dense(units=1, activation='linear', name='output_layer')
        ])
        
        # Compile model with Adam optimizer
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, 
                     loss='mse',  # Mean Squared Error for regression
                     metrics=['mae'])  # Mean Absolute Error as additional metric
        
        self.model = model
        print("Hybrid LSTM-GRU model built successfully")
        print(f"Model architecture:")
        model.summary()
        
        return model
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=100, patience=15):
        """
        Train the hybrid LSTM-GRU model.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training targets
            X_val (np.array): Validation features
            y_val (np.array): Validation targets
            epochs (int): Maximum number of training epochs
            patience (int): Patience for early stopping
            
        Returns:
            tf.keras.callbacks.History: Training history
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks for better training
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train the model
        print("Starting model training...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=self.batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        print("Model training completed")
        return self.history
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Args:
            X (np.array): Input features
            
        Returns:
            np.array: Predictions
        """
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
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
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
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
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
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
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model.
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

class FeatureSelector:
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
    
    def plot_feature_importance(self, feature_names, top_n=20):
        """
        Plot feature importance.
        
        Args:
            feature_names (list): List of feature names
            top_n (int): Number of top features to display
        """
        if self.feature_importance is None:
            print("No feature importance available. Run select_features first.")
            return
        
        # Get top features
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_importance_df.head(top_n), 
                   x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    print("LSTM-GRU Hybrid Model Implementation")
    print("This module contains the hybrid LSTM-GRU model architecture")
    print("and feature selection capabilities as described in the paper.") 