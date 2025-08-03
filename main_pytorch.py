#!/usr/bin/env python3
"""
Main script for PyTorch LSTM-GRU Hybrid Model for Stock Price Prediction
Implementation based on the paper specifications using PyTorch.

This script demonstrates the complete pipeline:
1. Data collection and preprocessing
2. Feature selection (optional)
3. Model training with PyTorch
4. Evaluation and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import torch
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_collection import StockDataCollector
from lstm_gru_model_pytorch import LSTMGRUHybridPyTorch, LSTMGRUTrainer, FeatureSelectorPyTorch

def main():
    """
    Main function to run the complete PyTorch LSTM-GRU hybrid model pipeline.
    """
    print("=" * 60)
    print("PyTorch LSTM-GRU Hybrid Model for Stock Price Prediction")
    print("Implementation based on paper specifications")
    print("=" * 60)
    
    # Check for CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Configuration
    STOCK_SYMBOL = 'AAPL'  # Apple Inc.
    START_DATE = '2020-01-01'
    SEQUENCE_LENGTH = 30  # 30 days as per paper
    GRU_UNITS = 128  # 128 units as per paper
    LSTM_UNITS = 128  # 128 units as per paper
    DROPOUT_RATE = 0.2  # 0.2 as per paper
    LEARNING_RATE = 0.001  # 0.001 as per paper
    BATCH_SIZE = 64  # 64 as per paper
    EPOCHS = 100
    PATIENCE = 15
    
    print(f"Configuration:")
    print(f"Stock Symbol: {STOCK_SYMBOL}")
    print(f"Start Date: {START_DATE}")
    print(f"Sequence Length: {SEQUENCE_LENGTH}")
    print(f"GRU Units: {GRU_UNITS}")
    print(f"LSTM Units: {LSTM_UNITS}")
    print(f"Dropout Rate: {DROPOUT_RATE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Patience: {PATIENCE}")
    print()
    
    # Step 1: Data Collection and Preprocessing
    print("Step 1: Data Collection and Preprocessing")
    print("-" * 40)
    
    collector = StockDataCollector(
        symbol=STOCK_SYMBOL,
        start_date=START_DATE
    )
    
    dataset = collector.get_complete_dataset()
    
    if dataset is None:
        print("Failed to collect data. Exiting.")
        return
    
    print(f"Data collection completed successfully!")
    print(f"Training set shape: {dataset['X_train'].shape}")
    print(f"Testing set shape: {dataset['X_test'].shape}")
    print(f"Validation set shape: {dataset['X_val'].shape}")
    print(f"Number of features: {len(dataset['feature_names'])}")
    print()
    
    # Step 2: Feature Selection (Optional)
    print("Step 2: Feature Selection")
    print("-" * 40)
    
    # Uncomment the following lines to use feature selection
    # feature_selector = FeatureSelectorPyTorch()
    # X_train_selected, selected_feature_names, feature_importance = feature_selector.select_features(
    #     dataset['X_train'], dataset['y_train'], dataset['feature_names']
    # )
    # 
    # # Apply feature selection to all datasets
    # X_val_selected = dataset['X_val'][:, :, feature_selector.selected_features]
    # X_test_selected = dataset['X_test'][:, :, feature_selector.selected_features]
    # 
    # # Update dataset with selected features
    # dataset['X_train'] = X_train_selected
    # dataset['X_val'] = X_val_selected
    # dataset['X_test'] = X_test_selected
    # dataset['feature_names'] = selected_feature_names
    
    # For now, use all features
    print("Using all features (42 technical indicators)")
    print()
    
    # Step 3: Model Initialization
    print("Step 3: Model Initialization")
    print("-" * 40)
    
    # Initialize the hybrid LSTM-GRU model
    model = LSTMGRUHybridPyTorch(
        n_features=dataset['X_train'].shape[2],
        sequence_length=SEQUENCE_LENGTH,
        gru_units=GRU_UNITS,
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT_RATE
    )
    
    # Initialize trainer
    trainer = LSTMGRUTrainer(
        model=model,
        learning_rate=LEARNING_RATE,
        device=device
    )
    
    print(f"Model architecture:")
    print(model)
    print()
    
    # Step 4: Model Training
    print("Step 4: Model Training")
    print("-" * 40)
    
    # Train the model
    print("Starting model training...")
    history = trainer.train_model(
        X_train=dataset['X_train'],
        y_train=dataset['y_train'],
        X_val=dataset['X_val'],
        y_val=dataset['y_val'],
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        patience=PATIENCE
    )
    
    print("Model training completed!")
    print()
    
    # Step 5: Model Evaluation
    print("Step 5: Model Evaluation")
    print("-" * 40)
    
    # Evaluate the model
    metrics, y_pred_denorm, y_test_denorm = trainer.evaluate_model(
        X_test=dataset['X_test'],
        y_test=dataset['y_test'],
        scaler_info=dataset['scaler_info']
    )
    
    print()
    print("Evaluation Summary:")
    print(f"MSE: {metrics['MSE']:.4f}")
    print(f"MAE: {metrics['MAE']:.4f}")
    print(f"MAPE: {metrics['MAPE']:.2f}%")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"R-squared: {metrics['R_squared']:.4f}")
    print()
    
    # Step 6: Visualization
    print("Step 6: Visualization")
    print("-" * 40)
    
    # Plot training history
    print("Plotting training history...")
    trainer.plot_training_history()
    
    # Plot predictions
    print("Plotting predictions...")
    trainer.plot_predictions(
        y_true=y_test_denorm.flatten(),
        y_pred=y_pred_denorm.flatten(),
        title=f"{STOCK_SYMBOL} Stock Price Predictions (PyTorch)"
    )
    
    # Step 7: Save Model
    print("Step 7: Save Model")
    print("-" * 40)
    
    model_filename = f"lstm_gru_hybrid_pytorch_{STOCK_SYMBOL}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
    trainer.save_model(model_filename)
    
    # Step 8: Summary Report
    print("Step 8: Summary Report")
    print("-" * 40)
    
    print("Model Architecture Summary:")
    print("✓ Input Layer: Receives preprocessed features")
    print(f"✓ GRU Layer: {GRU_UNITS} units, captures short/medium-term dependencies")
    print(f"✓ LSTM Layer: {LSTM_UNITS} units, captures long-term dependencies")
    print("✓ Dense Layers: 64 and 32 units with ReLU activation")
    print("✓ Output Layer: Linear activation for regression")
    print()
    
    print("Training Configuration:")
    print(f"✓ Sequence Length: {SEQUENCE_LENGTH} days")
    print(f"✓ GRU Units: {GRU_UNITS}")
    print(f"✓ LSTM Units: {LSTM_UNITS}")
    print(f"✓ Dropout Rate: {DROPOUT_RATE}")
    print(f"✓ Learning Rate: {LEARNING_RATE}")
    print(f"✓ Batch Size: {BATCH_SIZE}")
    print(f"✓ Optimizer: Adam")
    print(f"✓ Device: {device}")
    print()
    
    print("Data Processing:")
    print(f"✓ Technical Indicators: {len(dataset['feature_names'])}")
    print(f"✓ Data Normalization: Min-Max scaling")
    print(f"✓ Dataset Split: 70% train, 20% test, 10% validation")
    print(f"✓ Missing Data Handling: Null removal method")
    print()
    
    print("Results:")
    print(f"✓ Final MSE: {metrics['MSE']:.4f}")
    print(f"✓ Final MAE: {metrics['MAE']:.4f}")
    print(f"✓ Final MAPE: {metrics['MAPE']:.2f}%")
    print(f"✓ Model saved as: {model_filename}")
    print()
    
    print("=" * 60)
    print("PyTorch LSTM-GRU Hybrid Model Implementation Complete!")
    print("=" * 60)

def run_experiment_with_feature_selection():
    """
    Run the experiment with feature selection to compare results.
    """
    print("Running experiment with feature selection...")
    
    # Configuration
    STOCK_SYMBOL = 'AAPL'
    START_DATE = '2020-01-01'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data collection
    collector = StockDataCollector(symbol=STOCK_SYMBOL, start_date=START_DATE)
    dataset = collector.get_complete_dataset()
    
    if dataset is None:
        print("Failed to collect data.")
        return
    
    # Feature selection
    feature_selector = FeatureSelectorPyTorch()
    X_train_selected, selected_feature_names, feature_importance = feature_selector.select_features(
        dataset['X_train'], dataset['y_train'], dataset['feature_names']
    )
    
    # Apply feature selection to all datasets
    X_val_selected = dataset['X_val'][:, :, feature_selector.selected_features]
    X_test_selected = dataset['X_test'][:, :, feature_selector.selected_features]
    
    # Train model with selected features
    model_selected = LSTMGRUHybridPyTorch(
        n_features=len(selected_feature_names),
        sequence_length=30,
        gru_units=128,
        lstm_units=128,
        dropout_rate=0.2
    )
    
    trainer_selected = LSTMGRUTrainer(
        model=model_selected,
        learning_rate=0.001,
        device=device
    )
    
    trainer_selected.train_model(
        X_train=X_train_selected,
        y_train=dataset['y_train'],
        X_val=X_val_selected,
        y_val=dataset['y_val'],
        epochs=50,
        batch_size=64,
        patience=10
    )
    
    # Evaluate with selected features
    metrics_selected, _, _ = trainer_selected.evaluate_model(
        X_test=X_test_selected,
        y_test=dataset['y_test'],
        scaler_info=dataset['scaler_info']
    )
    
    print(f"Results with feature selection:")
    print(f"MSE: {metrics_selected['MSE']:.4f}")
    print(f"MAE: {metrics_selected['MAE']:.4f}")
    print(f"MAPE: {metrics_selected['MAPE']:.2f}%")
    print(f"Number of selected features: {len(selected_feature_names)}")

if __name__ == "__main__":
    # Run the main experiment
    main()
    
    # Uncomment to run with feature selection
    # run_experiment_with_feature_selection()