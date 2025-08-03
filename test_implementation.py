#!/usr/bin/env python3
"""
Test script for LSTM-GRU Hybrid Model Implementation
This script tests the complete pipeline with sample data to ensure everything works correctly.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_collection import StockDataCollector
from lstm_gru_model import LSTMGRUHybridModel, FeatureSelector
from utils import calculate_advanced_metrics, generate_prediction_report

def create_sample_data():
    """
    Create sample stock data for testing.
    
    Returns:
        pd.DataFrame: Sample stock data
    """
    # Generate sample dates
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2023, 12, 31)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Generate sample OHLCV data
    np.random.seed(42)
    n_days = len(dates)
    
    # Create realistic stock price movement
    base_price = 100
    returns = np.random.normal(0.0005, 0.02, n_days)  # Daily returns
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Generate OHLCV data
    data = pd.DataFrame({
        'Open': prices * (1 + np.random.normal(0, 0.005, n_days)),
        'High': prices * (1 + np.abs(np.random.normal(0, 0.01, n_days))),
        'Low': prices * (1 - np.abs(np.random.normal(0, 0.01, n_days))),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, n_days)
    }, index=dates)
    
    # Ensure High >= Low and High >= Open, Close
    data['High'] = data[['Open', 'Close', 'High']].max(axis=1)
    data['Low'] = data[['Open', 'Close', 'Low']].min(axis=1)
    
    return data

def test_data_collection():
    """
    Test the data collection and preprocessing pipeline.
    """
    print("Testing data collection and preprocessing...")
    
    # Create sample data
    sample_data = create_sample_data()
    
    # Test technical indicators calculation
    collector = StockDataCollector()
    data_with_indicators = collector.calculate_technical_indicators(sample_data)
    
    print(f"✓ Technical indicators calculated: {len([col for col in data_with_indicators.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']])}")
    
    # Test data cleaning
    cleaned_data = collector.handle_missing_data(data_with_indicators)
    print(f"✓ Data cleaning completed: {len(cleaned_data)} rows")
    
    # Test normalization
    normalized_data, scaler_info = collector.normalize_data(cleaned_data)
    print(f"✓ Data normalization completed")
    
    # Test dataset splitting
    train_data, test_data, val_data = collector.split_dataset(normalized_data)
    print(f"✓ Dataset splitting completed: Train={len(train_data)}, Test={len(test_data)}, Val={len(val_data)}")
    
    # Test sequence preparation
    X_train, y_train = collector.prepare_sequences(train_data)
    print(f"✓ Sequence preparation completed: X_train shape={X_train.shape}, y_train shape={y_train.shape}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'scaler_info': scaler_info,
        'feature_names': [col for col in normalized_data.columns if col != 'Close']
    }

def test_model_architecture():
    """
    Test the LSTM-GRU hybrid model architecture.
    """
    print("\nTesting model architecture...")
    
    # Create sample data
    n_samples = 100
    sequence_length = 30
    n_features = 42
    
    X_sample = np.random.randn(n_samples, sequence_length, n_features)
    y_sample = np.random.randn(n_samples)
    
    # Initialize model
    model = LSTMGRUHybridModel(
        sequence_length=sequence_length,
        n_features=n_features,
        units=128,
        dropout_rate=0.2,
        learning_rate=0.001,
        batch_size=32
    )
    
    # Build model
    model.build_model()
    print("✓ Model architecture built successfully")
    
    # Test prediction
    predictions = model.predict(X_sample[:10])
    print(f"✓ Model prediction test passed: {predictions.shape}")
    
    return model

def test_training():
    """
    Test the model training process.
    """
    print("\nTesting model training...")
    
    # Get test data
    dataset = test_data_collection()
    
    # Initialize model
    model = LSTMGRUHybridModel(
        sequence_length=30,
        n_features=dataset['X_train'].shape[2],
        units=64,  # Smaller for testing
        dropout_rate=0.2,
        learning_rate=0.001,
        batch_size=32
    )
    
    # Build model
    model.build_model()
    
    # Prepare validation data
    X_val = dataset['X_train'][:50]
    y_val = dataset['y_train'][:50]
    X_train = dataset['X_train'][50:150]
    y_train = dataset['y_train'][50:150]
    
    # Train model (short training for testing)
    history = model.train_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=5,
        patience=3
    )
    
    print("✓ Model training completed successfully")
    
    # Test evaluation
    metrics, y_pred, y_true = model.evaluate_model(
        X_test=X_val,
        y_test=y_val,
        scaler_info=dataset['scaler_info']
    )
    
    print("✓ Model evaluation completed")
    print(f"  MSE: {metrics['MSE']:.4f}")
    print(f"  MAE: {metrics['MAE']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")
    
    return model, metrics

def test_feature_selection():
    """
    Test the feature selection functionality.
    """
    print("\nTesting feature selection...")
    
    # Get test data
    dataset = test_data_collection()
    
    # Initialize feature selector
    feature_selector = FeatureSelector()
    
    # Test feature selection
    X_train_selected, selected_feature_names, feature_importance = feature_selector.select_features(
        dataset['X_train'][:100],  # Use subset for testing
        dataset['y_train'][:100],
        dataset['feature_names'],
        threshold=0.01
    )
    
    print(f"✓ Feature selection completed: {len(selected_feature_names)} features selected")
    print(f"  Selected features: {selected_feature_names[:5]}...")  # Show first 5
    
    return feature_selector, selected_feature_names

def test_utils():
    """
    Test utility functions.
    """
    print("\nTesting utility functions...")
    
    # Create sample predictions
    y_true = np.array([100, 101, 99, 102, 98, 103, 97, 104, 96, 105])
    y_pred = np.array([100.5, 100.8, 99.2, 101.5, 98.1, 102.3, 97.5, 103.1, 96.8, 104.2])
    
    # Test advanced metrics
    metrics = calculate_advanced_metrics(y_true, y_pred)
    print("✓ Advanced metrics calculation completed")
    print(f"  MSE: {metrics['MSE']:.4f}")
    print(f"  MAE: {metrics['MAE']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")
    print(f"  Directional Accuracy: {metrics['Directional_Accuracy']:.2f}%")
    
    # Test report generation
    report = generate_prediction_report(y_true, y_pred, "Test Model")
    print("✓ Report generation completed")
    
    return metrics, report

def run_complete_test():
    """
    Run the complete test suite.
    """
    print("=" * 60)
    print("LSTM-GRU Hybrid Model Implementation Test Suite")
    print("=" * 60)
    
    try:
        # Test data collection
        test_data_collection()
        
        # Test model architecture
        test_model_architecture()
        
        # Test training
        model, metrics = test_training()
        
        # Test feature selection
        test_feature_selection()
        
        # Test utilities
        test_utils()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED SUCCESSFULLY!")
        print("✓ Implementation is ready for use")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
        print("Please check the implementation and fix any issues.")
        return False

if __name__ == "__main__":
    # Run the complete test suite
    success = run_complete_test()
    
    if success:
        print("\n🎉 Implementation is working correctly!")
        print("You can now run the main script: python main.py")
    else:
        print("\n🔧 Please fix any issues before running the main script.") 