#!/usr/bin/env python3
"""
Test script for PyTorch LSTM-GRU Hybrid Model Implementation
This script tests the complete PyTorch pipeline with sample data.
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_collection import StockDataCollector
from lstm_gru_model_pytorch import LSTMGRUHybridPyTorch, LSTMGRUTrainer, FeatureSelectorPyTorch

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

def test_pytorch_model():
    """
    Test PyTorch model creation and basic functionality.
    """
    print("Testing PyTorch model architecture...")
    
    # Model parameters
    n_features = 42
    sequence_length = 30
    batch_size = 32
    
    # Create sample data
    X_sample = torch.randn(batch_size, sequence_length, n_features)
    y_sample = torch.randn(batch_size)
    
    # Initialize model
    model = LSTMGRUHybridPyTorch(
        n_features=n_features,
        sequence_length=sequence_length,
        gru_units=128,
        lstm_units=128,
        dropout_rate=0.2
    )
    
    print(f"✓ Model created successfully")
    print(f"  Input shape: {X_sample.shape}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        output = model(X_sample)
    
    print(f"✓ Forward pass successful")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: ({batch_size}, 1)")
    
    assert output.shape == (batch_size, 1), f"Output shape mismatch: {output.shape}"
    
    return model

def test_pytorch_trainer():
    """
    Test PyTorch trainer functionality.
    """
    print("\nTesting PyTorch trainer...")
    
    # Create sample data
    n_samples = 200
    sequence_length = 30
    n_features = 42
    
    X_train = np.random.randn(n_samples, sequence_length, n_features)
    y_train = np.random.randn(n_samples)
    X_val = np.random.randn(50, sequence_length, n_features)
    y_val = np.random.randn(50)
    
    # Initialize model and trainer
    model = LSTMGRUHybridPyTorch(
        n_features=n_features,
        sequence_length=sequence_length,
        gru_units=64,  # Smaller for testing
        lstm_units=64,
        dropout_rate=0.2
    )
    
    trainer = LSTMGRUTrainer(
        model=model,
        learning_rate=0.001
    )
    
    print(f"✓ Trainer initialized on device: {trainer.device}")
    
    # Test training
    print("✓ Starting short training test...")
    history = trainer.train_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=3,
        batch_size=32,
        patience=5
    )
    
    print("✓ Training completed successfully")
    print(f"  Final train loss: {history['train_losses'][-1]:.4f}")
    print(f"  Final val loss: {history['val_losses'][-1]:.4f}")
    
    # Test prediction
    predictions = trainer.predict(X_val[:10])
    print(f"✓ Prediction test successful")
    print(f"  Prediction shape: {predictions.shape}")
    
    return trainer

def test_data_collection_pytorch():
    """
    Test data collection with PyTorch compatibility.
    """
    print("\nTesting data collection for PyTorch...")
    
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
    
    # Test PyTorch tensor conversion
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    
    print(f"✓ PyTorch tensor conversion successful")
    print(f"  X_train tensor shape: {X_train_tensor.shape}")
    print(f"  y_train tensor shape: {y_train_tensor.shape}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'scaler_info': scaler_info,
        'feature_names': [col for col in normalized_data.columns if col != 'Close']
    }

def test_feature_selection_pytorch():
    """
    Test feature selection with PyTorch.
    """
    print("\nTesting feature selection for PyTorch...")
    
    # Get test data
    dataset = test_data_collection_pytorch()
    
    # Initialize feature selector
    feature_selector = FeatureSelectorPyTorch()
    
    # Test feature selection
    X_train_selected, selected_feature_names, feature_importance = feature_selector.select_features(
        dataset['X_train'][:100],  # Use subset for testing
        dataset['y_train'][:100],
        dataset['feature_names'],
        threshold=0.01
    )
    
    print(f"✓ Feature selection completed: {len(selected_feature_names)} features selected")
    print(f"  Selected features: {selected_feature_names[:5]}...")  # Show first 5
    
    # Test PyTorch compatibility
    X_selected_tensor = torch.FloatTensor(X_train_selected)
    print(f"✓ Selected features tensor conversion: {X_selected_tensor.shape}")
    
    return feature_selector, selected_feature_names

def test_cuda_availability():
    """
    Test CUDA availability and basic operations.
    """
    print("\nTesting CUDA availability...")
    
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA device count: {torch.cuda.device_count()}")
        print(f"✓ Current CUDA device: {torch.cuda.current_device()}")
        print(f"✓ CUDA device name: {torch.cuda.get_device_name(0)}")
        
        # Test basic CUDA operations
        device = torch.device('cuda')
        x = torch.randn(10, 10).to(device)
        y = torch.randn(10, 10).to(device)
        z = torch.mm(x, y)
        
        print(f"✓ CUDA tensor operations successful")
        print(f"  Result device: {z.device}")
    else:
        print("✓ Running on CPU")

def run_complete_pytorch_test():
    """
    Run the complete PyTorch test suite.
    """
    print("=" * 60)
    print("PyTorch LSTM-GRU Hybrid Model Test Suite")
    print("=" * 60)
    
    try:
        # Test CUDA
        test_cuda_availability()
        
        # Test PyTorch model
        test_pytorch_model()
        
        # Test trainer
        test_pytorch_trainer()
        
        # Test data collection
        test_data_collection_pytorch()
        
        # Test feature selection
        test_feature_selection_pytorch()
        
        print("\n" + "=" * 60)
        print("✓ ALL PYTORCH TESTS PASSED SUCCESSFULLY!")
        print("✓ PyTorch implementation is ready for use")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ PYTORCH TEST FAILED: {str(e)}")
        print("Please check the PyTorch implementation and fix any issues.")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Run the complete PyTorch test suite
    success = run_complete_pytorch_test()
    
    if success:
        print("\n🎉 PyTorch implementation is working correctly!")
        print("You can now run the PyTorch main script: python main_pytorch.py")
        
        # Show PyTorch version info
        print(f"\nPyTorch version: {torch.__version__}")
        print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'Not available'}")
        
    else:
        print("\n🔧 Please fix any issues before running the PyTorch main script.")