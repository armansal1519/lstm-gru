#!/usr/bin/env python3
"""
Test script for the multi-stock LSTM-GRU model to verify the dimension fix.
"""

import torch
import numpy as np
from multi_stock_lstm_gru import MultiStockLSTMGRU, MultiStockTrainer

def test_model_dimensions():
    """Test the multi-stock model with correct dimensions."""
    print("Testing Multi-Stock LSTM-GRU Model Dimensions...")
    
    # Model parameters (matching the error case)
    n_features = 48  # From error: Features per stock: 48
    n_stocks = 30    # From error: Stocks: 30
    sequence_length = 30
    batch_size = 32
    
    print(f"Model parameters:")
    print(f"  n_features: {n_features}")
    print(f"  n_stocks: {n_stocks}")
    print(f"  sequence_length: {sequence_length}")
    print(f"  batch_size: {batch_size}")
    
    # Create model
    model = MultiStockLSTMGRU(
        n_features=n_features,
        n_stocks=n_stocks,
        sequence_length=sequence_length,
        gru_units=128,
        lstm_units=128,
        dropout_rate=0.2
    )
    
    print(f"✓ Model created successfully")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create test data (matching the error dimensions)
    X_test = torch.randn(batch_size, sequence_length, n_stocks, n_features)
    print(f"✓ Test data created: {X_test.shape}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        try:
            output = model(X_test)
            print(f"✓ Forward pass successful!")
            print(f"  Input shape: {X_test.shape}")
            print(f"  Output shape: {output.shape}")
            print(f"  Expected output shape: ({batch_size}, {n_stocks})")
            
            # Verify output shape
            expected_shape = (batch_size, n_stocks)
            if output.shape == expected_shape:
                print("✅ Output shape is correct!")
                return True
            else:
                print(f"❌ Output shape mismatch: got {output.shape}, expected {expected_shape}")
                return False
                
        except Exception as e:
            print(f"❌ Forward pass failed: {str(e)}")
            return False

def test_trainer_setup():
    """Test the trainer setup with sample data."""
    print("\nTesting Multi-Stock Trainer Setup...")
    
    # Create sample data
    n_features = 48
    n_stocks = 30
    sequence_length = 30
    num_days = 100
    
    # Sample feature and price data
    feature_data = np.random.randn(num_days, n_stocks, n_features)
    price_data = np.random.randn(num_days, n_stocks)
    
    print(f"Sample data shapes:")
    print(f"  Features: {feature_data.shape}")
    print(f"  Prices: {price_data.shape}")
    
    # Create model and trainer
    model = MultiStockLSTMGRU(
        n_features=n_features,
        n_stocks=n_stocks,
        sequence_length=sequence_length
    )
    
    trainer = MultiStockTrainer(model)
    
    # Prepare sequences
    X, y = trainer.prepare_sequences(feature_data, price_data, sequence_length)
    
    print(f"✓ Sequences prepared:")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    
    # Test one forward pass
    X_batch = torch.FloatTensor(X[:5])  # Small batch
    y_batch = torch.FloatTensor(y[:5])
    
    # Move to same device as model
    device = next(trainer.model.parameters()).device
    X_batch = X_batch.to(device)
    y_batch = y_batch.to(device)
    
    try:
        with torch.no_grad():
            predictions = trainer.model(X_batch)
            print(f"✓ Trainer forward pass successful!")
            print(f"  Batch input: {X_batch.shape}")
            print(f"  Batch output: {predictions.shape}")
            print(f"  Target shape: {y_batch.shape}")
            
        return True
        
    except Exception as e:
        print(f"❌ Trainer forward pass failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Multi-Stock LSTM-GRU Model Dimension Test")
    print("=" * 60)
    
    # Test 1: Model dimensions
    test1_passed = test_model_dimensions()
    
    # Test 2: Trainer setup
    test2_passed = test_trainer_setup()
    
    print("\n" + "=" * 60)
    if test1_passed and test2_passed:
        print("✅ ALL TESTS PASSED! The dimension fix is working correctly.")
        print("✅ The multi-stock model is ready for training.")
    else:
        print("❌ SOME TESTS FAILED! Please check the model implementation.")
    print("=" * 60)