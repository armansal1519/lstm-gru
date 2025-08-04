#!/usr/bin/env python3
"""
Test script for robust DRL agents to verify NaN handling.
"""

import numpy as np
from robust_drl_agents import RobustTradingEnvironment, RobustMultiAgentTrainer

def test_robust_environment():
    """Test the robust trading environment."""
    print("=" * 60)
    print("Testing Robust Trading Environment")
    print("=" * 60)
    
    # Create sample data with potential NaN issues
    num_days = 100
    num_stocks = 5
    num_features = 10
    
    # Create feature data with some NaN values
    feature_data = np.random.randn(num_days, num_stocks, num_features)
    feature_data[10:15, 0, :] = np.nan  # Add some NaN values
    feature_data[20:25, :, 5] = np.inf  # Add some infinite values
    
    # Create price data with potential issues
    price_data = np.random.uniform(0.1, 2.0, (num_days, num_stocks))
    price_data[30:35, 1] = np.nan  # Add NaN prices
    price_data[40, :] = 0.0  # Add zero prices
    
    stock_symbols = [f'STOCK_{i}' for i in range(num_stocks)]
    
    print(f"Created test data:")
    print(f"  Features: {feature_data.shape}")
    print(f"  Prices: {price_data.shape}")
    print(f"  NaN in features: {np.sum(np.isnan(feature_data))}")
    print(f"  NaN in prices: {np.sum(np.isnan(price_data))}")
    print(f"  Inf in features: {np.sum(np.isinf(feature_data))}")
    
    # Test robust environment
    try:
        env = RobustTradingEnvironment(
            feature_data=feature_data,
            price_data=price_data,
            stock_symbols=stock_symbols,
            initial_balance=10000,
            sequence_length=5
        )
        
        print("✅ Environment created successfully")
        
        # Test reset
        obs = env.reset()
        print(f"✅ Environment reset successful")
        print(f"  Observation shape: {obs.shape}")
        print(f"  Observation range: [{np.min(obs):.4f}, {np.max(obs):.4f}]")
        print(f"  NaN in observation: {np.sum(np.isnan(obs))}")
        
        # Test multiple steps
        for step in range(10):
            action = np.random.dirichlet(np.ones(num_stocks))  # Random portfolio weights
            obs, reward, done, info = env.step(action)
            
            if np.any(np.isnan(obs)) or np.any(np.isinf(obs)):
                print(f"❌ NaN/Inf detected in observation at step {step}")
                return False
            
            if step == 0:
                print(f"✅ First step successful:")
                print(f"  Reward: {reward:.6f}")
                print(f"  Portfolio value: {info.get('portfolio_value', 'N/A')}")
            
            if done:
                print(f"✅ Episode completed at step {step}")
                break
        
        print("✅ All environment tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Environment test failed: {str(e)}")
        return False

def test_robust_trainer():
    """Test the robust trainer with small configuration."""
    print("\n" + "=" * 60)
    print("Testing Robust DRL Trainer")
    print("=" * 60)
    
    # Create clean test data
    num_days = 50
    num_stocks = 3
    num_features = 10
    
    feature_data = np.random.randn(num_days, num_stocks, num_features) * 0.1
    price_data = np.random.uniform(0.5, 1.5, (num_days, num_stocks))
    stock_symbols = ['TEST_A', 'TEST_B', 'TEST_C']
    
    try:
        # Create trainer
        trainer = RobustMultiAgentTrainer(
            feature_data=feature_data,
            price_data=price_data,
            stock_symbols=stock_symbols,
            initial_balance=10000,
            sequence_length=5
        )
        
        print("✅ Trainer created successfully")
        
        # Test very short training
        print("🔄 Testing short training (100 timesteps per agent)...")
        results = trainer.train_all_agents(timesteps_per_agent=100)
        
        success_count = sum(1 for r in results.values() if r['status'] == 'success')
        print(f"✅ Training completed: {success_count}/3 agents successful")
        
        return success_count > 0
        
    except Exception as e:
        print(f"❌ Trainer test failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("🧪 Robust DRL Testing Suite")
    
    # Test 1: Environment
    env_success = test_robust_environment()
    
    # Test 2: Trainer (only if environment works)
    if env_success:
        trainer_success = test_robust_trainer()
    else:
        trainer_success = False
    
    print("\n" + "=" * 60)
    print("🏁 TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"Environment Test: {'✅ PASSED' if env_success else '❌ FAILED'}")
    print(f"Trainer Test: {'✅ PASSED' if trainer_success else '❌ FAILED'}")
    
    if env_success and trainer_success:
        print("\n🎉 ALL TESTS PASSED!")
        print("The robust DRL implementation should fix the NaN issue.")
    else:
        print("\n⚠️ SOME TESTS FAILED!")
        print("Please check the implementation before using in main system.")
    
    print("=" * 60)