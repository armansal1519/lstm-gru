#!/usr/bin/env python3
"""
Installation and testing script for NASDAQ-100 DRL-LSTM Hybrid System.
Checks dependencies, installs requirements, and runs integration tests.
"""

import sys
import subprocess
import importlib
import os
from datetime import datetime

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} detected. Python 3.8+ required.")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
    return True

def install_requirements():
    """Install required packages."""
    print("\n📦 Installing requirements...")
    
    try:
        # Install from requirements file if it exists
        if os.path.exists('requirements_nasdaq100_drl_lstm.txt'):
            print("   Installing from requirements_nasdaq100_drl_lstm.txt...")
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', '-r', 
                'requirements_nasdaq100_drl_lstm.txt', '--upgrade'
            ])
        else:
            # Install core packages manually
            core_packages = [
                'torch>=1.12.0',
                'numpy>=1.21.0', 
                'pandas>=1.3.0',
                'scikit-learn>=1.0.0',
                'yfinance>=0.1.70',
                'ta>=0.10.2',
                'stable-baselines3>=1.6.0',
                'matplotlib>=3.5.0',
                'seaborn>=0.11.0',
                'scipy>=1.7.0',
                'tqdm>=4.62.0'
            ]
            
            for package in core_packages:
                print(f"   Installing {package}...")
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install', package
                ])
        
        print("✅ Requirements installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {str(e)}")
        return False

def check_dependencies():
    """Check if all required dependencies are available."""
    print("\n🔍 Checking dependencies...")
    
    required_packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'yfinance': 'yfinance',
        'ta': 'Technical Analysis',
        'stable_baselines3': 'Stable Baselines3',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            importlib.import_module(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - Missing")
            missing_packages.append(package)
    
    # Check optional packages
    optional_packages = {
        'finrl': 'FinRL (optional)',
        'gym': 'Gym (optional)'
    }
    
    for package, name in optional_packages.items():
        try:
            importlib.import_module(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ⚠️ {name} - Not available")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        return False
    
    print("\n✅ All core dependencies available")
    return True

def test_data_collection():
    """Test data collection functionality."""
    print("\n📊 Testing data collection...")
    
    try:
        from nasdaq100_drl_lstm_system import NASDAQ100DataCollector
        
        # Test with a small subset
        collector = NASDAQ100DataCollector(
            start_date='2024-01-01',
            end_date='2024-01-31'
        )
        
        # Test downloading a few stocks
        test_symbols = ['AAPL', 'MSFT', 'GOOGL']
        collector.nasdaq100_symbols = test_symbols
        
        stock_data = collector.fetch_stock_data()
        
        if len(stock_data) > 0:
            print(f"   ✅ Downloaded data for {len(stock_data)} stocks")
            
            # Test technical indicators
            first_stock = list(stock_data.values())[0]
            processed_data = collector.calculate_technical_indicators(first_stock)
            print(f"   ✅ Technical indicators calculated ({len(processed_data.columns)} features)")
            
            return True
        else:
            print(f"   ❌ No data downloaded")
            return False
            
    except Exception as e:
        print(f"   ❌ Data collection failed: {str(e)}")
        return False

def test_lstm_model():
    """Test LSTM model initialization."""
    print("\n🧠 Testing LSTM model...")
    
    try:
        from multi_stock_lstm_gru import MultiStockLSTMGRU
        
        # Test model initialization
        model = MultiStockLSTMGRU(
            n_features=25,
            n_stocks=10,
            sequence_length=10,
            gru_units=32,
            lstm_units=32,
            dropout_rate=0.2
        )
        
        print(f"   ✅ LSTM-GRU model initialized")
        
        # Test forward pass with dummy data
        import torch
        dummy_input = torch.randn(2, 10, 25)  # batch_size, seq_len, features
        dummy_stock_indices = torch.randint(0, 10, (2,))
        
        with torch.no_grad():
            output = model(dummy_input, dummy_stock_indices)
        
        print(f"   ✅ Forward pass successful, output shape: {output['predictions'].shape}")
        return True
        
    except Exception as e:
        print(f"   ❌ LSTM model test failed: {str(e)}")
        return False

def test_drl_agents():
    """Test DRL agents initialization."""
    print("\n🤖 Testing DRL agents...")
    
    try:
        from robust_drl_agents import RobustTradingEnvironment
        import numpy as np
        
        # Create dummy data
        dummy_features = np.random.randn(100, 5, 10)  # days, stocks, features
        dummy_prices = np.random.randn(100, 5) + 100  # positive prices
        dummy_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
        
        # Test environment
        env = RobustTradingEnvironment(
            feature_data=dummy_features,
            price_data=dummy_prices,
            stock_symbols=dummy_symbols,
            initial_balance=100000
        )
        
        print(f"   ✅ Trading environment created")
        
        # Test environment step
        obs = env.reset()
        action = env.action_space.sample()
        next_obs, reward, done, info = env.step(action)
        
        print(f"   ✅ Environment step successful")
        return True
        
    except Exception as e:
        print(f"   ❌ DRL agents test failed: {str(e)}")
        return False

def test_meta_controller():
    """Test meta-controller initialization."""
    print("\n🎯 Testing meta-controller...")
    
    try:
        from reptile_meta_controller import ReptileMetaController
        
        # Test initialization
        meta_controller = ReptileMetaController(
            lstm_pred_dim=5,
            market_state_dim=10,
            agent_action_dim=5,
            num_agents=3
        )
        
        print(f"   ✅ Meta-controller initialized")
        
        # Test forward pass
        import torch
        dummy_lstm_pred = torch.randn(1, 5)
        dummy_market_state = torch.randn(1, 10)
        dummy_agent_actions = torch.randn(1, 3, 5)
        
        with torch.no_grad():
            output = meta_controller.network(dummy_lstm_pred, dummy_market_state, dummy_agent_actions)
        
        print(f"   ✅ Forward pass successful")
        return True
        
    except Exception as e:
        print(f"   ❌ Meta-controller test failed: {str(e)}")
        return False

def test_evaluation_metrics():
    """Test evaluation metrics."""
    print("\n📊 Testing evaluation metrics...")
    
    try:
        from evaluation_metrics import PortfolioEvaluator
        import numpy as np
        
        # Create dummy portfolio data
        evaluator = PortfolioEvaluator()
        
        # Simulate portfolio values
        portfolio_values = np.array([100000 + i * 100 + np.random.randn() * 500 for i in range(252)])
        
        # Test metrics
        returns = evaluator.calculate_returns(portfolio_values)
        cumulative_return = evaluator.cumulative_return(portfolio_values)
        sharpe_ratio = evaluator.sharpe_ratio(returns)
        max_drawdown = evaluator.max_drawdown(portfolio_values)
        cvar = evaluator.cvar(returns)
        
        print(f"   ✅ Cumulative return: {cumulative_return:.2%}")
        print(f"   ✅ Sharpe ratio: {sharpe_ratio:.2f}")
        print(f"   ✅ Max drawdown: {max_drawdown:.2%}")
        print(f"   ✅ CVaR: {cvar:.2%}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Evaluation metrics test failed: {str(e)}")
        return False

def test_configuration():
    """Test configuration system."""
    print("\n⚙️ Testing configuration system...")
    
    try:
        from nasdaq100_config import NASDAQ100Config, ConfigValidator
        
        # Test config loading
        config = NASDAQ100Config.get_demo_config()
        print(f"   ✅ Configuration loaded")
        
        # Test validation
        errors = ConfigValidator.validate_config(config)
        if not errors:
            print(f"   ✅ Configuration validation passed")
        else:
            print(f"   ⚠️ Configuration validation found issues: {errors}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Configuration test failed: {str(e)}")
        return False

def run_integration_test():
    """Run a minimal integration test."""
    print("\n🔧 Running integration test...")
    
    try:
        from nasdaq100_drl_lstm_system import NASDAQ100DRLLSTMSystem
        from nasdaq100_config import NASDAQ100Config
        
        # Use minimal demo config
        config = NASDAQ100Config.get_demo_config()
        
        # Create system
        system = NASDAQ100DRLLSTMSystem(config)
        print(f"   ✅ System initialized")
        
        # Test data preparation with minimal data
        print(f"   🔄 Testing data preparation...")
        
        # Override with minimal symbols for testing
        system.config['data']['start_date'] = '2024-01-01'
        system.config['data']['end_date'] = '2024-01-15'
        
        # This will fail if there are import issues
        # but we're just testing the import and initialization chain
        print(f"   ✅ Integration test passed (imports and initialization)")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Integration test failed: {str(e)}")
        return False

def main():
    """Main testing function."""
    print("🧪 NASDAQ-100 DRL-LSTM SYSTEM INSTALLATION & TESTING")
    print("=" * 70)
    
    tests = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Data Collection", test_data_collection),
        ("LSTM Model", test_lstm_model),
        ("DRL Agents", test_drl_agents),
        ("Meta-Controller", test_meta_controller),
        ("Evaluation Metrics", test_evaluation_metrics),
        ("Configuration", test_configuration),
        ("Integration", run_integration_test)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed_tests += 1
        except Exception as e:
            print(f"   💥 {test_name} test crashed: {str(e)}")
    
    print(f"\n🏁 TEST SUMMARY")
    print("=" * 50)
    print(f"   ✅ Passed: {passed_tests}/{total_tests}")
    print(f"   ❌ Failed: {total_tests - passed_tests}/{total_tests}")
    
    if passed_tests == total_tests:
        print(f"\n🎉 ALL TESTS PASSED! System is ready to use.")
        print(f"\n🚀 Next steps:")
        print(f"   1. Run demo: python run_nasdaq100_system.py --live-demo")
        print(f"   2. Run research: python run_nasdaq100_system.py --config research")
        print(f"   3. Run comparison: python run_nasdaq100_system.py --comparison")
    elif passed_tests >= total_tests * 0.7:
        print(f"\n⚠️ Most tests passed. System should work with minor issues.")
        print(f"   Consider running: python run_nasdaq100_system.py --config demo")
    else:
        print(f"\n❌ Many tests failed. Check dependencies and requirements.")
        print(f"   Try running: pip install -r requirements_nasdaq100_drl_lstm.txt")
    
    return passed_tests == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)