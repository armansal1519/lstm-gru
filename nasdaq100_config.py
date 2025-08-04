#!/usr/bin/env python3
"""
Configuration file for NASDAQ-100 DRL-LSTM Hybrid System.
Provides different configuration presets for various training scenarios.
"""

from datetime import datetime, timedelta
import os

class NASDAQ100Config:
    """Configuration manager for NASDAQ-100 DRL-LSTM system."""
    
    @staticmethod
    def get_quick_test_config():
        """Quick test configuration for development and debugging."""
        return {
            'data': {
                'start_date': '2023-01-01',
                'end_date': '2024-06-30',
                'sequence_length': 15,
                'train_ratio': 0.7,
                'val_ratio': 0.2
            },
            'lstm': {
                'gru_units': 64,
                'lstm_units': 64,
                'dropout_rate': 0.2,
                'learning_rate': 0.001,
                'epochs': 10,
                'batch_size': 16,
                'patience': 5
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.002,
                'timesteps_per_agent': 5000,
                'use_finrl': True
            },
            'meta_controller': {
                'learning_rate': 0.001,
                'meta_lr': 0.01,
                'exploration_rate': 0.15,
                'use_cvar': True
            },
            'evaluation': {
                'trading_days_per_year': 252,
                'risk_free_rate': 0.02
            }
        }
    
    @staticmethod
    def get_production_config():
        """Full production configuration for serious training."""
        return {
            'data': {
                'start_date': '2020-01-01',
                'end_date': '2024-12-31',
                'sequence_length': 30,
                'train_ratio': 0.7,
                'val_ratio': 0.2
            },
            'lstm': {
                'gru_units': 128,
                'lstm_units': 128,
                'dropout_rate': 0.2,
                'learning_rate': 0.001,
                'epochs': 100,
                'batch_size': 32,
                'patience': 15
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.001,
                'timesteps_per_agent': 100000,
                'use_finrl': True
            },
            'meta_controller': {
                'learning_rate': 0.001,
                'meta_lr': 0.01,
                'exploration_rate': 0.1,
                'use_cvar': True
            },
            'evaluation': {
                'trading_days_per_year': 252,
                'risk_free_rate': 0.02
            }
        }
    
    @staticmethod
    def get_research_config():
        """Balanced configuration for research and experiments."""
        return {
            'data': {
                'start_date': '2021-01-01',
                'end_date': '2024-12-31',
                'sequence_length': 20,
                'train_ratio': 0.75,
                'val_ratio': 0.15
            },
            'lstm': {
                'gru_units': 96,
                'lstm_units': 96,
                'dropout_rate': 0.25,
                'learning_rate': 0.0005,
                'epochs': 50,
                'batch_size': 24,
                'patience': 10
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.0015,
                'timesteps_per_agent': 50000,
                'use_finrl': True
            },
            'meta_controller': {
                'learning_rate': 0.0008,
                'meta_lr': 0.012,
                'exploration_rate': 0.12,
                'use_cvar': True
            },
            'evaluation': {
                'trading_days_per_year': 252,
                'risk_free_rate': 0.02
            }
        }
    
    @staticmethod
    def get_demo_config():
        """Demonstration configuration for quick showcase."""
        return {
            'data': {
                'start_date': '2023-06-01',
                'end_date': '2024-12-31',
                'sequence_length': 10,
                'train_ratio': 0.6,
                'val_ratio': 0.2
            },
            'lstm': {
                'gru_units': 32,
                'lstm_units': 32,
                'dropout_rate': 0.2,
                'learning_rate': 0.002,
                'epochs': 5,
                'batch_size': 8,
                'patience': 3
            },
            'drl': {
                'initial_balance': 100000,
                'transaction_cost': 0.002,
                'timesteps_per_agent': 2000,
                'use_finrl': False  # Use stable-baselines3 for faster demo
            },
            'meta_controller': {
                'learning_rate': 0.002,
                'meta_lr': 0.02,
                'exploration_rate': 0.2,
                'use_cvar': True
            },
            'evaluation': {
                'trading_days_per_year': 252,
                'risk_free_rate': 0.02
            }
        }
    
    @staticmethod
    def get_config_by_name(config_name):
        """Get configuration by name."""
        configs = {
            'quick_test': NASDAQ100Config.get_quick_test_config(),
            'production': NASDAQ100Config.get_production_config(),
            'research': NASDAQ100Config.get_research_config(),
            'demo': NASDAQ100Config.get_demo_config()
        }
        
        return configs.get(config_name, NASDAQ100Config.get_research_config())
    
    @staticmethod
    def list_available_configs():
        """List all available configuration presets."""
        return {
            'quick_test': 'Quick test configuration for development (18 months, small models)',
            'production': 'Full production configuration (5 years, large models)',
            'research': 'Balanced research configuration (4 years, medium models)',
            'demo': 'Fast demonstration configuration (18 months, tiny models)'
        }
    
    @staticmethod
    def print_config_summary(config):
        """Print a summary of the configuration."""
        print("📋 CONFIGURATION SUMMARY:")
        print("=" * 50)
        
        # Data configuration
        print("📊 DATA:")
        print(f"   Date range: {config['data']['start_date']} to {config['data']['end_date']}")
        print(f"   Sequence length: {config['data']['sequence_length']}")
        print(f"   Train/Val/Test split: {config['data']['train_ratio']:.0%}/{config['data']['val_ratio']:.0%}/{1-config['data']['train_ratio']-config['data']['val_ratio']:.0%}")
        
        # LSTM configuration
        print("\n🧠 LSTM-GRU:")
        print(f"   Architecture: GRU({config['lstm']['gru_units']}) → LSTM({config['lstm']['lstm_units']})")
        print(f"   Training: {config['lstm']['epochs']} epochs, batch size {config['lstm']['batch_size']}")
        print(f"   Regularization: {config['lstm']['dropout_rate']:.0%} dropout")
        
        # DRL configuration
        print("\n🤖 DRL AGENTS:")
        print(f"   Framework: {'FinRL + EIIE' if config['drl']['use_finrl'] else 'Stable-Baselines3'}")
        print(f"   Training: {config['drl']['timesteps_per_agent']:,} timesteps per agent")
        print(f"   Trading: ${config['drl']['initial_balance']:,} initial balance, {config['drl']['transaction_cost']:.1%} costs")
        
        # Meta-controller configuration
        print("\n🎯 META-CONTROLLER:")
        print(f"   Reptile learning rate: {config['meta_controller']['meta_lr']}")
        print(f"   Exploration rate: {config['meta_controller']['exploration_rate']:.0%}")
        print(f"   CVaR optimization: {'Enabled' if config['meta_controller']['use_cvar'] else 'Disabled'}")
        
        print("=" * 50)

class ConfigValidator:
    """Validates configuration parameters."""
    
    @staticmethod
    def validate_config(config):
        """Validate configuration parameters."""
        errors = []
        
        # Validate dates
        try:
            start_date = datetime.strptime(config['data']['start_date'], '%Y-%m-%d')
            end_date = datetime.strptime(config['data']['end_date'], '%Y-%m-%d')
            
            if start_date >= end_date:
                errors.append("End date must be after start date")
            
            if (end_date - start_date).days < 365:
                errors.append("Date range should be at least 1 year")
                
        except ValueError as e:
            errors.append(f"Invalid date format: {str(e)}")
        
        # Validate ratios
        train_ratio = config['data']['train_ratio']
        val_ratio = config['data']['val_ratio']
        
        if not (0 < train_ratio < 1):
            errors.append("Train ratio must be between 0 and 1")
        
        if not (0 < val_ratio < 1):
            errors.append("Validation ratio must be between 0 and 1")
        
        if train_ratio + val_ratio >= 1:
            errors.append("Train + validation ratios must be less than 1")
        
        # Validate LSTM parameters
        if config['lstm']['epochs'] < 1:
            errors.append("LSTM epochs must be at least 1")
        
        if config['lstm']['batch_size'] < 1:
            errors.append("LSTM batch size must be at least 1")
        
        if not (0 <= config['lstm']['dropout_rate'] < 1):
            errors.append("LSTM dropout rate must be between 0 and 1")
        
        # Validate DRL parameters
        if config['drl']['initial_balance'] <= 0:
            errors.append("Initial balance must be positive")
        
        if config['drl']['timesteps_per_agent'] < 1000:
            errors.append("DRL timesteps should be at least 1000")
        
        if not (0 <= config['drl']['transaction_cost'] < 0.1):
            errors.append("Transaction cost should be between 0 and 10%")
        
        return errors
    
    @staticmethod
    def validate_and_fix_config(config):
        """Validate and attempt to fix configuration issues."""
        errors = ConfigValidator.validate_config(config)
        
        if errors:
            print("⚠️ Configuration validation errors found:")
            for error in errors:
                print(f"   - {error}")
            
            # Attempt automatic fixes
            fixed_config = config.copy()
            
            # Fix ratio issues
            if fixed_config['data']['train_ratio'] + fixed_config['data']['val_ratio'] >= 1:
                fixed_config['data']['train_ratio'] = 0.7
                fixed_config['data']['val_ratio'] = 0.2
                print("   🔧 Fixed train/validation ratios to 70%/20%")
            
            # Fix negative or zero values
            if fixed_config['drl']['initial_balance'] <= 0:
                fixed_config['drl']['initial_balance'] = 100000
                print("   🔧 Fixed initial balance to $100,000")
            
            if fixed_config['drl']['timesteps_per_agent'] < 1000:
                fixed_config['drl']['timesteps_per_agent'] = 10000
                print("   🔧 Fixed DRL timesteps to 10,000")
            
            return fixed_config, False
        
        return config, True

def main():
    """Demonstrate configuration usage."""
    print("🔧 NASDAQ-100 DRL-LSTM Configuration Manager")
    print("=" * 60)
    
    # List available configurations
    print("\n📋 Available configurations:")
    configs = NASDAQ100Config.list_available_configs()
    for name, description in configs.items():
        print(f"   {name}: {description}")
    
    # Show a sample configuration
    print(f"\n🔍 Sample configuration (research):")
    sample_config = NASDAQ100Config.get_research_config()
    NASDAQ100Config.print_config_summary(sample_config)
    
    # Validate configuration
    print(f"\n✅ Configuration validation:")
    errors = ConfigValidator.validate_config(sample_config)
    if errors:
        print("   Errors found:")
        for error in errors:
            print(f"     - {error}")
    else:
        print("   Configuration is valid!")

if __name__ == "__main__":
    main()