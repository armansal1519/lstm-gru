#!/usr/bin/env python3
"""
Main runner script for NASDAQ-100 DRL-LSTM Hybrid System.
Provides command-line interface and different execution modes.
"""

import argparse
import sys
import os
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Import system components
from nasdaq100_drl_lstm_system import NASDAQ100DRLLSTMSystem
from nasdaq100_config import NASDAQ100Config, ConfigValidator

def setup_output_directory():
    """Setup output directory for results."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f"nasdaq100_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📁 Output directory: {output_dir}")
    return output_dir

def run_system_with_config(config_name, custom_config=None, output_dir=None):
    """Run the system with specified configuration."""
    
    print("🚀 NASDAQ-100 DRL-LSTM HYBRID SYSTEM")
    print("=" * 60)
    
    # Load configuration
    if custom_config:
        config = custom_config
        print(f"📋 Using custom configuration")
    else:
        config = NASDAQ100Config.get_config_by_name(config_name)
        print(f"📋 Using '{config_name}' configuration")
    
    # Validate configuration
    validated_config, is_valid = ConfigValidator.validate_and_fix_config(config)
    if not is_valid:
        print("⚠️ Configuration was automatically fixed")
    
    # Print configuration summary
    NASDAQ100Config.print_config_summary(validated_config)
    
    # Create output directory if not provided
    if output_dir is None:
        output_dir = setup_output_directory()
    
    # Save configuration
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(validated_config, f, indent=2)
    print(f"💾 Configuration saved to: {config_path}")
    
    try:
        # Initialize system
        print(f"\n🔧 Initializing NASDAQ-100 DRL-LSTM System...")
        system = NASDAQ100DRLLSTMSystem(validated_config)
        
        # Train complete system
        print(f"\n🎯 Starting complete system training...")
        results = system.train_complete_system()
        
        if results['success']:
            # Save results
            results_path = os.path.join(output_dir, 'results.json')
            
            # Convert numpy types to JSON serializable
            json_results = {
                'success': results['success'],
                'training_duration': str(results['training_duration']),
                'simulation': {
                    'final_value': float(results['simulation']['final_value']),
                    'total_return': float(results['simulation']['total_return'])
                },
                'evaluation': {
                    key: float(value) for key, value in results['evaluation'].items()
                }
            }
            
            with open(results_path, 'w') as f:
                json.dump(json_results, f, indent=2)
            
            print(f"💾 Results saved to: {results_path}")
            
            # Save trained system
            system_path = os.path.join(output_dir, 'nasdaq100_system')
            system.save_system(system_path)
            
            print(f"\n✅ TRAINING COMPLETED SUCCESSFULLY!")
            print(f"📊 Results directory: {output_dir}")
            
            return True, results, output_dir
            
        else:
            print(f"\n❌ TRAINING FAILED!")
            print(f"Error: {results.get('error', 'Unknown error')}")
            return False, results, output_dir
            
    except Exception as e:
        print(f"\n💥 SYSTEM ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False, {'error': str(e)}, output_dir

def run_comparison_study():
    """Run comparison study across different configurations."""
    print("📊 NASDAQ-100 DRL-LSTM COMPARISON STUDY")
    print("=" * 60)
    
    configs_to_test = ['demo', 'quick_test', 'research']
    results_summary = {}
    
    for config_name in configs_to_test:
        print(f"\n🔄 Testing configuration: {config_name}")
        print("-" * 40)
        
        success, results, output_dir = run_system_with_config(config_name)
        
        if success:
            results_summary[config_name] = {
                'success': True,
                'final_value': results['simulation']['final_value'],
                'total_return': results['simulation']['total_return'],
                'sharpe_ratio': results['evaluation']['sharpe_ratio'],
                'max_drawdown': results['evaluation']['max_drawdown'],
                'cvar_5': results['evaluation']['cvar_5'],
                'output_dir': output_dir
            }
        else:
            results_summary[config_name] = {
                'success': False,
                'error': results.get('error', 'Unknown error'),
                'output_dir': output_dir
            }
    
    # Print comparison summary
    print(f"\n📋 COMPARISON STUDY RESULTS")
    print("=" * 80)
    
    for config_name, results in results_summary.items():
        print(f"\n{config_name.upper()}:")
        if results['success']:
            print(f"   ✅ Status: Success")
            print(f"   💰 Final Value: ${results['final_value']:,.2f}")
            print(f"   📈 Total Return: {results['total_return']:.2%}")
            print(f"   ⚡ Sharpe Ratio: {results['sharpe_ratio']:.2f}")
            print(f"   📉 Max Drawdown: {results['max_drawdown']:.2%}")
            print(f"   🛡️ CVaR (5%): {results['cvar_5']:.2%}")
        else:
            print(f"   ❌ Status: Failed ({results['error']})")
        print(f"   📁 Output: {results['output_dir']}")
    
    return results_summary

def run_live_demo():
    """Run a quick live demonstration."""
    print("🎬 NASDAQ-100 DRL-LSTM LIVE DEMO")
    print("=" * 50)
    
    print("📋 This demo will:")
    print("   1. Use demo configuration (fast, small models)")
    print("   2. Download recent NASDAQ-100 data")
    print("   3. Train LSTM-GRU and DRL agents")
    print("   4. Run Reptile meta-controller")
    print("   5. Evaluate performance with all metrics")
    print("   6. Generate visualizations")
    
    input("\nPress Enter to start the demo...")
    
    return run_system_with_config('demo')

def main():
    """Main command-line interface."""
    parser = argparse.ArgumentParser(
        description='NASDAQ-100 DRL-LSTM Hybrid Trading System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --config demo                    # Quick demo
  %(prog)s --config research               # Research configuration  
  %(prog)s --config production             # Full production run
  %(prog)s --comparison                    # Compare all configs
  %(prog)s --live-demo                     # Interactive demo
  %(prog)s --list-configs                  # Show available configs
        """
    )
    
    parser.add_argument(
        '--config', 
        choices=['demo', 'quick_test', 'research', 'production'],
        default='research',
        help='Configuration preset to use (default: research)'
    )
    
    parser.add_argument(
        '--comparison', 
        action='store_true',
        help='Run comparison study across multiple configurations'
    )
    
    parser.add_argument(
        '--live-demo', 
        action='store_true',
        help='Run interactive live demonstration'
    )
    
    parser.add_argument(
        '--list-configs', 
        action='store_true',
        help='List available configuration presets'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Custom output directory for results'
    )
    
    args = parser.parse_args()
    
    # Handle different execution modes
    if args.list_configs:
        print("📋 Available Configuration Presets:")
        print("=" * 50)
        configs = NASDAQ100Config.list_available_configs()
        for name, description in configs.items():
            print(f"   {name}: {description}")
        
        print(f"\nExample usage:")
        print(f"   python {sys.argv[0]} --config {list(configs.keys())[0]}")
        return
    
    elif args.live_demo:
        success, results, output_dir = run_live_demo()
        
    elif args.comparison:
        results_summary = run_comparison_study()
        
    else:
        success, results, output_dir = run_system_with_config(
            args.config, 
            output_dir=args.output_dir
        )
    
    print(f"\n🎯 Execution completed. Check results in output directory.")

if __name__ == "__main__":
    main()