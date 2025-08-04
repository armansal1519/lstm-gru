#!/usr/bin/env python3
"""
Save processed stock data with indicators and analyze for performance improvements.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from drl_data_collection import DRLDataCollector
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    """Analyze stock data and trading performance for improvements."""
    
    def __init__(self):
        self.data_collector = DRLDataCollector()
        self.processed_data = None
        self.analysis_results = {}
    
    def collect_and_save_data(self, start_date='2021-01-01', end_date='2024-12-31'):
        """Collect data, add indicators, and save for analysis."""
        print("📊 COLLECTING AND PROCESSING STOCK DATA")
        print("=" * 60)
        
        # Collect raw data
        print("1. Collecting raw stock data...")
        # Update the collector dates
        self.data_collector.start_date = start_date
        self.data_collector.end_date = end_date
        raw_data = self.data_collector.get_complete_drl_dataset()
        
        if not raw_data or 'feature_tensor' not in raw_data:
            print("❌ Failed to collect data")
            return None
        
        # Convert to analyzable format
        print("2. Converting to analysis format...")
        features = raw_data['feature_tensor']  # Shape: (days, stocks, features)
        prices = raw_data['close_prices']      # Shape: (days, stocks)
        stock_symbols = raw_data['stock_symbols']
        
        # Create comprehensive dataset
        self.processed_data = {
            'features': features,
            'prices': prices,
            'stock_symbols': stock_symbols,
            'feature_names': raw_data['feature_names'],
            'dates': raw_data.get('dates', pd.date_range(start=start_date, periods=features.shape[0], freq='D'))
        }
        
        # Save processed data
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f"processed_stock_data_{timestamp}.npz"
        
        print(f"3. Saving processed data to {save_path}...")
        np.savez_compressed(
            save_path,
            features=features,
            prices=prices,
            stock_symbols=stock_symbols,
            feature_names=raw_data['feature_names'],
            start_date=start_date,
            end_date=end_date
        )
        
        # Save human-readable CSV for each stock
        csv_dir = f"stock_data_csv_{timestamp}"
        os.makedirs(csv_dir, exist_ok=True)
        
        print(f"4. Saving CSV files to {csv_dir}/...")
        for i, symbol in enumerate(stock_symbols):
            # Create DataFrame for this stock
            stock_df = pd.DataFrame()
            stock_df['Date'] = self.processed_data['dates'][:features.shape[0]]
            stock_df['Price'] = prices[:, i]
            
            # Add all features
            feature_names = raw_data['feature_names']
            for j, feature_name in enumerate(feature_names):
                if j < features.shape[2]:  # Safety check
                    stock_df[feature_name] = features[:, i, j]
            
            # Save CSV
            csv_path = f"{csv_dir}/{symbol}_with_indicators.csv"
            stock_df.to_csv(csv_path, index=False)
        
        print(f"✅ Data saved successfully!")
        print(f"   - Compressed data: {save_path}")
        print(f"   - CSV files: {csv_dir}/")
        print(f"   - Stocks: {len(stock_symbols)}")
        print(f"   - Days: {features.shape[0]}")
        print(f"   - Features: {features.shape[2]}")
        
        return save_path, csv_dir
    
    def analyze_data_quality(self):
        """Analyze data quality and identify issues."""
        if self.processed_data is None:
            print("❌ No data loaded. Run collect_and_save_data first.")
            return
        
        print("\n📊 DATA QUALITY ANALYSIS")
        print("=" * 60)
        
        features = self.processed_data['features']
        prices = self.processed_data['prices']
        
        # Basic statistics
        print(f"Data shape: {features.shape}")
        print(f"Price range: ${np.min(prices):.2f} - ${np.max(prices):.2f}")
        
        # Check for NaN values
        nan_count = np.isnan(features).sum()
        inf_count = np.isinf(features).sum()
        print(f"NaN values: {nan_count}")
        print(f"Infinite values: {inf_count}")
        
        # Feature statistics
        feature_names = self.processed_data['feature_names']
        print(f"\nFeature analysis ({len(feature_names)} features):")
        
        for i, name in enumerate(feature_names[:10]):  # Show first 10
            if i < features.shape[2]:
                feature_data = features[:, :, i]
                print(f"  {name}: mean={np.nanmean(feature_data):.4f}, "
                      f"std={np.nanstd(feature_data):.4f}, "
                      f"nan_ratio={np.isnan(feature_data).mean():.2%}")
        
        # Price volatility analysis
        print(f"\nPrice volatility analysis:")
        for i, symbol in enumerate(self.processed_data['stock_symbols'][:5]):  # First 5 stocks
            price_series = prices[:, i]
            returns = np.diff(price_series) / price_series[:-1]
            volatility = np.std(returns) * np.sqrt(252)  # Annualized volatility
            print(f"  {symbol}: volatility={volatility:.2%}")
        
        # Store analysis results
        self.analysis_results['data_quality'] = {
            'nan_count': nan_count,
            'inf_count': inf_count,
            'feature_stats': {},
            'price_volatility': {}
        }
    
    def analyze_trading_performance_issues(self):
        """Identify potential issues with trading performance."""
        if self.processed_data is None:
            print("❌ No data loaded.")
            return
        
        print("\n🔍 TRADING PERFORMANCE ANALYSIS")
        print("=" * 60)
        
        features = self.processed_data['features']
        prices = self.processed_data['prices']
        
        # 1. Check for data leakage indicators
        print("1. Checking for potential data leakage...")
        
        # Look for perfect correlations (sign of leakage)
        perfect_corr_count = 0
        for i in range(min(10, features.shape[2])):  # Check first 10 features
            feature_data = features[:, 0, i]  # First stock
            price_data = prices[:, 0]
            
            if len(feature_data) > 1 and not np.all(np.isnan(feature_data)):
                correlation = np.corrcoef(feature_data[1:], price_data[1:])[0, 1]
                if abs(correlation) > 0.95:
                    perfect_corr_count += 1
                    feature_name = self.processed_data['feature_names'][i]
                    print(f"   ⚠️  High correlation: {feature_name} = {correlation:.3f}")
        
        if perfect_corr_count > 5:
            print(f"   ❌ POTENTIAL DATA LEAKAGE: {perfect_corr_count} features with >95% correlation")
        else:
            print(f"   ✅ Correlations look reasonable ({perfect_corr_count} high correlations)")
        
        # 2. Transaction cost impact analysis
        print("\n2. Transaction cost impact analysis...")
        
        # Simulate simple strategy returns vs transaction costs
        price_data = prices[:100, 0]  # First 100 days, first stock
        price_changes = np.diff(price_data) / price_data[:-1]
        avg_return = np.mean(price_changes)
        volatility = np.std(price_changes)
        
        transaction_costs = [0.001, 0.002, 0.005, 0.01]  # 0.1% to 1%
        print(f"   Average daily return: {avg_return:.4f} ({avg_return*252:.2%} annual)")
        print(f"   Daily volatility: {volatility:.4f}")
        
        for cost in transaction_costs:
            # Assume trading every 5 days
            cost_impact = cost * 2 * (252/5)  # Round trip cost * trades per year
            net_return = avg_return * 252 - cost_impact
            print(f"   Transaction cost {cost:.3f} ({cost:.1%}): Net annual return = {net_return:.2%}")
        
        # 3. Feature importance analysis
        print("\n3. Feature importance analysis...")
        
        # Calculate feature variance (higher variance = more information)
        feature_importance = []
        feature_names = self.processed_data['feature_names']
        
        for i in range(min(features.shape[2], len(feature_names))):
            feature_data = features[:, :, i].flatten()
            if not np.all(np.isnan(feature_data)):
                variance = np.nanvar(feature_data)
                feature_importance.append((feature_names[i], variance))
        
        # Sort by importance
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        print("   Top 10 most variable features:")
        for i, (name, variance) in enumerate(feature_importance[:10]):
            print(f"   {i+1:2d}. {name}: variance={variance:.6f}")
        
        print("\n   Bottom 5 least variable features (potential noise):")
        for i, (name, variance) in enumerate(feature_importance[-5:]):
            print(f"   {len(feature_importance)-4+i:2d}. {name}: variance={variance:.6f}")
    
    def generate_improvement_recommendations(self):
        """Generate specific recommendations for improving performance."""
        print("\n💡 PERFORMANCE IMPROVEMENT RECOMMENDATIONS")
        print("=" * 60)
        
        print("Based on analysis, here are specific improvements:")
        
        print("\n1. 📊 DATA IMPROVEMENTS:")
        print("   ✅ Use longer lookback periods (60-120 days)")
        print("   ✅ Add more fundamental data (P/E, earnings, volume)")
        print("   ✅ Include market regime indicators (VIX, yield curve)")
        print("   ✅ Remove noisy features with low variance")
        
        print("\n2. 🧠 MODEL IMPROVEMENTS:")
        print("   ✅ Reduce model complexity to prevent overfitting")
        print("   ✅ Use dropout and regularization more aggressively") 
        print("   ✅ Implement ensemble methods (multiple models)")
        print("   ✅ Add attention mechanisms for feature selection")
        
        print("\n3. 💰 TRADING IMPROVEMENTS:")
        print("   ✅ Implement proper position sizing (Kelly criterion)")
        print("   ✅ Add stop-loss and take-profit rules")
        print("   ✅ Use portfolio optimization (mean-variance)")
        print("   ✅ Reduce trading frequency to lower costs")
        
        print("\n4. 🎯 STRATEGY IMPROVEMENTS:")
        print("   ✅ Focus on momentum/trend following in trending markets")
        print("   ✅ Use mean reversion in sideways markets")
        print("   ✅ Implement regime detection")
        print("   ✅ Add risk management (CVaR, volatility targeting)")
        
        print("\n5. 🔬 VALIDATION IMPROVEMENTS:")
        print("   ✅ Use walk-forward analysis")
        print("   ✅ Test on different time periods")
        print("   ✅ Implement cross-validation for time series")
        print("   ✅ Compare against buy-and-hold benchmark")

def main():
    """Main analysis pipeline."""
    analyzer = DataAnalyzer()
    
    print("🚀 COMPREHENSIVE DATA ANALYSIS AND IMPROVEMENT")
    print("=" * 60)
    
    # 1. Collect and save data
    save_path, csv_dir = analyzer.collect_and_save_data()
    
    if save_path:
        # 2. Analyze data quality
        analyzer.analyze_data_quality()
        
        # 3. Analyze trading performance issues
        analyzer.analyze_trading_performance_issues()
        
        # 4. Generate recommendations
        analyzer.generate_improvement_recommendations()
        
        print(f"\n✅ ANALYSIS COMPLETE!")
        print(f"📁 Data saved to: {save_path}")
        print(f"📁 CSV files: {csv_dir}/")
        print("\nNext steps:")
        print("1. Review CSV files to understand data patterns")
        print("2. Implement recommended improvements")
        print("3. Test with longer time periods")
        print("4. Compare against simple benchmarks")
    
    else:
        print("❌ Data collection failed. Check your data sources.")

if __name__ == "__main__":
    main()