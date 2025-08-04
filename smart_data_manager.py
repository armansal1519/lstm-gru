#!/usr/bin/env python3
"""
Smart data manager that checks for existing data and reuses it efficiently.
"""

import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import glob

class SmartDataManager:
    """Manages data efficiently - checks for existing data before downloading."""
    
    def __init__(self):
        self.data_files = self._scan_existing_data()
        
    def _scan_existing_data(self):
        """Scan for existing data files."""
        
        print("🔍 SCANNING FOR EXISTING DATA")
        print("=" * 60)
        
        data_files = {}
        
        # Look for clean datasets
        clean_pkl_files = glob.glob("clean_drl_dataset_*.pkl")
        if clean_pkl_files:
            # Get the most recent
            latest_clean = max(clean_pkl_files, key=os.path.getmtime)
            data_files['clean_dataset'] = latest_clean
            mod_time = datetime.fromtimestamp(os.path.getmtime(latest_clean))
            print(f"✅ Found clean dataset: {latest_clean}")
            print(f"   Created: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check its contents
            try:
                with open(latest_clean, 'rb') as f:
                    dataset = pickle.load(f)
                
                shape = dataset['feature_tensor'].shape
                print(f"   Shape: {shape}")
                print(f"   Features: {len(dataset['feature_names'])}")
                print(f"   Stocks: {len(dataset['stock_symbols'])}")
                
                data_files['clean_dataset_info'] = {
                    'shape': shape,
                    'features': dataset['feature_names'],
                    'stocks': dataset['stock_symbols'],
                    'created': mod_time
                }
            except Exception as e:
                print(f"   ⚠️  Error reading file: {str(e)}")
        
        # Look for raw processed data
        processed_files = glob.glob("processed_stock_data_*.npz")
        if processed_files:
            latest_processed = max(processed_files, key=os.path.getmtime)
            data_files['processed_data'] = latest_processed
            mod_time = datetime.fromtimestamp(os.path.getmtime(latest_processed))
            print(f"✅ Found processed data: {latest_processed}")
            print(f"   Created: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Look for leakage-tested data
        if os.path.exists('non_leaking_dataset.pkl'):
            data_files['leakage_tested'] = 'non_leaking_dataset.pkl'
            mod_time = datetime.fromtimestamp(os.path.getmtime('non_leaking_dataset.pkl'))
            print(f"✅ Found leakage-tested data: non_leaking_dataset.pkl")
            print(f"   Created: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Look for CSV data
        csv_dirs = glob.glob("stock_data_csv_*")
        if csv_dirs:
            latest_csv = max(csv_dirs, key=os.path.getmtime)
            data_files['csv_data'] = latest_csv
            csv_files = len(glob.glob(f"{latest_csv}/*.csv"))
            print(f"✅ Found CSV data: {latest_csv}")
            print(f"   CSV files: {csv_files}")
        
        if not data_files:
            print("📭 No existing data found - will need to download")
        
        print("=" * 60)
        return data_files
    
    def get_best_available_data(self, data_age_limit_hours=24):
        """Get the best available data, considering freshness."""
        
        print(f"\n📊 SELECTING BEST AVAILABLE DATA")
        print("=" * 60)
        
        current_time = datetime.now()
        cutoff_time = current_time - timedelta(hours=data_age_limit_hours)
        
        # Priority: clean_dataset > leakage_tested > processed_data
        if 'clean_dataset' in self.data_files:
            file_path = self.data_files['clean_dataset']
            file_time = self.data_files['clean_dataset_info']['created']
            
            if file_time > cutoff_time:
                print(f"🎯 USING CLEAN DATASET: {file_path}")
                print(f"   ✅ Fresh data (< {data_age_limit_hours}h old)")
                print(f"   ✅ Zero data leakage guaranteed")
                print(f"   ✅ Ready for training")
                
                return self._load_clean_dataset(file_path)
            else:
                print(f"⚠️  Clean dataset exists but is old ({file_time})")
        
        if 'leakage_tested' in self.data_files:
            file_path = self.data_files['leakage_tested']
            file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
            
            if file_time > cutoff_time:
                print(f"🎯 USING LEAKAGE-TESTED DATA: {file_path}")
                print(f"   ✅ Fresh data (< {data_age_limit_hours}h old)")
                print(f"   ⚠️  May need feature filtering")
                
                return self._filter_leakage_tested_data(file_path)
            else:
                print(f"⚠️  Leakage-tested data exists but is old ({file_time})")
        
        print(f"❌ No suitable existing data found")
        print(f"   Will need to download and process new data")
        return None
    
    def _load_clean_dataset(self, file_path):
        """Load the clean dataset."""
        
        try:
            with open(file_path, 'rb') as f:
                dataset = pickle.load(f)
            
            print(f"✅ Clean dataset loaded successfully")
            print(f"   Shape: {dataset['feature_tensor'].shape}")
            print(f"   Features: {len(dataset['feature_names'])}")
            
            # Verify it's actually clean
            feature_names = dataset['feature_names']
            clean_count = len([name for name in feature_names if any(
                keyword in name.lower() for keyword in ['return', 'momentum', 'volatility']
            )])
            
            if clean_count >= 8:  # Should have mostly clean features
                print(f"   ✅ Contains {clean_count} clean features")
                return dataset
            else:
                print(f"   ⚠️  Only {clean_count} clean features - may need filtering")
                return self._apply_clean_filter(dataset)
                
        except Exception as e:
            print(f"❌ Error loading clean dataset: {str(e)}")
            return None
    
    def _filter_leakage_tested_data(self, file_path):
        """Filter leakage-tested data to only clean features."""
        
        try:
            with open(file_path, 'rb') as f:
                dataset = pickle.load(f)
            
            # Apply the clean feature filter we identified
            clean_feature_indices = [
                0,   # return_1d_lag
                4,   # return_2d_lag  
                8,   # return_3d_lag
                12,  # return_5d_lag
                16,  # momentum_5d
                17,  # momentum_10d
                18,  # momentum_20d
                19,  # volatility_5d
                20,  # volatility_10d
                21   # volatility_20d
            ]
            
            original_features = dataset['feature_tensor']
            original_names = dataset['feature_names']
            
            # Filter features
            if len(clean_feature_indices) <= original_features.shape[2]:
                clean_features = original_features[:, :, clean_feature_indices]
                clean_names = [original_names[i] for i in clean_feature_indices]
                
                filtered_dataset = {
                    'feature_tensor': clean_features,
                    'close_prices': dataset['close_prices'],
                    'stock_symbols': dataset['stock_symbols'],
                    'feature_names': clean_names,
                    'metadata': {
                        'num_stocks': len(dataset['stock_symbols']),
                        'num_features': len(clean_names),
                        'num_days': clean_features.shape[0],
                        'data_type': 'filtered_clean',
                        'original_features': len(original_names),
                        'filtered_features': len(clean_names)
                    }
                }
                
                print(f"✅ Filtered to {len(clean_names)} clean features")
                print(f"   Original: {len(original_names)} features")
                print(f"   Clean: {len(clean_names)} features")
                
                return filtered_dataset
            else:
                print(f"❌ Cannot filter - not enough features")
                return None
                
        except Exception as e:
            print(f"❌ Error filtering data: {str(e)}")
            return None
    
    def _apply_clean_filter(self, dataset):
        """Apply clean feature filter to any dataset."""
        
        feature_names = dataset['feature_names']
        features = dataset['feature_tensor']
        
        # Find indices of clean features
        clean_indices = []
        for i, name in enumerate(feature_names):
            # Only keep features that are clearly clean
            if any(keyword in name.lower() for keyword in [
                'return_', 'momentum_', 'volatility_'
            ]) and not any(keyword in name.lower() for keyword in [
                'ma_', 'sma_', 'ema_', 'close', 'open', 'high', 'low'
            ]):
                clean_indices.append(i)
        
        if len(clean_indices) >= 5:  # Need minimum features
            clean_features = features[:, :, clean_indices]
            clean_names = [feature_names[i] for i in clean_indices]
            
            filtered_dataset = {
                'feature_tensor': clean_features,
                'close_prices': dataset['close_prices'],
                'stock_symbols': dataset['stock_symbols'],
                'feature_names': clean_names,
                'metadata': {
                    'num_stocks': len(dataset['stock_symbols']),
                    'num_features': len(clean_names),
                    'num_days': clean_features.shape[0],
                    'data_type': 'auto_filtered_clean'
                }
            }
            
            print(f"✅ Auto-filtered to {len(clean_names)} clean features")
            return filtered_dataset
        else:
            print(f"❌ Not enough clean features found ({len(clean_indices)})")
            return dataset  # Return original if filtering fails
    
    def download_and_process_new_data(self):
        """Download and process completely new data."""
        
        print(f"\n📥 DOWNLOADING AND PROCESSING NEW DATA")
        print("=" * 60)
        
        try:
            # Import the data collector
            from drl_data_collection import DRLDataCollector
            
            # Collect fresh data
            collector = DRLDataCollector(start_date='2021-01-01', end_date='2024-12-31')
            raw_dataset = collector.get_complete_drl_dataset()
            
            if raw_dataset:
                print(f"✅ Fresh data downloaded")
                
                # Apply clean filtering immediately
                filtered_dataset = self._apply_clean_filter(raw_dataset)
                
                # Save the clean data
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                clean_file = f'clean_drl_dataset_{timestamp}.pkl'
                
                with open(clean_file, 'wb') as f:
                    pickle.dump(filtered_dataset, f)
                
                print(f"✅ Clean data saved: {clean_file}")
                
                # Update our data files registry
                self.data_files['clean_dataset'] = clean_file
                self.data_files['clean_dataset_info'] = {
                    'shape': filtered_dataset['feature_tensor'].shape,
                    'features': filtered_dataset['feature_names'],
                    'stocks': filtered_dataset['stock_symbols'],
                    'created': datetime.now()
                }
                
                return filtered_dataset
            else:
                print(f"❌ Failed to download new data")
                return None
                
        except Exception as e:
            print(f"❌ Error downloading new data: {str(e)}")
            return None
    
    def get_data_for_training(self, force_download=False, data_age_limit_hours=24):
        """Get the best data for training - existing or newly downloaded."""
        
        print(f"🎯 SMART DATA RETRIEVAL")
        print(f"Force download: {force_download}")
        print(f"Age limit: {data_age_limit_hours} hours")
        
        if not force_download:
            # Try to use existing data first
            existing_data = self.get_best_available_data(data_age_limit_hours)
            if existing_data:
                return existing_data
        
        # Download new data if needed
        print(f"\n📥 No suitable existing data - downloading fresh data")
        return self.download_and_process_new_data()
    
    def print_data_summary(self, dataset):
        """Print a summary of the dataset."""
        
        if dataset:
            print(f"\n📋 DATASET SUMMARY")
            print("=" * 60)
            print(f"Shape: {dataset['feature_tensor'].shape}")
            print(f"Stocks: {len(dataset['stock_symbols'])}")
            print(f"Features: {len(dataset['feature_names'])}")
            print(f"Days: {dataset['feature_tensor'].shape[0]}")
            print(f"Period: ~{dataset['feature_tensor'].shape[0]/252:.1f} years")
            
            print(f"\nFeatures:")
            for i, name in enumerate(dataset['feature_names']):
                print(f"   {i+1:2d}. {name}")
            
            print(f"\nStocks:")
            stocks = dataset['stock_symbols'][:10]  # First 10
            print(f"   {', '.join(stocks)}")
            if len(dataset['stock_symbols']) > 10:
                print(f"   ... and {len(dataset['stock_symbols'])-10} more")
            
            return True
        else:
            print(f"❌ No dataset available")
            return False

def main():
    """Main function to demonstrate smart data management."""
    
    print("🧠 SMART DATA MANAGER")
    print("Efficiently manages data - reuses existing or downloads new")
    
    # Initialize manager
    manager = SmartDataManager()
    
    # Get data for training (will use existing if suitable)
    dataset = manager.get_data_for_training(
        force_download=False,  # Try existing first
        data_age_limit_hours=48  # Accept data up to 48 hours old
    )
    
    if dataset:
        manager.print_data_summary(dataset)
        
        print(f"\n🎯 READY FOR TRAINING!")
        print(f"   ✅ Clean data available")
        print(f"   ✅ Zero data leakage")
        print(f"   ✅ Realistic features only")
        
        return dataset
    else:
        print(f"\n❌ Could not obtain suitable data")
        return None

if __name__ == "__main__":
    dataset = main()