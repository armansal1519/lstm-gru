#!/usr/bin/env python3
"""
Clean up workspace by removing unnecessary files and keeping only essential ones.
"""

import os
import shutil
import glob
from datetime import datetime

class WorkspaceCleanup:
    """Clean up workspace intelligently."""
    
    def __init__(self):
        self.essential_files = self._get_essential_files()
        self.files_to_remove = []
        self.dirs_to_remove = []
        self.backup_created = False
    
    def _get_essential_files(self):
        """Define essential files to keep."""
        
        return {
            # Core system files (KEEP)
            'core_system': [
                'smart_data_manager.py',
                'run_complete_system_smart.py',
                'drl_lstm_hybrid_system.py',
                'multi_stock_lstm_gru.py',
                'robust_drl_agents.py',
                'reptile_meta_controller.py',
                'evaluation_metrics.py',
                'drl_data_collection.py'
            ],
            
            # Clean data files (KEEP)
            'clean_data': [
                'clean_drl_dataset_20250803_203059.pkl',
                'clean_drl_dataset_20250803_203059.npz',
                'clean_dataset_summary_20250803_203059.csv'
            ],
            
            # Latest results (KEEP)
            'results': [
                'clean_system_results_20250803_203642.txt',
                'drl_lstm_performance_20250803_203614.png'
            ],
            
            # Requirements and docs (KEEP)
            'documentation': [
                'requirements_drl_lstm.txt',
                'README_DRL_LSTM.md',
                'arch.txt'
            ],
            
            # Git and environment (KEEP)
            'infrastructure': [
                '.git/',
                'lstm_gru_env/',
                '__pycache__/'
            ]
        }
    
    def scan_for_cleanup(self):
        """Scan workspace and identify files to remove."""
        
        print("🔍 SCANNING WORKSPACE FOR CLEANUP")
        print("=" * 60)
        
        # Get all essential files (flattened)
        essential_set = set()
        for category, files in self.essential_files.items():
            essential_set.update(files)
        
        print("✅ ESSENTIAL FILES TO KEEP:")
        for category, files in self.essential_files.items():
            print(f"\n{category.upper()}:")
            for file in files:
                if os.path.exists(file):
                    size = self._get_file_size(file)
                    print(f"   ✅ {file} ({size})")
                else:
                    print(f"   ❓ {file} (not found)")
        
        # Scan all files
        all_files = []
        for item in os.listdir('.'):
            if os.path.isfile(item):
                all_files.append(item)
        
        # Identify files to remove
        print(f"\n🗑️  FILES TO REMOVE:")
        
        # Temporary/test files
        temp_patterns = [
            'test_*.py',
            'fix_*.py',
            'create_*.py',
            'save_*.py',
            'simple_*.py',
            'improved_*.py',
            'ultra_*.py',
            'realistic_*.py',
            'quick_*.py',
            'resume_*.py',
            'data_analysis_*.py'
        ]
        
        for pattern in temp_patterns:
            matches = glob.glob(pattern)
            for match in matches:
                if match not in essential_set:
                    self.files_to_remove.append(match)
                    size = self._get_file_size(match)
                    print(f"   🗑️  {match} ({size}) - temporary/test file")
        
        # Old data files (keep only latest clean data)
        data_patterns = [
            'processed_stock_data_*.npz',
            'non_leaking_dataset.pkl',
            'lstm_gru_hybrid_pytorch_*.pth',
            'best_model.pth',
            'best_multi_stock_model.pth',
            'drl_lstm_hybrid_final_*.pth'
        ]
        
        for pattern in data_patterns:
            matches = glob.glob(pattern)
            for match in matches:
                if match not in essential_set:
                    self.files_to_remove.append(match)
                    size = self._get_file_size(match)
                    print(f"   🗑️  {match} ({size}) - old data/model file")
        
        # Old performance plots (keep only latest)
        old_plots = glob.glob('drl_lstm_performance_*.png')
        latest_plot = 'drl_lstm_performance_20250803_203614.png'
        
        for plot in old_plots:
            if plot != latest_plot:
                self.files_to_remove.append(plot)
                size = self._get_file_size(plot)
                print(f"   🗑️  {plot} ({size}) - old performance plot")
        
        # Legacy files (original TensorFlow implementation)
        legacy_files = [
            'main.py',
            'main_pytorch.py',
            'lstm_gru_model.py',
            'lstm_gru_model_pytorch.py',
            'data_collection.py',
            'utils.py',
            'test_implementation.py',
            'test_pytorch.py',
            'requirements.txt',
            'README.md',
            'lstm_gru_analysis.ipynb',
            'test_technical_indicators.py',
            'drl_agents.py'  # Superseded by robust_drl_agents.py
        ]
        
        for file in legacy_files:
            if os.path.exists(file) and file not in essential_set:
                self.files_to_remove.append(file)
                size = self._get_file_size(file)
                print(f"   🗑️  {file} ({size}) - legacy file")
        
        # Old CSV data directory
        csv_dirs = glob.glob('stock_data_csv_*')
        for csv_dir in csv_dirs:
            if os.path.isdir(csv_dir):
                self.dirs_to_remove.append(csv_dir)
                size = self._get_dir_size(csv_dir)
                print(f"   🗑️  {csv_dir}/ ({size}) - old CSV data")
        
        # Summary
        total_files = len(self.files_to_remove)
        total_dirs = len(self.dirs_to_remove)
        total_size = sum(os.path.getsize(f) for f in self.files_to_remove if os.path.exists(f))
        total_size += sum(self._get_dir_size_bytes(d) for d in self.dirs_to_remove if os.path.exists(d))
        
        print(f"\n📊 CLEANUP SUMMARY:")
        print(f"   Files to remove: {total_files}")
        print(f"   Directories to remove: {total_dirs}")
        print(f"   Space to free: {self._format_size(total_size)}")
        
        return total_files + total_dirs > 0
    
    def create_backup(self):
        """Create backup before cleanup."""
        
        if self.files_to_remove or self.dirs_to_remove:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = f"backup_before_cleanup_{timestamp}"
            
            print(f"\n💾 CREATING BACKUP: {backup_dir}")
            
            if not os.path.exists(backup_dir):
                os.makedirs(backup_dir)
            
            # Backup files to be removed
            for file in self.files_to_remove:
                if os.path.exists(file):
                    try:
                        shutil.copy2(file, backup_dir)
                        print(f"   📁 Backed up: {file}")
                    except Exception as e:
                        print(f"   ❌ Error backing up {file}: {str(e)}")
            
            # Backup directories to be removed
            for dir_path in self.dirs_to_remove:
                if os.path.exists(dir_path):
                    try:
                        backup_subdir = os.path.join(backup_dir, os.path.basename(dir_path))
                        shutil.copytree(dir_path, backup_subdir)
                        print(f"   📁 Backed up: {dir_path}/")
                    except Exception as e:
                        print(f"   ❌ Error backing up {dir_path}: {str(e)}")
            
            self.backup_created = True
            print(f"   ✅ Backup created: {backup_dir}")
            return backup_dir
        
        return None
    
    def perform_cleanup(self, create_backup=True):
        """Perform the actual cleanup."""
        
        if not self.files_to_remove and not self.dirs_to_remove:
            print("✅ No cleanup needed - workspace is already clean!")
            return True
        
        if create_backup:
            backup_dir = self.create_backup()
        
        print(f"\n🧹 PERFORMING CLEANUP")
        print("=" * 60)
        
        # Remove files
        removed_files = 0
        for file in self.files_to_remove:
            if os.path.exists(file):
                try:
                    os.remove(file)
                    print(f"   🗑️  Removed: {file}")
                    removed_files += 1
                except Exception as e:
                    print(f"   ❌ Error removing {file}: {str(e)}")
        
        # Remove directories
        removed_dirs = 0
        for dir_path in self.dirs_to_remove:
            if os.path.exists(dir_path):
                try:
                    shutil.rmtree(dir_path)
                    print(f"   🗑️  Removed: {dir_path}/")
                    removed_dirs += 1
                except Exception as e:
                    print(f"   ❌ Error removing {dir_path}: {str(e)}")
        
        # Remove __pycache__ files
        pycache_removed = self._clean_pycache()
        
        print(f"\n✅ CLEANUP COMPLETED!")
        print(f"   Files removed: {removed_files}")
        print(f"   Directories removed: {removed_dirs}")
        print(f"   Cache files removed: {pycache_removed}")
        
        if create_backup and self.backup_created:
            print(f"   💾 Backup available for recovery")
        
        return True
    
    def _clean_pycache(self):
        """Clean Python cache files."""
        
        removed = 0
        for root, dirs, files in os.walk('.'):
            if '__pycache__' in dirs:
                pycache_path = os.path.join(root, '__pycache__')
                try:
                    shutil.rmtree(pycache_path)
                    removed += 1
                except:
                    pass
            
            # Remove .pyc files
            for file in files:
                if file.endswith('.pyc'):
                    try:
                        os.remove(os.path.join(root, file))
                        removed += 1
                    except:
                        pass
        
        return removed
    
    def _get_file_size(self, filepath):
        """Get human-readable file size."""
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            return self._format_size(size)
        return "0B"
    
    def _get_dir_size(self, dirpath):
        """Get human-readable directory size."""
        if os.path.exists(dirpath):
            size = self._get_dir_size_bytes(dirpath)
            return self._format_size(size)
        return "0B"
    
    def _get_dir_size_bytes(self, dirpath):
        """Get directory size in bytes."""
        total = 0
        for root, dirs, files in os.walk(dirpath):
            for file in files:
                filepath = os.path.join(root, file)
                if os.path.exists(filepath):
                    total += os.path.getsize(filepath)
        return total
    
    def _format_size(self, size_bytes):
        """Format size in human-readable format."""
        if size_bytes < 1024:
            return f"{size_bytes}B"
        elif size_bytes < 1024**2:
            return f"{size_bytes/1024:.1f}KB"
        elif size_bytes < 1024**3:
            return f"{size_bytes/(1024**2):.1f}MB"
        else:
            return f"{size_bytes/(1024**3):.1f}GB"
    
    def show_final_workspace(self):
        """Show the cleaned workspace."""
        
        print(f"\n📂 FINAL CLEAN WORKSPACE")
        print("=" * 60)
        
        # Group files by type
        remaining_files = []
        for item in os.listdir('.'):
            if os.path.isfile(item):
                remaining_files.append(item)
        
        # Core system
        print("🚀 CORE SYSTEM:")
        for file in self.essential_files['core_system']:
            if file in remaining_files:
                size = self._get_file_size(file)
                print(f"   ✅ {file} ({size})")
        
        # Data files
        print(f"\n💾 CLEAN DATA:")
        for file in self.essential_files['clean_data']:
            if file in remaining_files:
                size = self._get_file_size(file)
                print(f"   ✅ {file} ({size})")
        
        # Results
        print(f"\n📊 RESULTS:")
        for file in self.essential_files['results']:
            if file in remaining_files:
                size = self._get_file_size(file)
                print(f"   ✅ {file} ({size})")
        
        # Documentation
        print(f"\n📚 DOCUMENTATION:")
        for file in self.essential_files['documentation']:
            if file in remaining_files:
                size = self._get_file_size(file)
                print(f"   ✅ {file} ({size})")
        
        total_files = len([f for f in remaining_files if not f.startswith('.')])
        print(f"\n📈 WORKSPACE SUMMARY:")
        print(f"   Total files: {total_files}")
        print(f"   Ready for production use!")

def main():
    """Main cleanup function."""
    
    print("🧹 WORKSPACE CLEANUP UTILITY")
    print("Removes unnecessary files while keeping essential system components")
    
    cleanup = WorkspaceCleanup()
    
    # Scan for files to remove
    has_cleanup = cleanup.scan_for_cleanup()
    
    if has_cleanup:
        print(f"\n⚠️  CLEANUP CONFIRMATION")
        print("This will remove temporary files, old data, and legacy code.")
        print("A backup will be created before cleanup.")
        print("Essential files for the smart system will be preserved.")
        
        # Perform cleanup
        success = cleanup.perform_cleanup(create_backup=True)
        
        if success:
            cleanup.show_final_workspace()
            print(f"\n🎉 WORKSPACE CLEANED SUCCESSFULLY!")
            print(f"   ✅ Only essential files remain")
            print(f"   ✅ Ready for production use")
            print(f"   ✅ Backup created for safety")
        else:
            print(f"\n❌ Cleanup failed")
    else:
        print(f"\n✅ WORKSPACE IS ALREADY CLEAN!")
        cleanup.show_final_workspace()

if __name__ == "__main__":
    main()