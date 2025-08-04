#!/usr/bin/env python3
"""
One-line installation script for Enhanced FinRL System
"""

import subprocess
import sys
import os

def install_finrl_system():
    """Install all dependencies with proper TA-Lib handling."""
    
    print("🚀 INSTALLING ENHANCED FINRL SYSTEM")
    print("=" * 50)
    
    # Core packages (without problematic TA-Lib)
    core_packages = [
        "finrl>=0.3.6",
        "stable-baselines3>=2.0.0", 
        "torch>=2.0.0",
        "yfinance>=0.2.18",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "gymnasium>=0.28.0",
        "tensorboard>=2.13.0",
        "tqdm>=4.65.0",
        "jupyter>=1.0.0"
    ]
    
    try:
        print("📦 Installing core packages...")
        cmd = [sys.executable, "-m", "pip", "install"] + core_packages
        subprocess.run(cmd, check=True)
        print("✅ Core packages installed successfully!")
        
        # Try to install TA-Lib (optional)
        print("\n📊 Attempting to install TA-Lib...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "TA-Lib"], check=True)
            print("✅ TA-Lib installed successfully!")
        except:
            print("⚠️  TA-Lib installation failed - using alternative indicators")
            print("   System will work without TA-Lib")
        
        print("\n🎉 Installation completed!")
        print("Run: python improved_finrl_implementation.py")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Installation failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    install_finrl_system()