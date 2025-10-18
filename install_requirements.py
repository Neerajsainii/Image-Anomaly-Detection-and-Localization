#!/usr/bin/env python3
"""
Install Required Packages for FastProtoAD

This script installs all necessary packages for running FastProtoAD.
"""

import subprocess
import sys

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")

def main():
    """Install all required packages."""
    print("🚀 Installing required packages for FastProtoAD...")
    
    # Core packages
    packages = [
        "efficientnet-pytorch",
        "torch",
        "torchvision",
        "numpy",
        "matplotlib",
        "Pillow",
        "tqdm",
        "scikit-learn",
        "pandas",
        "seaborn"
    ]
    
    for package in packages:
        print(f"📦 Installing {package}...")
        install_package(package)
    
    print("\n✅ All packages installed successfully!")
    print("🎯 You can now run FastProtoAD training scripts!")

if __name__ == "__main__":
    main() 