#!/usr/bin/env python3
"""
Environment Setup Script for AI/ML Assignment
This script helps set up the Python environment and verify all dependencies
"""

import sys
import subprocess
import pkg_resources
import os

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Current Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("   ✅ Python version is compatible")
        return True
    else:
        print("   ❌ Python 3.8 or higher is required")
        return False

def install_requirements():
    """Install required packages from requirements.txt"""
    print("\n📦 Installing required packages...")
    
    if not os.path.exists('requirements.txt'):
        print("   ❌ requirements.txt not found!")
        return False
    
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("   ✅ All packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Error installing packages: {e}")
        return False

def verify_packages():
    """Verify that all required packages are installed and working"""
    print("\n🔍 Verifying installed packages...")
    
    required_packages = [
        'pandas',
        'numpy', 
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'xgboost',
        'jupyter',
        'scipy'
    ]
    
    all_packages_ok = True
    
    for package in required_packages:
        try:
            if package == 'scikit-learn':
                __import__('sklearn')
                print(f"   ✅ {package} - OK")
            else:
                __import__(package)
                print(f"   ✅ {package} - OK")
        except ImportError:
            print(f"   ❌ {package} - NOT FOUND")
            all_packages_ok = False
    
    return all_packages_ok

def check_datasets():
    """Check if datasets are available"""
    print("\n📊 Checking datasets...")
    
    datasets = [
        'Task1_Titanic_Classification/datasets/train.csv',
        'Task1_Titanic_Classification/datasets/test.csv',
        'Task1_Titanic_Classification/datasets/gender_submission.csv',
        'Task2_HousePrices/datasets/train.csv',
        'Task2_HousePrices/datasets/test.csv',
        'Task2_HousePrices/datasets/data_description.txt'
    ]
    
    all_datasets_ok = True
    
    for dataset in datasets:
        if os.path.exists(dataset):
            print(f"   ✅ {dataset} - Found")
        else:
            print(f"   ❌ {dataset} - Missing")
            all_datasets_ok = False
    
    return all_datasets_ok

def test_basic_functionality():
    """Test basic functionality of key libraries"""
    print("\n🧪 Testing basic functionality...")
    
    try:
        # Test pandas
        import pandas as pd
        df = pd.DataFrame({'test': [1, 2, 3]})
        print("   ✅ Pandas - Basic operations work")
        
        # Test numpy
        import numpy as np
        arr = np.array([1, 2, 3])
        print("   ✅ NumPy - Basic operations work")
        
        # Test sklearn
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        print("   ✅ Scikit-learn - Model import works")
        
        # Test matplotlib
        import matplotlib.pyplot as plt
        plt.figure()
        plt.close()
        print("   ✅ Matplotlib - Plotting works")
        
        # Test seaborn
        import seaborn as sns
        print("   ✅ Seaborn - Import works")
        
        # Test XGBoost
        import xgboost as xgb
        print("   ✅ XGBoost - Import works")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error in functionality test: {e}")
        return False

def create_jupyter_config():
    """Create basic Jupyter configuration"""
    print("\n📓 Setting up Jupyter configuration...")
    
    try:
        # Try to create jupyter config directory if it doesn't exist
        jupyter_dir = os.path.expanduser('~/.jupyter')
        if not os.path.exists(jupyter_dir):
            os.makedirs(jupyter_dir)
        
        print("   ✅ Jupyter configuration ready")
        return True
        
    except Exception as e:
        print(f"   ⚠️  Could not setup Jupyter config: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 AI/ML ASSIGNMENT ENVIRONMENT SETUP")
    print("📋 Registration Number: 151")
    print("=" * 50)
    
    success_checks = []
    
    # Check Python version
    success_checks.append(check_python_version())
    
    # Install requirements
    success_checks.append(install_requirements())
    
    # Verify packages
    success_checks.append(verify_packages())
    
    # Check datasets
    success_checks.append(check_datasets())
    
    # Test functionality
    success_checks.append(test_basic_functionality())
    
    # Setup Jupyter
    create_jupyter_config()
    
    # Final summary
    print("\n" + "=" * 50)
    print("📋 SETUP SUMMARY")
    print("=" * 50)
    
    if all(success_checks):
        print("🎉 ENVIRONMENT SETUP COMPLETED SUCCESSFULLY!")
        print("\n✅ All checks passed. You're ready to run the analysis!")
        print("\n🚀 Next steps:")
        print("   1. Run complete analysis: python run_all_analyses.py")
        print("   2. Or run individual tasks:")
        print("      • Titanic: python run_titanic_analysis.py")
        print("      • House Prices: python run_house_prices_analysis.py")
        print("   3. Or use Jupyter notebooks:")
        print("      • jupyter notebook")
        print("      • Open Task1_Titanic_Classification/titanic_analysis.ipynb")
        print("      • Open Task2_HousePrices/house_prices_analysis.ipynb")
    else:
        print("⚠️  SETUP COMPLETED WITH SOME ISSUES")
        print("\n❌ Some checks failed. Please review the output above.")
        print("💡 Common solutions:")
        print("   • Ensure Python 3.8+ is installed")
        print("   • Run: pip install --upgrade pip")
        print("   • Run: pip install -r requirements.txt --force-reinstall")
        print("   • Check that datasets are in the correct directories")
    
    print("\n📚 For detailed instructions, see README.md")
    print("🔗 GitHub: BT-AI-ML-SEP-2025-151")

if __name__ == "__main__":
    main()
