#!/usr/bin/env python3
"""
Quick execution script for House Prices Regression Analysis
Run this script to execute the complete house prices prediction analysis
"""

import os
import sys

def main():
    print("=" * 60)
    print("HOUSE PRICES PREDICTION - COMPLETE ANALYSIS")
    print("=" * 60)
    print()
    
    # Check if we're in the right directory
    if not os.path.exists('Task2_HousePrices'):
        print("❌ Error: Task2_HousePrices directory not found!")
        print("Please run this script from the project root directory.")
        return
    
    # Change to Task2 directory
    original_dir = os.getcwd()
    os.chdir('Task2_HousePrices')
    
    try:
        # Import and run the analysis
        print("🚀 Starting House Prices Regression Analysis...")
        print("📊 This will perform:")
        print("   • Data loading and exploration")
        print("   • Target variable analysis")
        print("   • Exploratory Data Analysis (EDA)")
        print("   • Advanced feature engineering")
        print("   • Model training (Linear, Ridge, Lasso, Random Forest, XGBoost)")
        print("   • Cross-validation and model comparison")
        print("   • Submission file generation")
        print()
        
        # Run the complete analysis
        import house_prices_complete_analysis
        house_prices_complete_analysis.main()
        
        print()
        print("✅ Analysis completed successfully!")
        print("📁 Generated files:")
        print("   • house_prices_submission.csv")
        print("   • Various visualization plots (.png files)")
        
    except ImportError as e:
        print(f"❌ Error importing analysis module: {e}")
        print("Please ensure all required packages are installed:")
        print("pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
    
    finally:
        # Return to original directory
        os.chdir(original_dir)

if __name__ == "__main__":
    main()
