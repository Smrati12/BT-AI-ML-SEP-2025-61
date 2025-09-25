#!/usr/bin/env python3
"""
Quick execution script for Titanic Classification Analysis
Run this script to execute the complete Titanic survival prediction analysis
"""

import os
import sys

def main():
    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION - COMPLETE ANALYSIS")
    print("=" * 60)
    print()
    
    # Check if we're in the right directory
    if not os.path.exists('Task1_Titanic_Classification'):
        print("❌ Error: Task1_Titanic_Classification directory not found!")
        print("Please run this script from the project root directory.")
        return
    
    # Change to Task1 directory
    original_dir = os.getcwd()
    os.chdir('Task1_Titanic_Classification')
    
    try:
        # Import and run the analysis
        print("🚀 Starting Titanic Classification Analysis...")
        print("📊 This will perform:")
        print("   • Data loading and exploration")
        print("   • Exploratory Data Analysis (EDA)")
        print("   • Feature engineering")
        print("   • Model training (Logistic Regression, Decision Tree, Random Forest)")
        print("   • Model evaluation and comparison")
        print("   • Submission file generation")
        print()
        
        # Run the complete analysis
        import titanic_complete_analysis
        titanic_complete_analysis.main()
        
        print()
        print("✅ Analysis completed successfully!")
        print("📁 Generated files:")
        print("   • titanic_submission.csv")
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
