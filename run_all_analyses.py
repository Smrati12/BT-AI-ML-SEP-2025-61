#!/usr/bin/env python3
"""
Complete Analysis Runner
Execute both Titanic Classification and House Prices Regression analyses
"""

import os
import sys
import time

def run_analysis(script_name, task_name):
    """Run an analysis script and measure execution time"""
    print(f"\n{'='*60}")
    print(f"RUNNING {task_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Import and execute the script
        if script_name == "titanic":
            import run_titanic_analysis
            run_titanic_analysis.main()
        elif script_name == "house_prices":
            import run_house_prices_analysis
            run_house_prices_analysis.main()
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"\n✅ {task_name} completed in {execution_time:.2f} seconds")
        return True
        
    except Exception as e:
        print(f"\n❌ Error in {task_name}: {e}")
        return False

def main():
    print("🚀 AI/ML ASSIGNMENT - COMPLETE ANALYSIS RUNNER")
    print("📋 Registration Number: 151")
    print("📅 September 2025")
    print()
    print("This script will run both Task 1 and Task 2 analyses:")
    print("1. 🚢 Titanic Survival Prediction (Classification)")
    print("2. 🏠 House Prices Prediction (Regression)")
    print()
    
    # Check prerequisites
    print("🔍 Checking prerequisites...")
    
    required_dirs = ['Task1_Titanic_Classification', 'Task2_HousePrices']
    for directory in required_dirs:
        if not os.path.exists(directory):
            print(f"❌ Error: {directory} directory not found!")
            print("Please run this script from the project root directory.")
            return
    
    if not os.path.exists('requirements.txt'):
        print("⚠️  Warning: requirements.txt not found!")
    
    print("✅ Prerequisites check passed!")
    
    # Ask for user confirmation
    print("\n" + "="*60)
    response = input("🚀 Ready to start analysis? This may take a few minutes. (y/n): ").lower().strip()
    
    if response not in ['y', 'yes']:
        print("❌ Analysis cancelled by user.")
        return
    
    total_start_time = time.time()
    
    # Run Task 1: Titanic Classification
    task1_success = run_analysis("titanic", "TASK 1: TITANIC CLASSIFICATION")
    
    # Run Task 2: House Prices Regression
    task2_success = run_analysis("house_prices", "TASK 2: HOUSE PRICES REGRESSION")
    
    # Summary
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    
    print(f"\n{'='*60}")
    print("📊 ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"📅 Completed on: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏱️  Total execution time: {total_time:.2f} seconds")
    print()
    print("📁 GENERATED FILES:")
    
    # List generated files
    task1_files = [
        "Task1_Titanic_Classification/titanic_submission.csv",
        "Task1_Titanic_Classification/survival_overview.png",
        "Task1_Titanic_Classification/survival_by_categories.png",
        "Task1_Titanic_Classification/feature_importance.png",
        "Task1_Titanic_Classification/model_comparison.png"
    ]
    
    task2_files = [
        "Task2_HousePrices/house_prices_submission.csv",
        "Task2_HousePrices/target_analysis.png",
        "Task2_HousePrices/top_correlations.png",
        "Task2_HousePrices/correlation_heatmap.png",
        "Task2_HousePrices/categorical_analysis.png",
        "Task2_HousePrices/regression_feature_importance.png",
        "Task2_HousePrices/regression_model_comparison.png"
    ]
    
    print("\n🚢 Task 1 - Titanic Classification:")
    for file_path in task1_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} (not found)")
    
    print("\n🏠 Task 2 - House Prices Regression:")
    for file_path in task2_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} (not found)")
    
    # Final status
    print(f"\n{'='*60}")
    if task1_success and task2_success:
        print("🎉 ALL ANALYSES COMPLETED SUCCESSFULLY!")
        print("📤 Ready for submission to GitHub repository")
        print("🔗 Repository: BT-AI-ML-SEP-2025-151")
    else:
        print("⚠️  Some analyses encountered issues. Please check the output above.")
    
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
