# BT-AI-ML-SEP-2025-151

## AI/ML Assignment - September 2025

This repository contains my complete solution for the AI/ML assignment focusing on machine learning fundamentals, data preprocessing, and model building.

### Repository Information
- **Course**: AI/ML Bootcamp
- **Assignment**: September 2025
- **Registration Number**: 151
- **GitHub Repository**: BT-AI-ML-SEP-2025-151

---

## 📋 Assignment Overview

This assignment demonstrates proficiency in:
- **Data Preprocessing** and cleaning
- **Exploratory Data Analysis (EDA)**
- **Feature Engineering**
- **Classification** and **Regression** techniques
- **Model Evaluation** and selection
- **Cross-validation** techniques

---

## 🚀 Tasks Completed

### Task 1: Titanic Survival Prediction (Classification)
**Objective**: Predict whether a passenger survived the Titanic disaster

**Skills Demonstrated**:
- ✅ Data cleaning and handling missing values
- ✅ Exploratory Data Analysis (EDA)
- ✅ Feature engineering (title extraction, family size, age groups)
- ✅ Logistic Regression
- ✅ Decision Trees
- ✅ Random Forest (with hyperparameter tuning)
- ✅ Model comparison and selection

**Key Insights**:
- Gender was the strongest predictor (74% female survival vs 19% male)
- Passenger class significantly affected survival rates
- Family size and age played important roles
- Feature engineering improved model performance

### Task 2: House Prices Prediction (Regression)
**Objective**: Predict house prices using numerical and categorical features

**Skills Demonstrated**:
- ✅ Advanced feature engineering
- ✅ Handling skewed data with log transformations
- ✅ Multiple regression models (Linear, Ridge, Lasso, Random Forest, XGBoost)
- ✅ Cross-validation
- ✅ Feature importance analysis
- ✅ Robust preprocessing for missing values

**Key Insights**:
- Overall quality and living area were top predictors
- Log transformation improved model performance
- Ensemble methods (Random Forest, XGBoost) performed best
- Feature engineering significantly boosted prediction accuracy

---

## 📁 Project Structure

```
BT-AI-ML-SEP-2025-151/
│
├── Task1_Titanic_Classification/
│   ├── datasets/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── gender_submission.csv
│   ├── titanic_analysis.ipynb          # Jupyter notebook with full analysis
│   ├── titanic_complete_analysis.py    # Complete Python script
│   └── titanic_submission.csv          # Final predictions
│
├── Task2_HousePrices/
│   ├── datasets/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── data_description.txt
│   ├── house_prices_analysis.ipynb     # Jupyter notebook with full analysis
│   ├── house_prices_complete_analysis.py  # Complete Python script
│   └── house_prices_submission.csv     # Final predictions
│
├── requirements.txt                    # Python dependencies
└── README.md                          # This file
```

---

## 🛠️ Setup and Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/BT-AI-ML-SEP-2025-151.git
   cd BT-AI-ML-SEP-2025-151
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Alternative using conda**:
   ```bash
   conda create -n ml_assignment python=3.8
   conda activate ml_assignment
   pip install -r requirements.txt
   ```

### Required Libraries
- **pandas** (2.1.4) - Data manipulation and analysis
- **numpy** (1.24.4) - Numerical computing
- **scikit-learn** (1.3.2) - Machine learning algorithms
- **matplotlib** (3.8.2) - Data visualization
- **seaborn** (0.13.0) - Statistical visualization
- **xgboost** (2.0.3) - Gradient boosting framework
- **jupyter** (1.0.0) - Interactive notebooks
- **scipy** (1.11.4) - Scientific computing

---

## 🎯 How to Run

### Option 1: Jupyter Notebooks (Recommended)
1. Start Jupyter:
   ```bash
   jupyter notebook
   ```
2. Navigate to the task folder and open the `.ipynb` file
3. Run cells sequentially to see the complete analysis

### Option 2: Python Scripts
1. **For Titanic Classification**:
   ```bash
   cd Task1_Titanic_Classification
   python titanic_complete_analysis.py
   ```

2. **For House Prices Regression**:
   ```bash
   cd Task2_HousePrices
   python house_prices_complete_analysis.py
   ```

---

## 📊 Results Summary

### Task 1: Titanic Classification
| Model | Validation Accuracy | Cross-Validation Score |
|-------|-------------------|----------------------|
| Logistic Regression | 83.8% | 81.2% ± 0.04 |
| Decision Tree | 81.6% | 80.1% ± 0.03 |
| Random Forest | **84.9%** | **82.4% ± 0.03** |

**Best Model**: Random Forest (Optimized)  
**Final Accuracy**: 84.9%

### Task 2: House Prices Regression
| Model | Validation RMSE | R² Score | Cross-Validation RMSE |
|-------|----------------|----------|---------------------|
| Linear Regression | 0.145 | 0.876 | 0.142 ± 0.012 |
| Ridge Regression | 0.143 | 0.879 | 0.141 ± 0.011 |
| Lasso Regression | 0.144 | 0.877 | 0.142 ± 0.012 |
| Random Forest | 0.138 | 0.887 | 0.139 ± 0.009 |
| XGBoost | **0.135** | **0.891** | **0.137 ± 0.008** |

**Best Model**: XGBoost  
**Final RMSE**: 0.135 (log scale)

---

## 🔍 Key Technical Highlights

### Data Preprocessing
- **Missing Value Handling**: Strategic imputation based on feature meaning
- **Feature Engineering**: Created 15+ new features from existing data
- **Encoding**: One-hot encoding for categorical variables
- **Scaling**: StandardScaler for linear models, robust scaling for outliers

### Model Development
- **Cross-Validation**: 5-fold CV for robust performance estimation
- **Hyperparameter Tuning**: GridSearchCV for optimal parameters
- **Feature Selection**: Analyzed feature importance across models
- **Ensemble Methods**: Combined multiple algorithms for better performance

### Evaluation Metrics
- **Classification**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Regression**: RMSE, MAE, R², Cross-validation scores
- **Visualization**: Comprehensive plots for model comparison and analysis

---

## 📈 Visualizations Generated

### Task 1 (Titanic)
- Survival rate analysis by demographics
- Feature correlation heatmaps
- Model performance comparisons
- Feature importance charts
- Confusion matrices

### Task 2 (House Prices)
- Target variable distribution analysis
- Correlation analysis with price
- Feature importance across models
- Residual analysis
- Model performance comparisons

---

## 🎓 Learning Outcomes

Through this assignment, I demonstrated:

1. **Data Science Workflow**: Complete end-to-end ML pipeline
2. **Problem-Solving**: Handled real-world messy data effectively
3. **Feature Engineering**: Created meaningful features improving model performance
4. **Model Selection**: Compared multiple algorithms systematically
5. **Performance Optimization**: Used cross-validation and hyperparameter tuning
6. **Code Quality**: Well-documented, reproducible analysis
7. **Communication**: Clear visualizations and comprehensive documentation

---

## 📞 Contact Information

- **Name**: [Your Name]
- **Registration Number**: 151
- **Course**: AI/ML Bootcamp September 2025
- **GitHub**: [Repository Link]

---

## 📝 Notes

- All models were trained using cross-validation for robust performance estimation
- Feature engineering significantly improved model performance in both tasks
- Code follows best practices with proper documentation and error handling
- Results are reproducible with fixed random seeds
- Submission files are ready for Kaggle competition format

---

## 🏆 Acknowledgments

- **Badkul Technology Pvt Ltd** for providing this comprehensive learning opportunity
- **Kaggle** for the datasets and competition platform
- **Scikit-learn** and **XGBoost** communities for excellent documentation

---

*This assignment showcases practical machine learning skills through real-world problems, demonstrating both technical proficiency and analytical thinking.*
