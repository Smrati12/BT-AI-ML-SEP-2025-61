# Installation Guide

## BT-AI-ML-SEP-2025-151 Assignment

### Quick Start (Recommended)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/BT-AI-ML-SEP-2025-151.git
   cd BT-AI-ML-SEP-2025-151
   ```

2. **Run automated setup**:
   ```bash
   python setup_environment.py
   ```

3. **Run complete analysis**:
   ```bash
   python run_all_analyses.py
   ```

---

## Manual Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (for cloning)

### Step-by-Step Installation

1. **Check Python version**:
   ```bash
   python --version
   # Should show Python 3.8 or higher
   ```

2. **Clone repository**:
   ```bash
   git clone https://github.com/your-username/BT-AI-ML-SEP-2025-151.git
   cd BT-AI-ML-SEP-2025-151
   ```

3. **Create virtual environment** (optional but recommended):
   ```bash
   python -m venv ml_assignment
   source ml_assignment/bin/activate  # On Windows: ml_assignment\Scripts\activate
   ```

4. **Install requirements**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Verify installation**:
   ```bash
   python -c "import pandas, numpy, sklearn, xgboost; print('All packages installed successfully!')"
   ```

---

## Running the Analysis

### Option 1: Complete Analysis (All Tasks)
```bash
python run_all_analyses.py
```

### Option 2: Individual Tasks
```bash
# Task 1: Titanic Classification
python run_titanic_analysis.py

# Task 2: House Prices Regression
python run_house_prices_analysis.py
```

### Option 3: Jupyter Notebooks
```bash
jupyter notebook
# Then navigate to the .ipynb files in each task folder
```

### Option 4: Direct Script Execution
```bash
# Titanic Analysis
cd Task1_Titanic_Classification
python titanic_complete_analysis.py

# House Prices Analysis
cd Task2_HousePrices
python house_prices_complete_analysis.py
```

---

## Troubleshooting

### Common Issues

#### 1. Python Version Issues
```bash
# Check Python version
python --version

# If version is too old, install newer Python:
# Windows: Download from python.org
# macOS: brew install python@3.10
# Ubuntu: sudo apt update && sudo apt install python3.10
```

#### 2. Package Installation Issues
```bash
# Upgrade pip first
pip install --upgrade pip

# Install with force reinstall
pip install -r requirements.txt --force-reinstall

# Install specific problematic packages
pip install pandas numpy scikit-learn matplotlib seaborn xgboost
```

#### 3. XGBoost Installation Issues
```bash
# For Windows
pip install xgboost

# For macOS with M1/M2 chips
conda install xgboost

# Alternative method
pip install xgboost --no-cache-dir
```

#### 4. Matplotlib Display Issues
```bash
# For headless systems
export MPLBACKEND=Agg

# For WSL/Linux without display
sudo apt-get install python3-tk
```

#### 5. Jupyter Notebook Issues
```bash
# Install jupyter kernel
python -m ipykernel install --user --name=ml_assignment

# Start jupyter
jupyter notebook --ip=0.0.0.0 --no-browser
```

### Dataset Issues

If datasets are missing:
1. Check that you're in the correct directory
2. Verify the folder structure matches the README
3. Download datasets from Kaggle if needed:
   - [Titanic Dataset](https://www.kaggle.com/competitions/titanic)
   - [House Prices Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

---

## System Requirements

### Minimum Requirements
- **Python**: 3.8+
- **RAM**: 4GB
- **Storage**: 1GB free space
- **OS**: Windows 10, macOS 10.14+, or Linux

### Recommended Requirements
- **Python**: 3.10+
- **RAM**: 8GB+
- **Storage**: 2GB free space
- **CPU**: Multi-core processor

---

## Package Versions

The project is tested with these package versions:

```
pandas==2.1.4
numpy==1.24.4
matplotlib==3.8.2
seaborn==0.13.0
scikit-learn==1.3.2
xgboost==2.0.3
jupyter==1.0.0
ipykernel==6.27.1
plotly==5.17.0
scipy==1.11.4
```

---

## Environment Setup Verification

Run this command to verify everything is working:

```bash
python -c "
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import xgboost as xgb
import os

print('✅ All packages imported successfully!')
print(f'✅ Pandas version: {pd.__version__}')
print(f'✅ NumPy version: {np.__version__}')
print(f'✅ Scikit-learn version: {sklearn.__version__}')
print(f'✅ XGBoost version: {xgb.__version__}')

# Check datasets
datasets = [
    'Task1_Titanic_Classification/datasets/train.csv',
    'Task2_HousePrices/datasets/train.csv'
]

for dataset in datasets:
    if os.path.exists(dataset):
        print(f'✅ Dataset found: {dataset}')
    else:
        print(f'❌ Dataset missing: {dataset}')

print('🚀 Ready to run analysis!')
"
```

---

## Getting Help

If you encounter issues:

1. **Check the error message** - often contains the solution
2. **Run the setup script**: `python setup_environment.py`
3. **Check Python and package versions**
4. **Try installing packages individually**
5. **Use virtual environment** to avoid conflicts
6. **Check system requirements**

---

## Alternative Installation Methods

### Using Conda
```bash
# Create conda environment
conda create -n ml_assignment python=3.10
conda activate ml_assignment

# Install packages
conda install pandas numpy matplotlib seaborn scikit-learn jupyter scipy
conda install -c conda-forge xgboost

# Run analysis
python run_all_analyses.py
```

### Using Docker (Advanced)
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "run_all_analyses.py"]
```

---

*For detailed project information, see [README.md](README.md)*
