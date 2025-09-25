#!/usr/bin/env python3
"""
Task 2: House Prices Prediction
Complete Analysis Script

This script demonstrates:
- Feature engineering
- Regression models (Linear Regression, Random Forest, XGBoost)
- Cross-validation
- Advanced data preprocessing techniques
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import xgboost as xgb
from scipy import stats
from scipy.stats import skew
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Load and perform initial exploration of the house prices dataset"""
    print("=== LOADING AND EXPLORING DATA ===")
    
    # Load datasets
    train_df = pd.read_csv('datasets/train.csv')
    test_df = pd.read_csv('datasets/test.csv')
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    # Display basic info
    print("\n=== TRAINING DATA INFO ===")
    print(train_df.info())
    
    print("\n=== TARGET VARIABLE STATISTICS ===")
    print(train_df['SalePrice'].describe())
    
    # Missing values analysis
    print("\n=== MISSING VALUES ANALYSIS ===")
    missing_train = train_df.isnull().sum()
    missing_train_pct = (missing_train / len(train_df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_train,
        'Percentage': missing_train_pct
    })
    print("Top 20 features with missing values:")
    print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False).head(20))
    
    return train_df, test_df

def perform_target_analysis(train_df):
    """Analyze the target variable (SalePrice)"""
    print("\n=== TARGET VARIABLE ANALYSIS ===")
    
    plt.figure(figsize=(15, 5))
    
    # Distribution of SalePrice
    plt.subplot(1, 3, 1)
    plt.hist(train_df['SalePrice'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('SalePrice Distribution')
    plt.xlabel('Sale Price')
    plt.ylabel('Frequency')
    
    # Log-transformed distribution
    plt.subplot(1, 3, 2)
    log_prices = np.log(train_df['SalePrice'])
    plt.hist(log_prices, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.title('Log(SalePrice) Distribution')
    plt.xlabel('Log(Sale Price)')
    plt.ylabel('Frequency')
    
    # Q-Q plot
    plt.subplot(1, 3, 3)
    stats.probplot(log_prices, dist="norm", plot=plt)
    plt.title('Q-Q Plot of Log(SalePrice)')
    
    plt.tight_layout()
    plt.savefig('target_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Statistical analysis
    print(f"SalePrice statistics:")
    print(f"Mean: ${train_df['SalePrice'].mean():,.2f}")
    print(f"Median: ${train_df['SalePrice'].median():,.2f}")
    print(f"Standard deviation: ${train_df['SalePrice'].std():,.2f}")
    print(f"Skewness: {skew(train_df['SalePrice']):.3f}")
    print(f"Log(SalePrice) skewness: {skew(log_prices):.3f}")

def perform_eda(train_df):
    """Perform comprehensive Exploratory Data Analysis"""
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    
    # Correlation with target variable
    numerical_features = train_df.select_dtypes(include=[np.number]).columns
    correlations = train_df[numerical_features].corr()['SalePrice'].sort_values(ascending=False)
    
    print("\n=== TOP 10 FEATURES CORRELATED WITH SALE PRICE ===")
    print(correlations.head(11)[1:])  # Exclude SalePrice itself
    
    print("\n=== BOTTOM 10 FEATURES CORRELATED WITH SALE PRICE ===")
    print(correlations.tail(10))
    
    # Visualize top correlations
    plt.figure(figsize=(15, 10))
    
    # Top correlated features
    top_features = correlations.head(11)[1:6].index  # Top 5 excluding SalePrice
    for i, feature in enumerate(top_features):
        plt.subplot(2, 3, i+1)
        plt.scatter(train_df[feature], train_df['SalePrice'], alpha=0.6)
        plt.xlabel(feature)
        plt.ylabel('SalePrice')
        plt.title(f'{feature} vs SalePrice (r={correlations[feature]:.3f})')
        
        # Add trend line
        z = np.polyfit(train_df[feature].dropna(), 
                      train_df.loc[train_df[feature].notna(), 'SalePrice'], 1)
        p = np.poly1d(z)
        plt.plot(train_df[feature].dropna(), p(train_df[feature].dropna()), "r--", alpha=0.8)
    
    plt.tight_layout()
    plt.savefig('top_correlations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Correlation heatmap
    plt.figure(figsize=(12, 10))
    top_corr_features = correlations.head(16).index  # Top 15 + SalePrice
    correlation_matrix = train_df[top_corr_features].corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix - Top Features')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Categorical features analysis
    analyze_categorical_features(train_df)

def analyze_categorical_features(train_df):
    """Analyze categorical features and their relationship with SalePrice"""
    print("\n=== CATEGORICAL FEATURES ANALYSIS ===")
    
    categorical_features = train_df.select_dtypes(include=['object']).columns
    important_categorical = ['Neighborhood', 'OverallQual', 'ExterQual', 'BsmtQual', 'KitchenQual']
    
    plt.figure(figsize=(20, 12))
    
    for i, feature in enumerate(important_categorical):
        if feature in train_df.columns:
            plt.subplot(2, 3, i+1)
            if feature == 'OverallQual':
                # OverallQual is numeric but ordinal
                feature_means = train_df.groupby(feature)['SalePrice'].mean().sort_index()
            else:
                feature_means = train_df.groupby(feature)['SalePrice'].mean().sort_values(ascending=False)
            
            plt.bar(range(len(feature_means)), feature_means.values)
            plt.xticks(range(len(feature_means)), feature_means.index, rotation=45)
            plt.xlabel(feature)
            plt.ylabel('Average SalePrice')
            plt.title(f'Average SalePrice by {feature}')
    
    plt.tight_layout()
    plt.savefig('categorical_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def advanced_feature_engineering(df, is_train=True):
    """Perform advanced feature engineering"""
    df = df.copy()
    
    # Handle missing values strategically
    df = handle_missing_values(df)
    
    # Create new features
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    df['TotalPorchSF'] = df['OpenPorchSF'] + df['EnclosedPorch'] + df['3SsnPorch'] + df['ScreenPorch']
    
    # Age features
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['YearsSinceRemodel'] = df['YrSold'] - df['YearRemodAdd']
    
    # Area ratios
    df['LotFrontage'] = df['LotFrontage'].fillna(0)
    df['LotFrontagePerArea'] = df['LotFrontage'] / (df['LotArea'] + 1)
    df['GrLivAreaPerTotalSF'] = df['GrLivArea'] / (df['TotalSF'] + 1)
    
    # Quality scores
    quality_map = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
    for col in ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']:
        if col in df.columns:
            df[col] = df[col].map(quality_map).fillna(0)
    
    # Overall quality combinations
    df['OverallScore'] = df['OverallQual'] * df['OverallCond']
    df['QualityScore'] = df['ExterQual'] + df['BsmtQual'] + df['KitchenQual'] + df['GarageQual']
    
    # Garage features
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    
    # Neighborhood price groups (only for training data)
    if is_train and 'SalePrice' in df.columns:
        neighborhood_price = df.groupby('Neighborhood')['SalePrice'].median()
        neighborhood_groups = pd.qcut(neighborhood_price, q=3, labels=['Low', 'Medium', 'High'])
        neighborhood_map = neighborhood_groups.to_dict()
        df['NeighborhoodGroup'] = df['Neighborhood'].map(neighborhood_map)
    else:
        # For test data, we'll handle this differently or use pre-computed mapping
        df['NeighborhoodGroup'] = 'Medium'  # Default value
    
    return df

def handle_missing_values(df):
    """Handle missing values strategically based on feature meaning"""
    df = df.copy()
    
    # Features where NA means "None" or absence of feature
    none_features = ['Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                    'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                    'PoolQC', 'Fence', 'MiscFeature']
    
    for feature in none_features:
        if feature in df.columns:
            df[feature] = df[feature].fillna('None')
    
    # Features where NA should be filled with 0
    zero_features = ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath',
                    'GarageYrBlt', 'GarageCars', 'GarageArea', 'MasVnrArea']
    
    for feature in zero_features:
        if feature in df.columns:
            df[feature] = df[feature].fillna(0)
    
    # LotFrontage: fill with median by neighborhood
    if 'LotFrontage' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median())
        )
    
    # MSZoning: fill with mode
    if 'MSZoning' in df.columns:
        df['MSZoning'] = df['MSZoning'].fillna(df['MSZoning'].mode()[0])
    
    # Utilities: mostly AllPub, fill with mode
    if 'Utilities' in df.columns:
        df['Utilities'] = df['Utilities'].fillna(df['Utilities'].mode()[0])
    
    # Functional: fill with mode
    if 'Functional' in df.columns:
        df['Functional'] = df['Functional'].fillna(df['Functional'].mode()[0])
    
    # Electrical: fill with mode
    if 'Electrical' in df.columns:
        df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode()[0])
    
    # KitchenQual: fill with mode
    if 'KitchenQual' in df.columns:
        df['KitchenQual'] = df['KitchenQual'].fillna(df['KitchenQual'].mode()[0])
    
    # Exterior1st and Exterior2nd: fill with mode
    for feature in ['Exterior1st', 'Exterior2nd']:
        if feature in df.columns:
            df[feature] = df[feature].fillna(df[feature].mode()[0])
    
    # SaleType: fill with mode
    if 'SaleType' in df.columns:
        df[feature] = df['SaleType'].fillna(df['SaleType'].mode()[0])
    
    # MasVnrType: fill with None
    if 'MasVnrType' in df.columns:
        df['MasVnrType'] = df['MasVnrType'].fillna('None')
    
    return df

def prepare_features_for_modeling(df, is_train=True):
    """Prepare features for machine learning models"""
    df = df.copy()
    
    # Remove features with too many missing values or low importance
    features_to_drop = ['Id']
    if is_train:
        features_to_drop.append('SalePrice')  # We'll handle target separately
    
    # Remove features that are mostly missing or have low variance
    low_importance_features = ['PoolQC', 'MiscFeature', 'Alley', '3SsnPorch', 'PoolArea']
    features_to_drop.extend([f for f in low_importance_features if f in df.columns])
    
    # Get categorical and numerical features
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove dropped features from lists
    categorical_features = [f for f in categorical_features if f not in features_to_drop]
    numerical_features = [f for f in numerical_features if f not in features_to_drop]
    
    # Handle skewed numerical features
    skewed_features = []
    for feature in numerical_features:
        if feature in df.columns:
            skewness = abs(skew(df[feature].dropna()))
            if skewness > 0.75:
                skewed_features.append(feature)
                df[feature] = np.log1p(df[feature])
    
    print(f"Applied log transformation to {len(skewed_features)} skewed features")
    
    # One-hot encode categorical features
    df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)
    
    # Remove features to drop
    for feature in features_to_drop:
        if feature in df_encoded.columns:
            df_encoded = df_encoded.drop(feature, axis=1)
    
    return df_encoded, skewed_features

def train_regression_models(X_train, X_val, y_train, y_val, X_test):
    """Train and evaluate multiple regression models"""
    print("\n=== TRAINING REGRESSION MODELS ===")
    
    # Initialize models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.001),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    }
    
    # Feature scaling for linear models
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    model_results = {}
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled data for linear models, original for tree-based models
        if 'Regression' in name:
            model.fit(X_train_scaled, y_train)
            train_pred = model.predict(X_train_scaled)
            val_pred = model.predict(X_val_scaled)
            test_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=kfold, 
                                      scoring='neg_root_mean_squared_error')
        else:
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, 
                                      scoring='neg_root_mean_squared_error')
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)
        cv_rmse_mean = -cv_scores.mean()
        cv_rmse_std = cv_scores.std()
        
        model_results[name] = {
            'model': model,
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'train_r2': train_r2,
            'val_r2': val_r2,
            'cv_rmse_mean': cv_rmse_mean,
            'cv_rmse_std': cv_rmse_std,
            'predictions': test_pred
        }
        
        print(f"Training RMSE: {train_rmse:.4f}")
        print(f"Validation RMSE: {val_rmse:.4f}")
        print(f"Training R²: {train_r2:.4f}")
        print(f"Validation R²: {val_r2:.4f}")
        print(f"Cross-Validation RMSE: {cv_rmse_mean:.4f} (+/- {cv_rmse_std:.4f})")
    
    return model_results, scaler

def analyze_feature_importance_regression(model_results, feature_names):
    """Analyze and visualize feature importance for regression models"""
    print("\n=== FEATURE IMPORTANCE ANALYSIS ===")
    
    plt.figure(figsize=(20, 12))
    
    plot_idx = 1
    
    # Random Forest feature importance
    if 'Random Forest' in model_results:
        plt.subplot(2, 3, plot_idx)
        rf_model = model_results['Random Forest']['model']
        importance = rf_model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=True)
        
        top_features = importance_df.tail(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title('Top 15 Features - Random Forest')
        plt.grid(axis='x', alpha=0.3)
        plot_idx += 1
    
    # XGBoost feature importance
    if 'XGBoost' in model_results:
        plt.subplot(2, 3, plot_idx)
        xgb_model = model_results['XGBoost']['model']
        importance = xgb_model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=True)
        
        top_features = importance_df.tail(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title('Top 15 Features - XGBoost')
        plt.grid(axis='x', alpha=0.3)
        plot_idx += 1
    
    # Ridge Regression coefficients
    if 'Ridge Regression' in model_results:
        plt.subplot(2, 3, plot_idx)
        ridge_model = model_results['Ridge Regression']['model']
        coefficients = abs(ridge_model.coef_)
        coef_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefficients
        }).sort_values('coefficient', ascending=True)
        
        top_coefs = coef_df.tail(15)
        plt.barh(range(len(top_coefs)), top_coefs['coefficient'])
        plt.yticks(range(len(top_coefs)), top_coefs['feature'])
        plt.xlabel('|Coefficient|')
        plt.title('Top 15 Features - Ridge Regression')
        plt.grid(axis='x', alpha=0.3)
        plot_idx += 1
    
    # Lasso Regression coefficients
    if 'Lasso Regression' in model_results:
        plt.subplot(2, 3, plot_idx)
        lasso_model = model_results['Lasso Regression']['model']
        coefficients = abs(lasso_model.coef_)
        non_zero_coefs = coefficients[coefficients > 0]
        non_zero_features = np.array(feature_names)[coefficients > 0]
        
        if len(non_zero_coefs) > 0:
            coef_df = pd.DataFrame({
                'feature': non_zero_features,
                'coefficient': non_zero_coefs
            }).sort_values('coefficient', ascending=True)
            
            top_coefs = coef_df.tail(15)
            plt.barh(range(len(top_coefs)), top_coefs['coefficient'])
            plt.yticks(range(len(top_coefs)), top_coefs['feature'])
            plt.xlabel('|Coefficient|')
            plt.title(f'Top Features - Lasso ({len(non_zero_coefs)} selected)')
            plt.grid(axis='x', alpha=0.3)
        plot_idx += 1
    
    plt.tight_layout()
    plt.savefig('regression_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_regression_model_comparison(model_results):
    """Create model comparison visualization for regression"""
    comparison_df = pd.DataFrame({
        'Model': list(model_results.keys()),
        'Training RMSE': [results['train_rmse'] for results in model_results.values()],
        'Validation RMSE': [results['val_rmse'] for results in model_results.values()],
        'Training R²': [results['train_r2'] for results in model_results.values()],
        'Validation R²': [results['val_r2'] for results in model_results.values()],
        'CV RMSE Mean': [results['cv_rmse_mean'] for results in model_results.values()],
        'CV RMSE Std': [results['cv_rmse_std'] for results in model_results.values()]
    })
    
    plt.figure(figsize=(15, 10))
    
    # RMSE comparison
    plt.subplot(2, 2, 1)
    x_pos = range(len(comparison_df))
    plt.bar(x_pos, comparison_df['Training RMSE'], alpha=0.7, label='Training', color='skyblue')
    plt.bar(x_pos, comparison_df['Validation RMSE'], alpha=0.7, label='Validation', color='lightcoral')
    plt.xlabel('Models')
    plt.ylabel('RMSE')
    plt.title('Model RMSE Comparison')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    plt.legend()
    
    # R² comparison
    plt.subplot(2, 2, 2)
    plt.bar(x_pos, comparison_df['Training R²'], alpha=0.7, label='Training', color='lightgreen')
    plt.bar(x_pos, comparison_df['Validation R²'], alpha=0.7, label='Validation', color='orange')
    plt.xlabel('Models')
    plt.ylabel('R² Score')
    plt.title('Model R² Comparison')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    plt.legend()
    
    # Cross-validation RMSE
    plt.subplot(2, 2, 3)
    plt.errorbar(x_pos, comparison_df['CV RMSE Mean'], yerr=comparison_df['CV RMSE Std'], 
                 fmt='o', capsize=5, capthick=2, markersize=8)
    plt.xlabel('Models')
    plt.ylabel('Cross-Validation RMSE')
    plt.title('Cross-Validation Performance')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    
    # Overfitting analysis (difference between train and validation)
    plt.subplot(2, 2, 4)
    overfitting = comparison_df['Training RMSE'] - comparison_df['Validation RMSE']
    colors = ['red' if x < 0 else 'green' for x in overfitting]
    plt.bar(x_pos, abs(overfitting), color=colors, alpha=0.7)
    plt.xlabel('Models')
    plt.ylabel('|Training RMSE - Validation RMSE|')
    plt.title('Overfitting Analysis')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    
    plt.tight_layout()
    plt.savefig('regression_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return comparison_df

def create_prediction_analysis(model_results, y_val, model_name='Random Forest'):
    """Analyze predictions vs actual values"""
    if model_name not in model_results:
        model_name = list(model_results.keys())[0]
    
    # Get predictions from the specified model
    if 'Regression' in model_name:
        # For linear models, we need to use scaled data - this is a simplification
        val_pred = model_results[model_name]['predictions'][:len(y_val)]  # Approximation
    else:
        # For tree-based models, we can get actual validation predictions
        # This would need to be stored during training - for now we'll skip detailed analysis
        return
    
    plt.figure(figsize=(15, 5))
    
    # Actual vs Predicted
    plt.subplot(1, 3, 1)
    plt.scatter(y_val, val_pred, alpha=0.6)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Actual vs Predicted - {model_name}')
    
    # Residuals
    plt.subplot(1, 3, 2)
    residuals = y_val - val_pred
    plt.scatter(val_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    
    # Residuals distribution
    plt.subplot(1, 3, 3)
    plt.hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Residuals Distribution')
    
    plt.tight_layout()
    plt.savefig('prediction_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_submission_regression(model_results, test_df, original_test_df):
    """Create submission file for house prices"""
    # Select best model based on validation RMSE (lower is better)
    best_model_name = min(model_results.keys(), key=lambda k: model_results[k]['val_rmse'])
    best_predictions = model_results[best_model_name]['predictions']
    
    print(f"\n=== FINAL MODEL SELECTION ===")
    print(f"Selected best model: {best_model_name}")
    print(f"Validation RMSE: {model_results[best_model_name]['val_rmse']:.4f}")
    print(f"Validation R²: {model_results[best_model_name]['val_r2']:.4f}")
    
    # Transform predictions back from log scale
    final_predictions = np.expm1(best_predictions)  # Inverse of log1p
    
    # Create submission file
    submission = pd.DataFrame({
        'Id': original_test_df['Id'],
        'SalePrice': final_predictions
    })
    
    submission.to_csv('house_prices_submission.csv', index=False)
    print("\nSubmission file created: house_prices_submission.csv")
    
    # Show submission summary
    print(f"\nSubmission Summary:")
    print(f"Total predictions: {len(submission)}")
    print(f"Average predicted price: ${submission['SalePrice'].mean():,.2f}")
    print(f"Median predicted price: ${submission['SalePrice'].median():,.2f}")
    print(f"Price range: ${submission['SalePrice'].min():,.2f} - ${submission['SalePrice'].max():,.2f}")
    
    return submission

def main():
    """Main execution function"""
    print("HOUSE PRICES PREDICTION - COMPLETE ANALYSIS")
    print("=" * 50)
    
    # 1. Load and explore data
    train_df, test_df = load_and_explore_data()
    original_test_df = test_df.copy()
    
    # 2. Target variable analysis
    perform_target_analysis(train_df)
    
    # 3. Exploratory Data Analysis
    perform_eda(train_df)
    
    # 4. Feature Engineering
    print("\n=== FEATURE ENGINEERING ===")
    train_processed = advanced_feature_engineering(train_df, is_train=True)
    test_processed = advanced_feature_engineering(test_df, is_train=False)
    
    # Log transform target variable
    y = np.log1p(train_processed['SalePrice'])
    
    # 5. Prepare features for modeling
    train_features, skewed_features_train = prepare_features_for_modeling(train_processed, is_train=True)
    test_features, skewed_features_test = prepare_features_for_modeling(test_processed, is_train=False)
    
    # Ensure test features have same columns as training
    train_columns = train_features.columns
    for col in train_columns:
        if col not in test_features.columns:
            test_features[col] = 0
    test_features = test_features[train_columns]
    
    print(f"Training features shape: {train_features.shape}")
    print(f"Test features shape: {test_features.shape}")
    print(f"Applied log transformation to target variable")
    
    # 6. Split data
    X = train_features
    X_test = test_features
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # 7. Train models
    model_results, scaler = train_regression_models(X_train, X_val, y_train, y_val, X_test)
    
    # 8. Analyze feature importance
    analyze_feature_importance_regression(model_results, X.columns)
    
    # 9. Compare models
    comparison_df = create_regression_model_comparison(model_results)
    print("\n=== MODEL COMPARISON ===")
    print(comparison_df.round(4))
    
    # 10. Create submission
    submission = create_submission_regression(model_results, test_features, original_test_df)
    
    print("\n=== ANALYSIS COMPLETE ===")
    print("Files created:")
    print("- house_prices_submission.csv")
    print("- target_analysis.png")
    print("- top_correlations.png")
    print("- correlation_heatmap.png")
    print("- categorical_analysis.png")
    print("- regression_feature_importance.png")
    print("- regression_model_comparison.png")

if __name__ == "__main__":
    main()
