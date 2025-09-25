#!/usr/bin/env python3
"""
Task 1: Titanic Survival Prediction
Complete Analysis Script

This script demonstrates:
- Data cleaning and handling missing values
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Logistic Regression
- Decision Trees
- Model Evaluation and Selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Load and perform initial exploration of the Titanic dataset"""
    print("=== LOADING AND EXPLORING DATA ===")
    
    # Load datasets
    train_df = pd.read_csv('datasets/train.csv')
    test_df = pd.read_csv('datasets/test.csv')
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    # Display basic info
    print("\n=== TRAINING DATA INFO ===")
    print(train_df.info())
    
    print("\n=== MISSING VALUES ===")
    missing_train = train_df.isnull().sum()
    missing_train_pct = (missing_train / len(train_df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_train,
        'Percentage': missing_train_pct
    })
    print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False))
    
    return train_df, test_df

def perform_eda(train_df):
    """Perform Exploratory Data Analysis"""
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    
    # Survival rate
    survival_rate = train_df['Survived'].mean()
    print(f"Overall survival rate: {survival_rate:.1%}")
    
    # Survival by gender
    print("\n=== SURVIVAL BY GENDER ===")
    gender_survival = train_df.groupby('Sex')['Survived'].agg(['count', 'sum', 'mean'])
    print(gender_survival)
    
    # Survival by class
    print("\n=== SURVIVAL BY CLASS ===")
    class_survival = train_df.groupby('Pclass')['Survived'].agg(['count', 'sum', 'mean'])
    print(class_survival)
    
    # Age analysis
    print("\n=== AGE ANALYSIS ===")
    survived_ages = train_df[train_df['Survived']==1]['Age'].dropna()
    died_ages = train_df[train_df['Survived']==0]['Age'].dropna()
    print(f"Average age of survivors: {survived_ages.mean():.1f} years")
    print(f"Average age of non-survivors: {died_ages.mean():.1f} years")
    
    # Create visualizations
    create_eda_visualizations(train_df)
    
    return train_df

def create_eda_visualizations(train_df):
    """Create EDA visualizations"""
    
    # Figure 1: Survival Overview
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    survival_counts = train_df['Survived'].value_counts()
    plt.pie(survival_counts.values, labels=['Died', 'Survived'], autopct='%1.1f%%', startangle=90)
    plt.title('Overall Survival Rate')
    
    plt.subplot(1, 3, 2)
    sns.countplot(data=train_df, x='Survived')
    plt.title('Survival Count')
    plt.xlabel('Survived (0=No, 1=Yes)')
    
    plt.subplot(1, 3, 3)
    survival_rate = train_df['Survived'].mean()
    plt.bar(['Survival Rate'], [survival_rate], color='skyblue')
    plt.ylabel('Rate')
    plt.title(f'Survival Rate: {survival_rate:.1%}')
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('survival_overview.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Figure 2: Survival by Categories
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    sns.countplot(data=train_df, x='Sex', hue='Survived', ax=axes[0,0])
    axes[0,0].set_title('Survival by Gender')
    axes[0,0].legend(['Died', 'Survived'])
    
    sns.countplot(data=train_df, x='Pclass', hue='Survived', ax=axes[0,1])
    axes[0,1].set_title('Survival by Passenger Class')
    axes[0,1].legend(['Died', 'Survived'])
    
    sns.countplot(data=train_df, x='Embarked', hue='Survived', ax=axes[1,0])
    axes[1,0].set_title('Survival by Embarkation Port')
    axes[1,0].legend(['Died', 'Survived'])
    
    # Age distribution
    survived_ages = train_df[train_df['Survived']==1]['Age'].dropna()
    died_ages = train_df[train_df['Survived']==0]['Age'].dropna()
    axes[1,1].hist([died_ages, survived_ages], bins=20, alpha=0.7, 
                   label=['Died', 'Survived'], color=['red', 'green'])
    axes[1,1].set_title('Age Distribution by Survival Status')
    axes[1,1].set_xlabel('Age')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.savefig('survival_by_categories.png', dpi=300, bbox_inches='tight')
    plt.show()

def preprocess_data(df, is_train=True):
    """Preprocess the Titanic dataset"""
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Group rare titles
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
        'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
        'Capt': 'Rare', 'Sir': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping)
    df['Title'] = df['Title'].fillna('Rare')
    
    # Create family size features
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Fill missing Age with median
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # Create age groups
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                           labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    
    # Fill missing Embarked with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Fill missing Fare with median
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    # Create fare groups
    df['FareGroup'] = pd.qcut(df['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
    
    # Extract deck from cabin
    df['Deck'] = df['Cabin'].str[0]
    df['Deck'] = df['Deck'].fillna('Unknown')
    
    # Create binary features
    df['HasCabin'] = (~df['Cabin'].isnull()).astype(int)
    
    return df

def prepare_features(df, is_train=True):
    """Prepare features for machine learning models"""
    df = df.copy()
    
    # Select features to use
    features_to_use = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                      'Embarked', 'Title', 'FamilySize', 'IsAlone', 
                      'AgeGroup', 'FareGroup', 'HasCabin', 'Deck']
    
    # Keep only selected features
    if is_train:
        df_features = df[features_to_use + ['Survived']].copy()
    else:
        df_features = df[features_to_use].copy()
    
    # Encode categorical variables
    categorical_features = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'FareGroup', 'Deck']
    
    # Use pd.get_dummies for one-hot encoding
    df_encoded = pd.get_dummies(df_features, columns=categorical_features, drop_first=True)
    
    return df_encoded

def train_models(X_train, X_val, y_train, y_val, X_test):
    """Train and evaluate multiple models"""
    print("\n=== TRAINING MODELS ===")
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    # Feature scaling for logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    model_results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled data for Logistic Regression, original for tree-based models
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            train_pred = model.predict(X_train_scaled)
            val_pred = model.predict(X_val_scaled)
            test_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        else:
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        # Calculate accuracies
        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        
        model_results[name] = {
            'model': model,
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': test_pred
        }
        
        print(f"Training Accuracy: {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Cross-Validation: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Print classification report
        print(f"\nClassification Report for {name}:")
        print(classification_report(y_val, val_pred))
    
    return model_results, scaler

def analyze_feature_importance(model_results, feature_names):
    """Analyze and visualize feature importance"""
    print("\n=== FEATURE IMPORTANCE ANALYSIS ===")
    
    plt.figure(figsize=(15, 5))
    
    # Random Forest feature importance
    if 'Random Forest' in model_results:
        plt.subplot(1, 3, 1)
        rf_model = model_results['Random Forest']['model']
        importance = rf_model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=True)
        
        top_features = importance_df.tail(10)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title('Top 10 Features - Random Forest')
        plt.grid(axis='x', alpha=0.3)
    
    # Decision Tree feature importance
    if 'Decision Tree' in model_results:
        plt.subplot(1, 3, 2)
        dt_model = model_results['Decision Tree']['model']
        importance = dt_model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=True)
        
        top_features = importance_df.tail(10)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title('Top 10 Features - Decision Tree')
        plt.grid(axis='x', alpha=0.3)
    
    # Logistic Regression coefficients
    if 'Logistic Regression' in model_results:
        plt.subplot(1, 3, 3)
        lr_model = model_results['Logistic Regression']['model']
        coefficients = abs(lr_model.coef_[0])
        coef_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefficients
        }).sort_values('coefficient', ascending=True)
        
        top_coefs = coef_df.tail(10)
        plt.barh(range(len(top_coefs)), top_coefs['coefficient'])
        plt.yticks(range(len(top_coefs)), top_coefs['feature'])
        plt.xlabel('|Coefficient|')
        plt.title('Top 10 Features - Logistic Regression')
        plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_model_comparison_plot(model_results):
    """Create model comparison visualization"""
    comparison_df = pd.DataFrame({
        'Model': list(model_results.keys()),
        'Training Accuracy': [results['train_accuracy'] for results in model_results.values()],
        'Validation Accuracy': [results['val_accuracy'] for results in model_results.values()],
        'CV Mean': [results['cv_mean'] for results in model_results.values()],
        'CV Std': [results['cv_std'] for results in model_results.values()]
    })
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    x_pos = range(len(comparison_df))
    plt.bar(x_pos, comparison_df['Training Accuracy'], alpha=0.7, label='Training', color='skyblue')
    plt.bar(x_pos, comparison_df['Validation Accuracy'], alpha=0.7, label='Validation', color='lightcoral')
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Comparison')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    plt.legend()
    plt.ylim(0, 1)
    
    plt.subplot(1, 2, 2)
    plt.errorbar(x_pos, comparison_df['CV Mean'], yerr=comparison_df['CV Std'], 
                 fmt='o', capsize=5, capthick=2, markersize=8)
    plt.xlabel('Models')
    plt.ylabel('Cross-Validation Score')
    plt.title('Cross-Validation Performance')
    plt.xticks(x_pos, comparison_df['Model'], rotation=45)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return comparison_df

def create_submission(model_results, test_df):
    """Create submission file with best model predictions"""
    # Select best model based on validation accuracy
    best_model_name = max(model_results.keys(), key=lambda k: model_results[k]['val_accuracy'])
    best_predictions = model_results[best_model_name]['predictions']
    
    print(f"\n=== FINAL MODEL SELECTION ===")
    print(f"Selected best model: {best_model_name}")
    print(f"Validation accuracy: {model_results[best_model_name]['val_accuracy']:.4f}")
    
    # Create submission file
    submission = pd.DataFrame({
        'PassengerId': test_df['PassengerId'],
        'Survived': best_predictions
    })
    
    submission.to_csv('titanic_submission.csv', index=False)
    print("\nSubmission file created: titanic_submission.csv")
    
    # Show submission summary
    print(f"\nSubmission Summary:")
    print(f"Total predictions: {len(submission)}")
    print(f"Predicted survivors: {submission['Survived'].sum()} ({submission['Survived'].mean():.1%})")
    print(f"Predicted deaths: {len(submission) - submission['Survived'].sum()} ({1 - submission['Survived'].mean():.1%})")
    
    return submission

def main():
    """Main execution function"""
    print("TITANIC SURVIVAL PREDICTION - COMPLETE ANALYSIS")
    print("=" * 50)
    
    # 1. Load and explore data
    train_df, test_df = load_and_explore_data()
    
    # 2. Perform EDA
    train_df = perform_eda(train_df)
    
    # 3. Preprocess data
    print("\n=== DATA PREPROCESSING ===")
    train_processed = preprocess_data(train_df, is_train=True)
    test_processed = preprocess_data(test_df, is_train=False)
    
    # 4. Prepare features
    train_features = prepare_features(train_processed, is_train=True)
    test_features = prepare_features(test_processed, is_train=False)
    
    # Ensure test features have same columns as training
    train_columns = [col for col in train_features.columns if col != 'Survived']
    for col in train_columns:
        if col not in test_features.columns:
            test_features[col] = 0
    test_features = test_features[train_columns]
    
    print(f"Training features shape: {train_features.shape}")
    print(f"Test features shape: {test_features.shape}")
    
    # 5. Split data
    X = train_features.drop('Survived', axis=1)
    y = train_features['Survived']
    X_test = test_features
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 6. Train models
    model_results, scaler = train_models(X_train, X_val, y_train, y_val, X_test)
    
    # 7. Analyze feature importance
    analyze_feature_importance(model_results, X.columns)
    
    # 8. Compare models
    comparison_df = create_model_comparison_plot(model_results)
    print("\n=== MODEL COMPARISON ===")
    print(comparison_df)
    
    # 9. Create submission
    submission = create_submission(model_results, test_df)
    
    print("\n=== ANALYSIS COMPLETE ===")
    print("Files created:")
    print("- titanic_submission.csv")
    print("- survival_overview.png") 
    print("- survival_by_categories.png")
    print("- feature_importance.png")
    print("- model_comparison.png")

if __name__ == "__main__":
    main()
