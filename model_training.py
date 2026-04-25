import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
import joblib
import os

def train_models():
    # Load processed data
    df = pd.read_csv('movie_processed.csv')
    
    # Define features and targets
    X = df.drop(columns=['run_days', 'is_hit'])
    y_reg = df['run_days']
    y_clf = df['is_hit']
    
    # Split data
    X_train, X_test, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, _, y_clf_train, y_clf_test = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples.")

    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_reg_train)
    lr_preds = lr.predict(X_test)
    print("\n--- Linear Regression Performance ---")
    print(f"MAE: {mean_absolute_error(y_reg_test, lr_preds):.2f}")
    print(f"R2 Score: {r2_score(y_reg_test, lr_preds):.2f}")
    joblib.dump(lr, 'linear_regression_model.joblib')

    # 2. Random Forest Regressor
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X_train, y_reg_train)
    rf_reg_preds = rf_reg.predict(X_test)
    print("\n--- Random Forest Regressor Performance ---")
    print(f"MAE: {mean_absolute_error(y_reg_test, rf_reg_preds):.2f}")
    print(f"R2 Score: {r2_score(y_reg_test, rf_reg_preds):.2f}")
    joblib.dump(rf_reg, 'random_forest_reg_model.joblib')

    # 3. XGBoost Regressor
    xgb_reg = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb_reg.fit(X_train, y_reg_train)
    xgb_reg_preds = xgb_reg.predict(X_test)
    print("\n--- XGBoost Regressor Performance ---")
    print(f"MAE: {mean_absolute_error(y_reg_test, xgb_reg_preds):.2f}")
    print(f"R2 Score: {r2_score(y_reg_test, xgb_reg_preds):.2f}")
    joblib.dump(xgb_reg, 'xgboost_reg_model.joblib')

    # 4. Hit/Flop Classification (Random Forest)
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_clf_train)
    rf_clf_preds = rf_clf.predict(X_test)
    print("\n--- Classification (Hit/Flop) Performance ---")
    print(f"Accuracy: {accuracy_score(y_clf_test, rf_clf_preds):.2f}")
    print(f"F1 Score: {f1_score(y_clf_test, rf_clf_preds):.2f}")
    joblib.dump(rf_clf, 'hit_flop_classifier.joblib')

    # Save feature names for consistency in prediction
    joblib.dump(X.columns.tolist(), 'feature_names.joblib')
    print("\nModels and feature names saved.")

if __name__ == "__main__":
    train_models()
