import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda_and_preprocessing():
    # Load dataset
    df = pd.read_csv('movie_data.csv')
    
    print("--- Data Info ---")
    print(df.info())
    print("\n--- Descriptive Statistics ---")
    print(df.describe())
    
    # 1. Correlation Analysis
    # Exclude non-numeric for correlation
    plt.figure(figsize=(12, 10))
    # Filter only numeric columns for heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')
    print("Saved 'correlation_heatmap.png'")
    
    # 2. Genre-wise Run Days
    plt.figure(figsize=(10, 6))
    sns.barplot(x='genre', y='run_days', data=df)
    plt.title('Average Run Days by Genre')
    plt.savefig('genre_run_days.png')
    print("Saved 'genre_run_days.png'")

    # 3. City-wise Performance
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='city', y='run_days', data=df)
    plt.title('Run Days Distribution by City')
    plt.savefig('city_distribution.png')
    print("Saved 'city_distribution.png'")

    # Preprocessing
    # Handle Categorical Variables
    categorical_cols = ['genre', 'language', 'city', 'season']
    df_encoded = pd.get_dummies(df, columns=categorical_cols)
    
    # Dropping non-feature columns
    df_encoded = df_encoded.drop(columns=['movie_name', 'release_date'])
    
    # Create a classification target: Hit (run_days > 30)
    df_encoded['is_hit'] = (df_encoded['run_days'] > 30).astype(int)
    
    # Save processed data
    df_encoded.to_csv('movie_processed.csv', index=False)
    print("Processed data saved to 'movie_processed.csv'")
    
    return df_encoded

if __name__ == "__main__":
    perform_eda_and_preprocessing()
