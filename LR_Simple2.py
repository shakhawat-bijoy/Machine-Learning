"""
linear_regression_codebasics_refactored.py

This is a cleaned-up, modular version of the Codebasics notebook
“1_linear_regression.ipynb” (from Codebasics) adapted to be run in PyCharm.

You can change the dataset path, or wrap into functions etc.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics  # for MSE, MAE, etc.

def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load dataset from a CSV file. Return DataFrame.
    """
    df = pd.read_csv(csv_path)
    return df

def explore_data(df: pd.DataFrame):
    """
    Do basic exploration: shape, head, descriptive stats, correlation matrix.
    """
    print("Shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nDescriptive statistics (numerical):")
    print(df.describe())
    print("\nCorrelation matrix (numeric columns only):")
    numeric_df = df.select_dtypes(include=[np.number])
    print(numeric_df.corr())
    # Optionally, you may plot it:
    plt.figure(figsize=(8, 6))
    plt.title("Correlation heatmap")
    try:
        sns = __import__("seaborn")
        sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
        plt.show()
    except ImportError:
        print("Seaborn not available, skipping heatmap visualization")

def prepare_xy(df: pd.DataFrame, feature_cols: list, target_col: str):
    """
    Split dataframe into features X and target y.
    Returns X (DataFrame), y (Series).
    """
    X = df[feature_cols]
    y = df[target_col]
    return X, y

def train_linear_model(X: pd.DataFrame, y: pd.Series,
                       test_size: float = 0.3,
                       random_state: int = 0):
    """
    Split data, train LinearRegression, return model, X_train, X_test, y_train, y_test, y_pred.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred

def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray):
    """
    Print evaluation metrics: MAE, MSE, RMSE, R2.
    """
    mae = metrics.mean_absolute_error(y_test, y_pred)
    mse = metrics.mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = metrics.r2_score(y_test, y_pred)
    print("\nEvaluation Metrics:")
    print(f"MAE : {mae:.4f}")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")

def plot_predictions(y_test: np.ndarray, y_pred: np.ndarray):
    """
    Plot true vs predicted values as scatter + line.
    """
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, c="blue", alpha=0.5)
    line_min = min(min(y_test), min(y_pred))
    line_max = max(max(y_test), max(y_pred))
    plt.plot([line_min, line_max], [line_min, line_max], "r--")
    plt.xlabel("True values")
    plt.ylabel("Predicted values")
    plt.title("True vs Predicted")
    plt.tight_layout()
    plt.show()

def main():
    # === USER CONFIGURABLE PART ===
    csv_path = "insurance.csv"  # change to your data file
    # Example features for the Codebasics insurance dataset:
    feature_cols = ["age", "bmi", "children", "smoker_yes"]  # you might need to encode smoker yes/no
    target_col = "charges"
    # ==============================

    # Load
    df = load_data(csv_path)

    # If there are categorical columns (like smoker, region), encode them first
    # Here we do a simple encode for smoker = yes/no
    if "smoker" in df.columns:
        df["smoker_yes"] = df["smoker"].apply(lambda x: 1 if x.lower().startswith("y") else 0)
    # Similarly, region / sex etc. could be encoded

    # Explore
    explore_data(df)

    # Prepare X, y
    X, y = prepare_xy(df, feature_cols, target_col)

    # Train model
    model, X_train, X_test, y_train, y_test, y_pred = train_linear_model(X, y, test_size=0.25, random_state=42)

    # Show coefficients
    print("\nCoefficients (feature : coefficient):")
    for feat, coef in zip(feature_cols, model.coef_):
        print(f"{feat} : {coef:.4f}")
    print("Intercept:", model.intercept_)

    # Evaluate
    evaluate_model(y_test, y_pred)

    # Plot
    plot_predictions(y_test, y_pred)


if __name__ == "__main__":
    main()
