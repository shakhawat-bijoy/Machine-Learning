
import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
from joblib import dump

# loading the dataset
from sklearn.linear_model import LinearRegression

# Read dataset

df = pd.read_csv('Price_dhaka.csv')
print(df.head())

# 2️ Plot raw data
plt.figure(figsize=(8, 5))
plt.xlabel('Area (sq ft)')
plt.ylabel('Price (BDT)')
plt.title('House Prices vs Area')
plt.scatter(df.area, df.price, color='red', marker='+', label='Data points')
plt.legend()
plt.show()

# 3 Prepare data for model
X = df[['area']]   # Must be 2D for sklearn
y = df['price']

# 4 Train Linear Regression model
SLR = linear_model.LinearRegression()
SLR.fit(X, y)

# Save trained model
dump(SLR, 'linear_regression_model.joblib')
print(" Model saved to 'linear_regression_model.joblib'")

# 5 Model details
print("\nPredictions for sample areas:")
print("Area 3300 sq ft → Price =", SLR.predict([[3300]])[0])
print("Area 5000 sq ft → Price =", SLR.predict([[5000]])[0])

print("\nModel Coefficient (slope):", SLR.coef_[0])
print("Model Intercept (base price):", SLR.intercept_)

# 6 Plot best-fit regression line
plt.figure(figsize=(8, 5))
plt.xlabel('Area (sq ft)')
plt.ylabel('Price (BDT)')
plt.title('Best Fit Line for House Prices')
plt.scatter(df.area, df.price, color='red', marker='+', label='Actual data')
# Draw the regression line
plt.plot(df.area, SLR.predict(X), color='blue', label='Best fit line')
plt.legend()
plt.show()

# 7 Predict prices for new areas from file
area_df = pd.read_csv("areas.csv")
print("\nFirst 5 entries from areas.csv:")
print(area_df.head())

predicted_prices = SLR.predict(area_df)
area_df['prices'] = predicted_prices

print("\nPredicted prices for new areas:")
print(area_df)

# 8 Optional: Save the results

area_df.to_csv('predicted_prices.csv', index=False)
print("\n Predicted prices saved to 'predicted_prices.csv'")


def compare_regression_models(*csv_files):
    """
    Train and visualize Linear Regression models from multiple CSV files.

    Each CSV must contain two columns: 'area' and 'price'.
    The function will:
        - Load all CSVs
        - Train a Linear Regression model for each
        - Plot their best-fit lines on a single graph for visual comparison
        - Display slope and intercept for each model
    """

    if len(csv_files) == 0:
        print("Please provide at least one CSV file path.")
        return

    plt.figure(figsize=(10, 6))
    plt.title("Comparison of Linear Regression Models")
    plt.xlabel("Area (sq ft)")
    plt.ylabel("Price (BDT)")

    # Store model info for summary
    model_summaries = []

    for i, csv_file in enumerate(csv_files, start=1):
        try:
            # Load dataset
            df = pd.read_csv(csv_file)
            if 'area' not in df.columns or 'price' not in df.columns:
                print(f"Skipping {csv_file} — Missing required columns 'area' and 'price'")
                continue

            X = df[['area']]
            y = df['price']
            # Train model
            model = LinearRegression()
            model.fit(X, y)
            # Save model
            model_filename = f"linear_model_{i}.joblib"
            dump(model, model_filename)
            # Predict values for plotting the line
            y_pred = model.predict(X)
            # Scatter points
            plt.scatter(X, y, alpha=0.5, label=f"Data {i}: {csv_file}")
            # Regression line
            plt.plot(X, y_pred, label=f"Line {i} (slope={model.coef_[0]:.2f})")
            # Store info
            model_summaries.append({
                'file': csv_file,
                'coef': model.coef_[0],
                'intercept': model.intercept_,
                'model_file': model_filename
            })

        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    plt.legend()
    plt.grid(True)
    plt.show()
    # Print summary of all trained models
    print("\n Model Summaries:")
    for i, m in enumerate(model_summaries, start=1):
        print(f"\nModel {i}: {m['file']}")
        print(f"   → Coefficient (slope): {m['coef']:.4f}")
        print(f"   → Intercept: {m['intercept']:.4f}")
        print(f"   → Saved as: {m['model_file']}")


# Example usage:
compare_regression_models("Price_dhaka.csv", "Price_Chittagong.csv")
