import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Example DataFrame
data = {
    'area': [700, 1000, 1200, 1500, 1800],
    'rooms': [2, 3, 3, 4, 4],
    'price': [35000, 50000, 60000, 70000, 85000]
}

df = pd.DataFrame(data)

# Separate independent and dependent variables
X = df[['area', 'rooms']]
y = df['price']

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Print coefficients
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Predict
y_pred = model.predict(X)

# Plot predicted vs actual
plt.scatter(y, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices (Multivariate LR)")
plt.show()
