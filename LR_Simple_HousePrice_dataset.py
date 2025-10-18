
# expected line price = m1×area + m2×rooms + b

import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
from joblib import dump
import pandas as pd
from sklearn.linear_model import LinearRegression

# Read dataset

df = pd.read_csv('house_price.csv')
print(df.head())

#OUTPUT
"""
   area  rooms   price
0  2104      3  399900
1  1600      3  329900
2  2400      3  369000
3  1416      2  232000
4  3000      4  539900
"""

# 2️ Plot raw data
plt.figure(figsize=(8, 5))
plt.xlabel('Area (sq ft)')
plt.ylabel('Price (BDT)')
plt.title('House Prices vs Area')
plt.scatter(df.area, df.price, color='red', marker='+', label='Data points')
plt.legend()
plt.show()

# 3 Prepare data for model
X = df[['area', 'rooms']]   # Must be 2D for sklearn
y = df['price']

# 4 Train Linear Regression model
SLR = linear_model.LinearRegression()
SLR.fit(X, y)

# 5 Model details
print("\nPredictions for sample areas:")
print("Area 3300 sq ft → Price =", SLR.predict([[3300,1]])[0])
print("Area 5000 sq ft → Price =", SLR.predict([[5000,2]])[0])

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

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Data points
ax.scatter(df['area'], df['rooms'], df['price'], color='red', label='Actual data')

# Generate prediction plane
area_range = np.linspace(df.area.min(), df.area.max(), 50)
rooms_range = np.linspace(df.rooms.min(), df.rooms.max(), 50)
area_grid, rooms_grid = np.meshgrid(area_range, rooms_range)
price_pred = SLR.predict(np.c_[area_grid.ravel(), rooms_grid.ravel()])
price_grid = price_pred.reshape(area_grid.shape)

ax.plot_surface(area_grid, rooms_grid, price_grid, color='blue', alpha=0.5)
ax.set_xlabel('Area (sq ft)')
ax.set_ylabel('Rooms')
ax.set_zlabel('Price')
ax.set_title('Multivariate Regression Plane: Price vs Area & Rooms')
plt.legend()
plt.show()
