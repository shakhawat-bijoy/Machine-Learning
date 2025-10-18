# import
import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
from joblib import dump
from sklearn.linear_model import LinearRegression

df = pd.read_csv("house_price.csv")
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
X = df[['area', 'rooms']]   # Must be 2D for sklearn
y = df['price']