"""
operating on simple 2 variable dataset. X Y.
Loading CSV then applying simple linear regression.
To get the best fit line on the dataset
"""

import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
from joblib import dump

df = pd.read_csv('Price_dhaka.csv')
print(df)

# plotting
plt.xlabel('area')
plt.ylabel('price')
plt.scatter(df.area, df.price, color='red', marker='+')
plt.show()

new_df = df.drop('price', axis='columns')
print(new_df)

price = df.price
print("type of price:")
print(type(price))

#  regression object
SLR = linear_model.LinearRegression()
SLR.fit(new_df, price)

dump(SLR, 'linear_regression_model.joblib')
#writes a file in the current directory
print("Model saved to linear_regression_model.joblib")

print(SLR.predict([[3300]]))
print(SLR.predict([[5000]]))

print("next 2 are co-efficient and intercept")
print(SLR.coef_)
print(SLR.intercept_)

area_df = pd.read_csv("areas.csv")
print(area_df.head(5))

p_area = SLR.predict(area_df)
print(p_area)

area_df['prices'] = p_area
print(area_df)
