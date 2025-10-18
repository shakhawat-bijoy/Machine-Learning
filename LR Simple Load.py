from joblib import load
import pandas as pd

# load model
reg = load('linear_regression_model.joblib')

# predict a single area (must be 2D array-like)
print(reg.predict([[3300]]))   # example single prediction

# or predict from a csv file with one column (e.g. areas.csv)
area_df = pd.read_csv('areas.csv')  # file must have a single column or column used at training
# If your model was trained on column named 'area', ensure the csv column name matches;
# otherwise select the correct column like area_df[['YourColumnName']]
preds = reg.predict(area_df.values.reshape(-1, 1))  # or area_df[['area']]
area_df['predicted_price'] = preds
print(area_df.head())
