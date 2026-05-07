import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

data = pd.read_csv(r"C:\Users\MOULA HUSSAIN\OneDrive\Desktop\green-trace\emission.csv")

X = data[['fuel', 'electricity', 'waste']]
y = data['emission']

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, 'model.pkl')

print("Model Trained Successfully")