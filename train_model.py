import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

data = pd.read_csv("posture_dataset.csv")

X = data[['front_angle','side_angle']]
y = data['label']

model = RandomForestClassifier()
model.fit(X,y)

joblib.dump(model,"posture_model.pkl")

print("Model trained and saved.")