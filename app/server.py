import sklearn
import joblib
import numpy as np
from fastapi import FastAPI

model = joblib.load('app/model.joblib')

CANCER_CLASS = np.array(["malignant", "benign"])

app = FastAPI()

@app.get('/')
def message():
    return {'message': 'Model prediksi Kanker Payudara'}

@app.post('/predict')
def predict(data:dict):
    features = np.array(data['features']).reshape(1,-1)
    y_prediction = model.predict(features)
    pred_class = CANCER_CLASS[y_prediction][0]
    return {'predicted class': pred_class}
