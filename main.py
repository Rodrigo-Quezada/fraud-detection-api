from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import datetime
app=FastAPI()
model = joblib.load("modelos/fraud_rf.pkl")

@app.get("/")
def root():
    return {"message" : "fraud detection API working"}

class Transaction(BaseModel):
    Time : float
    V1 : float
    V2 : float
    V3 : float
    V4 : float
    V5 : float
    V6 : float
    V7 : float
    V8 : float
    V9 : float
    V10 : float
    V11 : float
    V12 : float
    V13 : float
    V14 : float
    V15 : float
    V16 : float
    V17 : float
    V18 : float
    V19 : float
    V20 : float
    V21 : float
    V22 : float
    V23 : float
    V24 : float
    V25 : float
    V26 : float
    V27 : float
    V28 : float
    Amount : float

@app.post("/predict")
def predict(transaction : Transaction):
    data=pd.DataFrame([transaction.model_dump()])
    prediction=model.predict(data)[0]
    probability=model.predict_proba(data)[0][1]
    # log={"time": str(datetime.datetime.now()),"prediction": int(prediction),"probability": float(probability)}
    # return log
    # return {"prediction" : int(prediction), "fraud_probability" : float(probability)}
    return {"prediction": int(prediction),"fraud_probability": round(float(probability),4),"risk_level":
    "High" if probability>0.8 else "Medium" if probability>0.5 else "Low"}

@app.get("/predict")
def predict_info():
    return {"message":"Use POST/predict to send transactions"}

'''@app.get("/items/{item_id}")
def read_item(item_id : int, q : str | None=None):
    return {"item_id" : item_id, "q" : q}
'''