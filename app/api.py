from fastapi import FastAPI
import os
import pandas as pd
import numpy as np
from pydantic import BaseModel
import cloudpickle
from app.src.feature_utils import feature_engineering


# Giriş veri modeli
class CreditData(BaseModel):
    Age: float
    Sex: str
    Job: int
    Housing: str
    Saving_accounts: str
    Checking_account: str
    Credit_amount: float
    Duration: float
    Purpose: str

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Model", "final_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = cloudpickle.load(f)

app = FastAPI()

@app.post("/predict")
def predict(data: CreditData):
    # Gelen veriyi DataFrame'e çevir
    input_df = pd.DataFrame([{
        'Age': data.Age,
        'Sex': data.Sex,
        'Job': data.Job,
        'Housing': data.Housing,
        'Saving accounts': data.Saving_accounts,
        'Checking account': data.Checking_account,
        'Credit amount': data.Credit_amount,
        'Duration': data.Duration,
        'Purpose': data.Purpose
    }])
    
    # Tahmin yap
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0]
    
    return {
        "prediction": "good" if prediction[0] == "good" else "bad",
        "probability_good": float(probability[0]),
        "probability_bad": float(probability[1])
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}