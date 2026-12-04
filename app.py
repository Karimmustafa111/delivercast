"""DeliverCast API. Run: uvicorn app:app --reload   then open http://127.0.0.1:8000"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
eta_model = joblib.load(BASE / "delivercast_eta_model.pkl")
delay_model = joblib.load(BASE / "delivercast_delay_model.pkl")
meta = json.load(open(BASE / "model_meta.json"))

NUM = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CAT = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
VEHICLES = ["Scooter", "Bike", "Car"]

app = FastAPI(title="DeliverCast API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Order(BaseModel):
    # Allowed ranges = the range of the training data (the model should not guess outside it)
    Distance_km: float = Field(ge=0.5, le=20)
    Preparation_Time_min: float = Field(ge=5, le=29)
    Courier_Experience_yrs: float = Field(ge=0, le=9)
    Weather: Literal["Clear", "Rainy", "Foggy", "Windy", "Snowy"]
    Traffic_Level: Literal["Low", "Medium", "High"]
    Time_of_Day: Literal["Morning", "Afternoon", "Evening", "Night"]
    Vehicle_Type: Literal["Scooter", "Bike", "Car"]


def predict_eta(df):
    return max(8.0, float(eta_model.predict(df)[0]))


def explain(df):
    """Minutes each factor adds or saves compared with an average order."""
    prep = eta_model.named_steps["prep"]
    coef = eta_model.named_steps["model"].coef_
    x = prep.transform(df)
    x = x.toarray() if hasattr(x, "toarray") else x
    vals = x[0] * coef
    parts = {c: float(vals[i]) for i, c in enumerate(NUM)}
    ohe = prep.named_transformers_["cat"].named_steps["onehot"]
    k = len(NUM)
    for col, cats in zip(CAT, ohe.categories_):
        parts[col] = float(vals[k:k + len(cats)].sum() - meta["avg"][col])
        k += len(cats)
    return parts


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(order: Order):
    df = pd.DataFrame([order.model_dump()])
    risk = float(delay_model.predict_proba(df)[0, 1]) * 100
    return {
        "eta": round(predict_eta(df), 1),
        "risk": min(99, max(1, round(risk))),
        "parts": explain(df),
        "vehicles": {v: round(predict_eta(df.assign(Vehicle_Type=v)), 1) for v in VEHICLES},
    }


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")
