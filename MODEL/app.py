from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import numpy as np
import pandas as pd
import datetime

app = FastAPI(title="House Price Prediction API")

model = joblib.load("house_price_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")


@app.get("/")
def root():
    return {"message": "House Price Prediction API is running"}




class HouseInput(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    guestroom: str
    basement: str
    hotwaterheating: str
    airconditioning: str
    parking: int
    prefarea: str
    furnishingstatus: str


@app.post("/predict")
def predict_price(data: HouseInput):
    input_df = pd.DataFrame([data.dict()])

    cat_encoded = encoder.transform(input_df[encoder.feature_names_in_])
    num_features = input_df.drop(columns=encoder.feature_names_in_).values

    X_input = np.hstack([num_features, cat_encoded])
    X_input_scaled = scaler.transform(X_input)

    prediction = model.predict(X_input_scaled)[0]

    # ---- LOG ----
    with open("prediction_log.txt", "a", encoding="utf-8") as f:
        f.write(
            f"{datetime.datetime.now()} | "
            f"input={data.dict()} | "
            f"prediction={prediction}\n"
        )

    return {"predicted_price": float(prediction)}