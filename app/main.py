from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "🚗 Car Price Prediction API is running successfully!"}


app = FastAPI()

# Load the full pipeline
model = joblib.load("car_price_model.pkl")

@app.post("/predict/")
def predict(
    year: int,
    present_price: float,
    kms_driven: int,
    fuel_type: str,
    seller_type: str,
    transmission: str,
    owner: int
):
    try:
        # Prepare input as a dataframe
        input_data = pd.DataFrame([{
            "Year": year,
            "Present_Price": present_price,
            "Kms_Driven": kms_driven,
            "Fuel_Type": fuel_type,
            "Seller_Type": seller_type,
            "Transmission": transmission,
            "Owner": owner
        }])

        # Predict
        prediction = model.predict(input_data)[0]
        return {"Predicted Selling Price": round(float(prediction), 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))








