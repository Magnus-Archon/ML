from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel


app = FastAPI()

# Load model once when app starts
model = joblib.load("best_model_pipeline.pkl")


class InputData(BaseModel):
    Marital_Status: str             # M or S
    Gender: str                     # M or F
    Income: int                     # Integer
    Children: int                   # Integer
    Occupation: str                 # Skilled Manual, Manual, Management, Clerical, Professional
    Home_Owner: str                 # Yes or No    
    Cars: int                       # int
    Commute_Distance: str           # 0-1 Miles, 1-2 Miles, 2-5 Miles, 5-10 Miles, 10+ Miles
    Region: str                     # North America, Europe, Pacific
    Age: int                        # int
    

# Example input format (adjust to your dataset)
@app.post("/predict")
def predict(data: InputData):
    
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])
    
    # Make prediction
    prediction = model.predict(df)
    proba = model.predict_proba(df)     # I decided to add this for extra probability prediction
    
    return {
        "prediction": int(prediction[0]),   
        "probability": proba[0][1]     
    }




# For example:
# {
#   "Marital Status": "M",
#   "Gender": "F",
#   "Income": 50000,
#   "Children": 2,
#   "Home Owner": "Yes",
#   "Cars": 1,
#   "Commute Distance": "2-5 Miles",
#   "Region": "Europe",
#   "Age": 35,
#   "Occupation": "Professional"
# }