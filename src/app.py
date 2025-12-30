from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow.pyfunc

# Initialize FastAPI app
app = FastAPI()

# Load model from MLflow Model Registry
MODEL_NAME = "churn_rf_model"
MODEL_VERSION = 1

model = mlflow.pyfunc.load_model(
    model_uri=f"models:/{MODEL_NAME}/{MODEL_VERSION}"
)

# Input schema
class StudentInput(BaseModel):
    study_hours: float
    attendance: float
    internal_marks: float

# Health check
@app.get("/")
def read_root():
    return {"message": "Model API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(data: StudentInput):
    # Convert input to DataFrame (required by sklearn)
    input_df = pd.DataFrame([{
        "study_hours": data.study_hours,
        "attendance": data.attendance,
        "internal_marks": data.internal_marks
    }])

    prediction = model.predict(input_df)

    return {
        "prediction": int(prediction[0])
    }
