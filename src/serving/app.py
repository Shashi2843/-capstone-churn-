"""
FastAPI application for real-time churn predictions
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import logging
import os
import sys

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent dir to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.utils.config import MODEL_FILE, PIPELINE_FILE


# Define request schema
class ChurnPredictionRequest(BaseModel):
    """Schema for churn prediction request"""
    customerid: str = "CUST001"
    gender: str = "Male"
    seniorcitizen: int = 0
    partner: str = "Yes"
    dependents: str = "No"
    tenure: float = 12.0
    phoneservice: str = "Yes"
    multiplelines: str = "No"
    internetservice: str = "Fiber optic"
    onlinesecurity: str = "No"
    onlinebackup: str = "No"
    deviceprotection: str = "No"
    techsupport: str = "No"
    streamingtv: str = "No"
    streamingmovies: str = "No"
    contract: str = "Month-to-month"
    paperlessbilling: str = "Yes"
    paymentmethod: str = "Electronic check"
    monthlycharges: float = 65.0
    totalcharges: float = 780.0


class ChurnPredictionResponse(BaseModel):
    """Schema for churn prediction response"""
    customerid: str
    churn_score: float
    churn_prediction: int
    risk_level: str


# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn risk",
    version="1.0.0"
)

# Load model and pipeline globally
try:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    logger.info(f"✓ Model loaded from {MODEL_FILE}")
    logger.info(f"✓ Pipeline loaded from {PIPELINE_FILE}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None
    pipeline = None


@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "pipeline_loaded": pipeline is not None
    }


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict(request: ChurnPredictionRequest):
    """
    Predict churn probability for a customer
    
    Args:
        request: ChurnPredictionRequest with customer features
        
    Returns:
        ChurnPredictionResponse with churn score and prediction
    """
    if model is None or pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert request to DataFrame
        df = pd.DataFrame([request.dict()])
        
        # Remove customerid (not a feature)
        customer_id = df['customerid'].iloc[0]
        df = df.drop('customerid', axis=1)
        
        # Preprocess
        df_processed = pipeline.named_steps['preprocessor'].transform(df)
        
        # Predict
        churn_proba = model.predict_proba(df_processed)[0, 1]
        churn_pred = int(model.predict(df_processed)[0])
        
        # Risk level
        if churn_proba >= 0.7:
            risk_level = "HIGH"
        elif churn_proba >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return ChurnPredictionResponse(
            customerid=customer_id,
            churn_score=float(churn_proba),
            churn_prediction=churn_pred,
            risk_level=risk_level
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
