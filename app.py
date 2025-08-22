# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from datetime import datetime, timedelta
import os
from models.moving_average import MovingAverageForecast
from models.arima_forecasting import ArimaForecast
from models.last_day import LastDayForecast
from models.xgboost_forecasting import XGBoostForecast
from typing import Literal, Dict, Any

app = FastAPI(
    title="Restaurant Orders Forecasting API",
    description="API for forecasting restaurant orders using various models",
    version="1.0.0"
)

# Global model instances
models = {}
MODEL_VERSION = "1.0.0"
DATA_FILE = "./data/orders.xlsx"

class ForecastRequest(BaseModel):
    """ 
        The start date for the forecast
        The store ID
        The model type
    """
    date_start: str = Field(description="The start date for the forecast")  
    store_id: str = Field(description="The store ID")
    model_type: Literal["moving_average", "arima", "last_day", "xgboost"] = Field(description="The model type")  # moving_average, arima, last_day

    class Config:
 
        extra = "forbid"
        schema_extra = {
            "examples": [
                {
                    "date_start": "2025-01-01",
                    "store_id": "A",
                    "model_type": "moving_average"
                },
                {
                    "date_start": "2025-02-15",
                    "store_id": "A",
                    "model_type": "xgboost"
                }
            ]
        }

    def validate_model_type(cls, v):
        if v not in ["moving_average", "arima", "last_day", "xgboost"]:
            raise ValueError("Invalid model type")
        return v

    def validate_store_id(cls, v):
        if v not in ["A"]:
            raise ValueError("Invalid store ID")
        return v

class ForecastResponse(BaseModel):
    """ 
        The model version
        The model type
        The predictions
        The metadata
    """
    model_version: str = Field(description="The model version")
    model_type: Literal["moving_average", "arima", "last_day", "xgboost"] = Field(description="The model type")
    predictions: list = Field(description="The predictions")
    metadata: dict = Field(description="The metadata")

    class Config:
        extra = "forbid"
        schema_extra = {
            "examples": [
                {
                    "model_version": "1.0.0",
                    "model_type": "moving_average",
                    "predictions": [
                        {
                            "date": "2025-01-01",
                            "orders": 100
                        }
                    ],
                    "metadata": {
                        "model_type": "moving_average",
                        "forecast_start": "2025-01-01",
                        "store_id": "A",
                    }
                }
            ]
        }

@app.on_event("startup")
def load_artifacts():
    """Load forecasting models and fit the models"""
    global models
    
    try:
        # Check if data file exists
        if not os.path.exists(DATA_FILE):
            raise FileNotFoundError(f"Data file {DATA_FILE} not found")
        
        # Initialize different forecasting models
        models["moving_average"] = MovingAverageForecast(
            filename=DATA_FILE,
            time_window=14,
            test_interval=90,
            average_window=7
        )
        
        models["arima"] = ArimaForecast(
            filename=DATA_FILE,
            time_window=14,
            test_interval=90,   
            order=(5, 1, 1)
        )
        
        models["last_day"] = LastDayForecast(
            filename=DATA_FILE,
            time_window=14,
            test_interval=90
        )
        
        models["xgboost"] = XGBoostForecast(
            filename=DATA_FILE,
            time_window=14,
            test_interval=90
        )
        # Fit all models
        for model_name, model in models.items():
            try:
                model.fit_model()
                print(f"Successfully loaded and fitted {model_name} model")
            except Exception as e:
                print(f"Warning: Could not fit {model_name} model: {e}")
                
    except Exception as e:
        print(f"Error during startup: {e}")
        raise

def get_predictions(start_date: datetime, predictions: list) -> list[Dict[str, Any]]:
    forecast_dates = [start_date + timedelta(days=i) for i in range(len(predictions))]
    predictions_list = [
        {
            "date": date.date().isoformat(),
            "orders": float(pred) if pred is not None else None
        }
        for date, pred in zip(forecast_dates, predictions)
    ]
    return predictions_list

@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    """Generate forecasts using the specified model"""
    
    # Validate parameters
    start_date = datetime.fromisoformat(req.date_start)

    try:
        # Get the requested model
        model = models[req.model_type]
        
        predictions = model.forecast_online_data(start_date)
        
        predictions_list = get_predictions(start_date, predictions)
        
        metadata = {
            "model_type": req.model_type,
            "forecast_start": req.date_start,
            "forecast_days": len(predictions),
            "store_id": req.store_id,
        }
        
        return ForecastResponse(
            model_version=MODEL_VERSION,
            model_type=req.model_type,
            predictions=predictions_list,
            metadata=metadata
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecasting error: {str(e)}")

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "data_file": DATA_FILE,
        "model_version": MODEL_VERSION
    }

@app.get("/evaluate")
def evaluation():
    """Evaluate the forecasting models"""
    for model_name, model in models.items():
        print(model_name)
        print(model.evaluate())
        print("--------------------------------")
    return {    
        "moving_average": models["moving_average"].evaluate(),
        "arima": models["arima"].evaluate(),
        "last_day": models["last_day"].evaluate(),
        "xgboost": models["xgboost"].evaluate()
    }   


@app.get("/models")
def list_models():
    """List available forecasting models"""
    return {
        "available_models": list(models.keys()),
        "model_descriptions": {
            "moving_average": "Moving average forecasting model",
            "arima": "ARIMA time series forecasting model", 
            "last_day": "Last day replication forecasting model",
            "xgboost": "XGBoost forecasting model"
        }
    }

@app.get("/")
def root():
    """Root endpoint with API information"""
    return {
        "message": "Restaurant Orders Forecasting API",
        "version": MODEL_VERSION,
        "endpoints": {  
            "GET /evaluate": "Evaluate the forecasting models",
            "POST /forecast": "Generate forecasts",
            "GET /health": "Health check",
            "GET /models": "List available models",
            "GET /docs": "API documentation"
        }
    }


