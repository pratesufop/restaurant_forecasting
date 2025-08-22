# Restaurant Orders Forecasting

This project provides a forecasting solution for restaurant orders using various machine learning models. It includes both a FastAPI backend for serving predictions and a Streamlit frontend for an interactive user interface.

## Table of Contents

- [Installation](#installation)
- [Running the Application](#running-the-application)
  - [FastAPI Backend](#fastapi-backend)
  - [Streamlit Frontend](#streamlit-frontend)
- [API Endpoints](#api-endpoints)
- [Forecasting Models](#forecasting-models)
  - [ARIMA](#arima)
  - [Moving Average](#moving-average)
  - [Last Day](#last-day)
  - [XGBoost](#xgboost)
- [Model Parameters](#model-parameters)
- [Data Preprocessing](#data-preprocessing)
- [Evaluation Metrics](#evaluation-metrics)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd forecasting
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### FastAPI Backend

To run the FastAPI backend server:

```bash
python run_app.py
```

The API will be available at `http://localhost:8000`. You can access the interactive API documentation at `http://localhost:8000/docs`.

### Streamlit Frontend

To run the Streamlit frontend:

```bash
streamlit run streamlit_app.py
```

The Streamlit app will be available at `http://localhost:8501`.

## API Endpoints

The FastAPI backend provides the following endpoints:

- `POST /forecast`: Generate forecasts using the specified model
- `GET /health`: Health check endpoint
- `GET /evaluate`: Evaluate the forecasting models
- `GET /models`: List available forecasting models
- `GET /`: Root endpoint with API information

### Forecast Endpoint

To generate a forecast, send a POST request to `/forecast` with the following JSON payload:

```json
{
  "date_start": "2025-01-01",
  "store_id": "A",
  "model_type": "moving_average"
}
```

Parameters:
- `date_start`: The start date for the forecast (string, ISO format)
- `store_id`: The store ID (string, currently only "A" is supported)
- `model_type`: The model type (string, one of "moving_average", "arima", "last_day", "xgboost")

## Forecasting Models

### ARIMA

The ARIMA (AutoRegressive Integrated Moving Average) model is a statistical time series forecasting method that uses past values, differencing, and moving averages to predict future values. It's particularly effective for data with trends and seasonality.

**Key Features:**
- Uses the `statsmodels` library implementation
- Incorporates exogenous variables (temperature and promo flags)
- Handles seasonality through data differencing
- Model order: (5, 1, 1) - 5 autoregressive terms, 1 difference, 1 moving average term

### Moving Average

The Moving Average model calculates the average of orders over a specified window and uses this average as the forecast for future periods. It's a simple yet effective method for stable time series data.

**Key Features:**
- Uses a 7-day window for calculating the average
- Simple and interpretable
- Good baseline model for comparison

### Last Day

The Last Day model simply replicates the orders from the previous day as the forecast for the next day. While simplistic, it can be surprisingly effective for very short-term forecasting.

**Key Features:**
- Naive approach using the previous day's value
- No training required
- Useful as a baseline for comparison

### XGBoost

The XGBoost model is a powerful gradient boosting algorithm that uses multiple features to predict future orders. It's capable of capturing complex non-linear relationships in the data.

**Key Features:**
- Uses the XGBoost library implementation
- Incorporates multiple features including:
  - Temperature
  - Foot traffic
  - Promo flags
  - Day of week and month
  - Lagged orders (7 and 14 days)
  - Rolling means (7 and 14 days)
- Advanced hyperparameters optimized for this use case

## Model Parameters

All models share some common parameters:

- **Time Window**: 14 days - The number of days to forecast in a single prediction
- **Test Interval**: 90 days - The size of the test dataset used for evaluation
- **Training Data**: Historical data from `data/orders.xlsx`

Model-specific parameters:

### ARIMA
- **Order**: (5, 1, 1) - The ARIMA model parameters (p, d, q)
- **Exogenous Columns**: ['temp_c', 'promo_flag'] - External variables used in the model
- **Seasonality Period**: 365 days - Used for removing seasonality from the data

### Moving Average
- **Average Window**: 7 days - The window size for calculating the moving average

### XGBoost
- **Train Window**: 14 days - The window size used for training
- **Hyperparameters**:
  - n_estimators: 1000
  - learning_rate: 0.01
  - max_depth: 5
  - objective: 'reg:squarederror'

## Data Preprocessing

The forecasting models use historical restaurant order data with the following preprocessing steps:

### Data Interpolation
Missing dates in the dataset are interpolated to create a continuous time series. For each missing date, the values are calculated as the average of the previous and next available dates.

### Stationarity
To make the data stationary (remove trends and seasonality), the models apply differencing techniques:

- **ARIMA Model**: Removes seasonality by subtracting values from the same period in the previous year (365-day difference)
- **Other Models**: Work with the original data or apply simpler transformations

### Feature Engineering (XGBoost)
The XGBoost model uses additional engineered features:
- Day of week and month
- Lagged orders (7 and 14 days)
- Rolling means (7 and 14 days)

### Data Normalization
Some models apply normalization techniques:

- **ARIMA**: Normalizes temperature data by subtracting values from the same period in the previous year
- **Other Models**: Use raw or minimally processed data

## Evaluation Metrics

The models are evaluated using two primary metrics:

### Mean Absolute Error (MAE)
MAE measures the average magnitude of errors in a set of predictions, without considering their direction. It's calculated as:

```
MAE = (1/n) * Σ|y_true - y_pred|
```

### Mean Absolute Percentage Error (MAPE)
MAPE measures the size of the error in percentage terms. It's calculated as:

```
MAPE = (1/n) * Σ|(y_true - y_pred) / y_true| * 100
```

Lower values for both metrics indicate better model performance.