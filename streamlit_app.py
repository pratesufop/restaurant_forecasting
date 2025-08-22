import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Set page configuration
st.set_page_config(
    page_title="Restaurant Orders Forecasting",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .reportview-container .main .block-container{
        max-width: 1200px;
        padding-top: 2rem;
        padding-right: 2rem;
        padding-left: 2rem;
        padding-bottom: 2rem;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 4px;
    }
    .stSelectbox label, .stDateInput label {
        font-weight: bold;
        color: #333;
    }
    .header {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown("<div class='header'><h1>📊 Restaurant Orders Forecasting</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 18px;'>Forecast restaurant orders using various machine learning models</p></div>", unsafe_allow_html=True)

# Sidebar for inputs
st.sidebar.header(" Forecasting Parameters")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model",
    ["moving_average", "arima", "last_day", "xgboost"],
    format_func=lambda x: {
        "moving_average": "Moving Average",
        "arima": "ARIMA",
        "last_day": "Last Day",
        "xgboost": "XGBoost"
    }[x]
)

# Date selection
min_date = datetime(2023, 1, 1)
max_date = datetime(2025, 12, 31)
start_date = st.sidebar.date_input(
    "Start Date",
    value=datetime.today() + timedelta(days=1),
    min_value=min_date,
    max_value=max_date
)

# Store ID (fixed for now)
store_id = "A"

# Forecast button
if st.sidebar.button("Generate Forecast", key="forecast_btn"):
    # Prepare request data
    request_data = {
        "date_start": start_date.isoformat(),
        "store_id": store_id,
        "model_type": model_type
    }
    
    # API endpoint
    api_url = "http://localhost:8000/forecast"
    
    try:
        # Make API request
        with st.spinner("Generating forecast..."):
            response = requests.post(api_url, json=request_data)
            response.raise_for_status()
            forecast_data = response.json()
            
        # Display results
        st.success("Forecast generated successfully!")
        
        # Create tabs for different views
        tab1, tab2 = st.tabs(["📈 Forecast Plot", "📋 Forecast Data"])
        
        with tab1:
            # Extract forecast data
            predictions = forecast_data["predictions"]
            dates = [pred["date"] for pred in predictions]
            orders = [pred["orders"] for pred in predictions]
            
            # Create DataFrame for plotting
            df = pd.DataFrame({
                "Date": pd.to_datetime(dates),
                "Orders": orders
            })
            
            # Plot
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(df["Date"], df["Orders"], marker='o', linewidth=2, markersize=6)
            ax.set_title(f"{forecast_data['model_type'].upper()} Forecast", fontsize=16)
            ax.set_xlabel("Date", fontsize=12)
            ax.set_ylabel("Orders", fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # Rotate x-axis labels for better readability
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            
            # Add value labels on points
            for i, (date, order) in enumerate(zip(df["Date"], df["Orders"])):
                ax.annotate(f'{order:.0f}', (date, order), textcoords="offset points", 
                           xytext=(0,10), ha='center', fontsize=8)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Display metrics
            st.subheader("Forecast Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("<div class='metric-card'><h3>Model</h3><p style='font-size: 20px; font-weight: bold;'>{}</p></div>".format(forecast_data['model_type'].upper()), unsafe_allow_html=True)
            
            with col2:
                st.markdown("<div class='metric-card'><h3>Forecast Days</h3><p style='font-size: 20px; font-weight: bold;'>{}</p></div>".format(len(predictions)), unsafe_allow_html=True)
            
            with col3:
                st.markdown("<div class='metric-card'><h3>Start Date</h3><p style='font-size: 20px; font-weight: bold;'>{}</p></div>".format(start_date.strftime("%Y-%m-%d")), unsafe_allow_html=True)
        
        with tab2:
            # Display forecast data as table
            st.subheader("Forecast Data")
            df_display = pd.DataFrame(predictions)
            df_display["Date"] = pd.to_datetime(df_display["date"]).dt.strftime("%Y-%m-%d")
            df_display["Orders"] = df_display["orders"].round(2)
            df_display = df_display[["Date", "Orders"]]
            st.dataframe(df_display, use_container_width=True)
            
            # Download button for CSV
            csv = df_display.to_csv(index=False)
            st.download_button(
                label="Download Forecast Data as CSV",
                data=csv,
                file_name=f"forecast_{model_type}_{start_date.isoformat()}.csv",
                mime="text/csv"
            )
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to the forecasting API: {str(e)}")
        st.info("Please make sure the FastAPI server is running on http://localhost:8000")
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

# Information section
st.sidebar.header("ℹ️ About")
st.sidebar.info("""
This application uses machine learning models to forecast restaurant orders.

- **Moving Average**: Uses historical average to predict future orders
- **ARIMA**: Advanced time series forecasting model
- **Last Day**: Replicates the previous day's orders
- **XGBoost**: Gradient boosting model using multiple features
""")

# Model information
st.subheader("Model Information")
model_descriptions = {
    "moving_average": "The Moving Average model calculates the average of orders over a specified window (7 days by default) and uses this average as the forecast for future periods.",
    "arima": "The ARIMA (AutoRegressive Integrated Moving Average) model is a statistical time series forecasting method that uses past values, differencing, and moving averages to predict future values.",
    "last_day": "The Last Day model simply replicates the orders from the previous day as the forecast for the next day.",
    "xgboost": "The XGBoost model is a powerful gradient boosting algorithm that uses multiple features (temperature, foot traffic, promo flags, etc.) to predict future orders."
}

st.info(model_descriptions[model_type])

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #666;'>Restaurant Orders Forecasting App | Powered by FastAPI and Streamlit</div>", unsafe_allow_html=True)