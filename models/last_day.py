import pandas as pd
import numpy as np
import datetime

from models.base_forecast import BaseForecast

class LastDayForecast(BaseForecast):
    """
    This class is used to forecast the orders of a restaurant using the last day model.
    """
    def __init__(self, filename: str = './data/orders.xlsx', 
                time_window: int = 14, test_interval: int = 90):
        super().__init__(filename, time_window, test_interval)
        
    def fit_model(self) -> None:
        """
        Fit the last day model
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        if 'orders' not in self.data.columns:
            raise ValueError("Orders column not found in data")
        
        self.data['last_day'] = self.data.orders.shift(1)
        self.data.dropna(inplace=True)
        self.data.set_index('date', inplace=True)
        self.test_data = self.get_test_data()
    
    def forecast_offline_data(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Forecast the orders using the last day model.

        Returns:
            tuple[np.ndarray, np.ndarray]: The actual and predicted orders
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        if 'last_day' not in self.data.columns:
            raise ValueError("Last day column not found in data")
        
        predictions = []
        actuals = []
        
        for i in range(0, len(self.test_data)-self.time_window):
            
            pred = self.forecast_online_data(self.test_data.index[i])

            actual_values_window = self.data.loc[self.test_data.iloc[i:i+self.time_window].index].orders.values

            predictions.extend(pred)
            actuals.extend(actual_values_window)

        return np.squeeze(actuals), np.squeeze(predictions)

    def forecast_online_data(self, start_date: datetime.date) -> np.ndarray:
        """
        Forecast the orders using the last day model.

        Args:
            start_date: The start date for the forecast

        Returns:
            np.ndarray: The forecasted orders
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        if 'last_day' not in self.data.columns:
            raise ValueError("Last day column not found in data")

        if start_date not in self.data.index:
            raise ValueError("Start date not found in data")
        
        pred = self.data.loc[start_date].last_day
        pred = [float(pred)]*self.time_window
        return pred