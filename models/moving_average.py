
import pandas as pd
from models.base_forecast import BaseForecast
import numpy as np
import datetime

class MovingAverageForecast(BaseForecast):
    """ 
    This class is used to forecast the orders of a restaurant using the moving average model.
    """

    def __init__(self, filename: str = './data/orders.xlsx', 
                    time_window: int = 14, test_interval: int = 90, 
                    average_window: int = 7):
        """
        Initialize the MovingAverageForecast class.

        Args:
            filename: The name of the excel file containing the data
            time_window: The number of days to use for the forecast fitting
            test_interval: The number of days to use for the test interval
            average_window: The number of days to use for the moving average
        """
        super().__init__(filename, time_window, test_interval)
        self.average_window = average_window

    def fit_model(self) -> None:
        """
        Fit the moving average model
        """
        self.data['moving_average'] = self.data.orders.rolling(window=self.average_window).mean()
        self.data.dropna(inplace=True)
        self.data.set_index('date', inplace=True)
        self.test_data = self.get_test_data()
        
    def forecast_offline_data(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Forecast the orders using the moving average model.

        Returns:
            tuple[np.ndarray, np.ndarray]: The actual and predicted orders
        """
        
        if self.data is None:
            raise ValueError("Data is not loaded")

        predictions = []
        actuals = []
        
        all_data = self.data.copy()
        
        for i in range(0, len(self.test_data)-self.time_window):
            
            pred = self.forecast_online_data(self.test_data.index[i])
            
            actual_values_window = all_data.loc[self.test_data.iloc[i:i+self.time_window].index].orders.values

            predictions.extend(pred)
            actuals.extend(actual_values_window)    

        return np.squeeze(actuals), np.squeeze(predictions)

    def forecast_online_data(self, start_date: datetime.date) -> np.ndarray:
        """
        Forecast the orders using the moving average model.

        Args:
            test_data: The test data

        Returns:
            np.ndarray: The forecasted orders
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        if 'moving_average' not in self.data.columns:
            raise ValueError("Moving average column not found in data. You should fit the model first")
        
        if start_date not in self.data.index:
            raise ValueError("Start date not found in data")
        
        pred = self.data.loc[start_date].moving_average
        pred = [float(pred)]*self.time_window

        return pred