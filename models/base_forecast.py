from typing import Optional
import pandas as pd
import os
import numpy as np
import datetime
from metrics import mae, mape

class BaseForecast:
    """
    This Base class is used to forecast the orders of a restaurant
    """
    def __init__(self, filename: str = './data/orders.xlsx', 
                time_window: int = 7, test_interval: int = 90):
        """
        Initialize the MovingAverageForecast class.

        Args:
            filename: The name of the excel file containing the data
            time_window: The number of days to use for the forecast fitting
            test_interval: The number of days to use for the test interval
        """
        self.filename = filename
        self.data = self.load_data()
        self.time_window = time_window
        self.test_interval = test_interval
    
    def load_data(self) -> Optional[pd.DataFrame]:
        """
        Load the data from the Excel file
        Returns:
            df: The data loaded from the Excel file without the store_id column
        """
        df = None
        
        if os.path.exists(self.filename):
            df = pd.read_excel(self.filename)
            df.drop(columns=['store_id'], inplace=True)
        else:
            raise FileNotFoundError(f"The file {self.filename} does not exist")
        return df
    
    def interpolate_data(self) -> pd.DataFrame:
        """
        Interpolate the data

        Returns:
            aux_date: The interpolated data
        """
        diff_date = self.data.date.diff()
        data_after = self.data.loc[diff_date > datetime.timedelta(days=1)]
        day_before = data_after.date - datetime.timedelta(days=2)
        self.data.set_index('date', inplace=True)
        data_before = self.data.loc[day_before]

        temp_c = (data_before.temp_c.values + data_after.temp_c.values) / 2.0
        foot_traffic = (data_before.foot_traffic.values + data_after.foot_traffic.values) / 2.0
        orders = (data_before.orders.values + data_after.orders.values) / 2.0
        promo_flag = [0]*len(data_before.orders.values)
        dates = data_after.date - datetime.timedelta(days=1)

        aux_date = pd.DataFrame({'date': dates, 'temp_c': temp_c, 'foot_traffic': foot_traffic, 'orders': orders, 'promo_flag': promo_flag})
        aux_date.set_index('date', inplace=True)

        return aux_date

    def create_synthetic_date(self) -> None:
        """
        Create the aux date data
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        aux_date = self.interpolate_data()
        self.data = pd.concat([self.data, aux_date])
        self.data = self.data.sort_values(by='date')
        self.data.reset_index(drop=False, inplace=True)

    def get_test_data(self) -> pd.DataFrame:
        """
        Get the test data

        Returns:
            pd.DataFrame: The test data
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        return self.data.loc[self.data.index.max() - datetime.timedelta(days=self.test_interval):]
    

    def fit_model(self) -> None:
        """
        Fit the model
        """
        pass

    def forecast_offline_data(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Forecast the orders using the moving average model.
        """
        pass
    
    def forecast_online_data(self) -> np.ndarray:
        """
        Forecast the orders using the moving average model.
        """
        pass
    

    def evaluate(self) -> dict:
        """
        Evaluate the ARIMA model

        Returns:
            dict: The evaluation results { "mae": mae, "mape": mape}   
        """
        actuals, predictions = self.forecast_offline_data()
        return {
            "mae": mae(actuals, predictions),
            "mape":100*mape(actuals, predictions)
        }