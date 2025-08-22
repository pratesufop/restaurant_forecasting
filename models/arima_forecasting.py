import pandas as pd
import datetime
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from models.base_forecast import BaseForecast

class ArimaForecast(BaseForecast):
    """"
    This class is used to forecast the orders of a restaurant using the ARIMA model.
    """
    
    def __init__(self, filename: str = './data/orders.xlsx', 
                time_window: int = 14, test_interval: int = 90,
                prediction_column: str = 'orders',
                exogenous_columns: list[str] = ['temp_c', 'promo_flag'],
                order: tuple[int, int, int]=(5, 1, 1)):
        """
        Initialize the ArimaForecast class. Preprocess the data and fit the model.

        Args:
            filename: The name of the file containing the data
            time_window: The number of days to use for the forecast
            period: The number of days to use for the seasonality period    
            test_interval: The number of days to use for the test interval
        """
        super().__init__(filename, time_window, test_interval)
        self.period = 365
        self.prediction_column = prediction_column
        self.exogenous_columns = exogenous_columns
        self.model = None
        self.train_data, self.test_data = self.preprocess_data()
        self.order = order

    def fit_model(self) -> None:
        """"
        Fit the ARIMA model

        Args:
            order: The order of the ARIMA model (p, d, q) where
                p: The number of autoregressive terms
                d: The number of differences
                q: The number of moving average terms

        Returns:
            None

        """

        if self.train_data is None:
            raise ValueError("Train data is not loaded")
        
        columns= ['temp_c', 'foot_traffic', 'orders', 'promo_flag']

        for col in columns:
           if col not in self.train_data.columns:
                raise ValueError(f"{col} column not found in train data")
        
        model = ARIMA(self.train_data[self.prediction_column], exog=self.train_data[self.exogenous_columns], order=self.order)
        self.model = model.fit()
        self.model.summary()



    
    def split_data(self, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """"
        Split the data into train and test

        Args:
            data: The data to split
            test_interval: The number of days to use for the test set

        Returns:
            train_data: The training data
            test_data: The test data
        """
        
        date_theshold = data.date.iloc[-1] - datetime.timedelta(days=self.test_interval-1)
        train_data = data.loc[data.date < date_theshold]
        test_data = data.loc[data.date >= date_theshold]
        return train_data, test_data

    def preprocess_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Preprocess the data removing the seasonality 
        and splitting the data into train and test

        Returns:
            train_data: The training data
            test_data: The test data
        """
        self.create_synthetic_date()
        stationary_data = self.remove_seasonality()

        train_data, test_data = self.split_data(stationary_data)

        train_data.drop(columns=['date'], inplace=True)
        self.data.set_index('date', inplace=True)

        return train_data, test_data

    def remove_seasonality(self) -> pd.DataFrame:
        """
        Remove the seasonality from the data

        Returns:
            stationary_data: The stationary data
        """

        if self.data is None:
            raise ValueError("Data is not loaded")
        
        columns= ['temp_c', 'foot_traffic', 'orders']

        stationary_data = self.data.copy()

        for col in columns:
            if col in self.data.columns:
                stationary_data[col] = self.data[col] - self.data[col].shift(self.period)
            else:
                print(f"Column {col} not found in data")

        stationary_data.dropna(inplace=True)

        return stationary_data


    def forecast_offline_data(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Forecast the orders using the ARIMA model.

        Args:
            None

        Returns:
            predictions: The predictions
            actuals: The actuals
        """
        if self.data is None:
            raise ValueError("Data is not loaded")

        predictions = []
        actuals = []
        
        all_data = self.data.copy()
        
        for i in range(0, len(self.test_data)-self.time_window):
            current_test = self.test_data.iloc[i:i+self.time_window]
            
            if len(current_test) < self.time_window:
                break
            
            pred = self.model.forecast(steps=self.time_window, exog=current_test[self.exogenous_columns])
            
            last_year_data = all_data.loc[self.test_data.iloc[i:i+self.time_window].date - datetime.timedelta(days=self.period)]
            
            y_pred_window = last_year_data.orders.values + pred.values
            actual_values_window = all_data.loc[self.test_data.iloc[i:i+self.time_window].date].orders.values

            self.model = self.model.append(current_test[self.prediction_column].values[0:1], 
                                        exog=current_test[self.exogenous_columns].values[0:1])

            predictions.extend(y_pred_window)
            actuals.extend(actual_values_window)    

        return np.squeeze(actuals), np.squeeze(predictions)


    def forecast_online_data(self, start_date: datetime.date) -> np.ndarray:
        """
        Forecast the orders using the ARIMA model.

        Args:
            start_date: The start date for the forecast

        Returns:
            pred: The predictions
        """
        if self.data is None:
            raise ValueError("Data is not loaded")
        
        test_sample = self.data.loc[start_date: start_date + datetime.timedelta(days=self.time_window-1)]

        if len(test_sample) < self.time_window:
            raise ValueError("Test data is not enough to forecast")
        
        if test_sample.index.name != 'date':
            raise ValueError("Date column not found in test data")

        all_data = self.data.copy()

        previous_period_data = all_data.loc[test_sample.index - datetime.timedelta(days=self.period)]

        normalized_test_data = test_sample.copy()

        columns = ['temp_c']

        normalized_test_data[columns] = test_sample[columns].values -previous_period_data[columns].values

        pred = self.model.forecast(steps=self.time_window, exog=normalized_test_data[self.exogenous_columns])

        pred  += previous_period_data.orders.values

        return pred
