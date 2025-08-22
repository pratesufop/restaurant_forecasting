from models.base_forecast import BaseForecast
import pandas as pd
import numpy as np
import xgboost as xgb
import datetime
class XGBoostForecast(BaseForecast):
    """"
    This class is used to forecast the orders of a restaurant using the XGBoost model.
    """
    
    def __init__(self, filename: str = './data/orders.xlsx', 
                time_window: int = 14, test_interval: int = 90,
                train_window: int = 14, prediction_column: str = 'orders'):
                
        super().__init__(filename, time_window, test_interval)
        self.prediction_column = prediction_column
        self.train_window = train_window # window size used for training
        self.model = None
        self.test_dates = pd.DataFrame(self.data.date.tail(self.test_interval)).set_index('date')
        self.train_data, self.test_data = self.split_data()
        
    def window_data(self, data: pd.DataFrame, parameters: tuple[int, int, int]) -> tuple[np.array, np.array]:
        """"
        Window the data into training and testing sets

        Args:
            data: The data to window
            parameters: The parameters of the windowing process
                - start: The start index of the windowing process
                - step_size: The step size of the windowing process
                - total_length: The total length of the windowing process

        Returns:
            x_train: The training data (samples, features)
            y_train: The testing data (samples, 1)
        """
        start, step_size, total_length = parameters
        y_train = []
        x_train = []
        for i in range(start, total_length, step_size):
            end_train_window = i + self.train_window
            end_test_window = end_train_window + self.time_window
            train_data = data.iloc[i:end_train_window]
            test_data = data.iloc[end_train_window:end_test_window]['orders'].astype(float)
            x_train.append(train_data.values)
            y_train.append(test_data.values.reshape(-1, 1))

        x_train = np.array(x_train) # (total_steps, train_window, features)
        x_train = x_train.reshape(-1, x_train.shape[-1])
        y_train = np.array(y_train) # (total_steps, time_window, 1)
        y_train = y_train.reshape(-1, y_train.shape[-1])

        return x_train, y_train

    def split_data(self) -> tuple[tuple[np.array, np.array], tuple[np.array, np.array]]:
        """"
        Split the data into training and testing sets

        Args:
            data: The data to split

        Returns:
            train_data: The training data (x_train, y_train)
            test_data: The testing data (test_input, test_output)
        """
        self.preprocess_data()
        data = self.data.copy()
        
        start = 1
        step_size = 1
        total_length = len(data) - self.test_interval - self.time_window + self.train_window + 1
        
        # split the data for training and testing
        x_train, y_train = self.window_data(data, (start, step_size, total_length))
        

        start = len(data) - self.test_interval - self.train_window + 1
        step_size = 1
        total_length = len(data) - self.time_window - self.train_window
        
        test_input, test_output = self.window_data(data, (start, step_size, total_length))
        return (x_train, y_train), (test_input, test_output)
        
    def fit_model(self) -> None:
        """"
        Fit the XGBoost model

        """
        x_train, y_train = self.train_data
        self.model = xgb.XGBRegressor(n_estimators=1000,
                                      learning_rate=0.01,
                                      max_depth=5,
                                      objective='reg:squarederror',
                                      n_jobs=-1)

        self.model.fit(x_train, y_train, verbose=100)

    
    def forecast_offline_data(self) -> tuple[np.array, np.array]: 
        """"
        Predict the orders using the XGBoost model

        Args:
            test_data: The testing data (test_input, test_output)
            model: The fitted model
        Returns:
            test_output: The actual values
            predictions: The predictions of the model
        """     
        test_input, test_output = self.test_data
        predictions = self.model.predict(test_input)
        return test_output, predictions
    
    @staticmethod
    def convert_to_day_of_month(row):
        """"
        Convert the date to the day of the month

        Args:
            row: The row of the data

        Returns:
            The day of the month
        """
        return row.date.day
    
    @staticmethod
    def convert_to_day_of_week(row):
        """
        Convert the date to the day of the week

        Args:
            row: The row of the data

        Returns:
            The day of the week
        """
        return row.date.day_of_week 


    def preprocess_data(self) -> None:
        """"
        Preprocess the data computing the day of the week, day of the month, orders lag and orders rolling mean

        Returns:
            None
        """
        # computing day of the week
        self.data['day_of_week'] = self.data.apply(self.convert_to_day_of_week, axis=1)
        self.data['day_of_month'] =  self.data.apply(self.convert_to_day_of_month, axis=1)
        self.data['orders_lag_7'] =  self.data.orders.shift(7)
        self.data['orders_lag_14'] =  self.data.orders.shift(14)
        self.data['orders_rolling_mean_7'] =  self.data.orders.rolling(7).mean()
        self.data['orders_rolling_mean_14'] =  self.data.orders.rolling(14).mean()

        self.data.dropna(inplace=True)
        if 'date' in  self.data.columns:
            self.data.drop(columns=['date'], inplace=True)


    def forecast_online_data(self, 
                        start_date: datetime.date) -> np.array: 
        """
        Predict the orders using the XGBoost model

        Args:
            start_date: The start date for the forecast
        Returns:
            predictions: The predictions of the model
        """
        num_samples = len(self.test_data[0])//self.time_window
        fit_dates = self.test_dates.head(num_samples)
        if start_date not in fit_dates.index:
            raise ValueError("Start date not found in fit dates")

        date_pos = fit_dates.index.get_loc(start_date)
        start_pos = date_pos*self.train_window
        test_data = self.test_data[0][start_pos:start_pos+self.train_window]
        predictions = self.model.predict(test_data)
        return predictions