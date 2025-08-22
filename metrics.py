import numpy as np


def mae(y_true: list[float], y_pred: list[float]) -> float:
    """
    Calculate the Mean Absolute Error (MAE)

    Args:
        y_true: The true values
        y_pred: The predicted values

    Returns:
        The Mean Absolute Error (MAE)
    """
    return np.mean(np.abs(y_true - y_pred))

def mape(y_true: list[float], y_pred: list[float]) -> float:
    """
    Calculate the Mean Absolute Percentage Error (MAPE)

    Args:
        y_true: The true values
        y_pred: The predicted values

    Returns:
        The Mean Absolute Percentage Error (MAPE)
    """
    return np.mean(np.abs((y_true - y_pred) / y_true))
