import pandas as pd
import matplotlib.pyplot as plt


def plot_data(data: pd.DataFrame) -> None:
    """
    Plot the data

    Args:
        data: The data to plot

    Returns:
        None
    """
    plt.figure(figsize=(10, 5))
    columns = ['promo_flag', 'temp_c', 'foot_traffic', 'orders']
    i = 0
    for col in columns:
        if col in data.columns:
            plt.subplot(2, 2, i + 1)
            plt.plot(data[col])
            plt.legend()
            i += 1
        else:
            print(f"Column {col} not found in data")
    plt.show()