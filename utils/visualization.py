import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

def plot_predictions(dates, y_test, preds_dict, future_dates=None, future_preds_dict=None, title="Stock Price Prediction"):
    """
    Plots actual vs predicted prices for multiple models.
    dates: Dates corresponding to y_test
    y_test: Actual prices (inverse transformed if scaled)
    preds_dict: Dictionary {model_name: predictions} (inverse transformed if scaled)
    future_dates: Dates for future predictions
    future_preds_dict: Dictionary {model_name: future_predictions}
    """
    plt.figure(figsize=(14, 7))
    plt.plot(dates, y_test, label="Actual Price", color='black', linewidth=2)
    
    colors = ['blue', 'green', 'red', 'orange', 'purple']
    for i, (name, preds) in enumerate(preds_dict.items()):
        color = colors[i % len(colors)]
        plt.plot(dates, preds, label=f"{name} Prediction", color=color, linestyle='--')
        
        # Plot future predictions if available
        if future_dates is not None and future_preds_dict is not None and name in future_preds_dict:
            # Connect the last test prediction to the first future prediction
            combined_dates = np.concatenate(([dates[-1]], future_dates))
            combined_preds = np.concatenate(([preds[-1]], future_preds_dict[name]))
            plt.plot(combined_dates, combined_preds, color=color, linestyle=':', linewidth=2, label=f"{name} Future")
        
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    
    # Format x-axis dates
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%Y'))
    plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.gcf().autofmt_xdate() # Rotate dates for better readability
    
    plt.show()
