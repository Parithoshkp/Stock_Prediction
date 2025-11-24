# Stock Market Prediction Project

This project predicts stock prices using three different machine learning models:
1.  **Linear Regression**
2.  **Random Forest Regressor**
3.  **Long Short-Term Memory (LSTM)**

## Project Structure

-   `main.py`: The entry point of the application. Runs data loading, training, and visualization.
-   `utils/`: Contains utility functions.
    -   `data_loader.py`: Handles downloading and preprocessing data from Yahoo Finance.
    -   `visualization.py`: Handles plotting the results.
-   `models/`: Contains model implementations.
    -   `linear_model.py`: Linear Regression model.
    -   `rf_model.py`: Random Forest model.
    -   `lstm_model.py`: LSTM model using TensorFlow/Keras.
-   `requirements.txt`: List of Python dependencies.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Project**:
    ```bash
    python main.py
    ```

## Configuration

You can modify the following parameters in `main.py`:
-   `TICKER`: The stock ticker symbol (e.g., "AAPL", "GOOGL").
-   `PERIOD`: The amount of historical data to download (e.g., "2y").
-   `LOOKBACK`: The number of past days used to predict the next day (for LSTM).
-   `TEST_RATIO`: The fraction of data used for testing.
-   `EPOCHS`: Number of training epochs for LSTM.
-   `BATCH_SIZE`: Batch size for LSTM training.

## Indian Markets Support

You can predict stocks from Indian markets (NSE/BSE) by using the appropriate suffix:
-   **NSE**: Add `.NS` (e.g., `RELIANCE.NS`, `TCS.NS`, `INFY.NS`)
-   **BSE**: Add `.BO` (e.g., `RELIANCE.BO`, `TCS.BO`)

When running the program, simply enter these tickers when prompted.

