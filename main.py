import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.data_loader import load_data, preprocess_data
from models.linear_model import train_linear_model, predict_linear_model
from models.rf_model import train_rf_model, predict_rf_model
from models.lstm_model import build_lstm_model, train_lstm_model, predict_lstm_model
from utils.visualization import plot_predictions

# --- PARAMETERS ---
# TICKER will be asked from user
PERIOD = "5y"
LOOKBACK = 60
TEST_RATIO = 0.2
EPOCHS = 20
BATCH_SIZE = 32
# ------------------

def inverse_transform(scaler, data):
    """
    Inverse transforms data using the scaler.
    Handles both 1D and 2D arrays.
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return scaler.inverse_transform(data).flatten()

def main():
    # 1. Get User Input
    print("Welcome to the Stock Market Prediction Tool!")
    print("Enter the stock ticker you want to predict (e.g., AAPL, RELIANCE.NS, TCS.BO).")
    ticker_input = input("Ticker (default: AAPL): ").strip().upper()
    
    if not ticker_input:
        TICKER = "AAPL"
    else:
        TICKER = ticker_input
        
    print(f"\nProcessing data for: {TICKER}")

    # 2. Load Data
    try:
        df = load_data(TICKER, PERIOD)
        if df.empty:
            print(f"Error: No data found for ticker '{TICKER}'. Please check the symbol and try again.")
            return
    except Exception as e:
        print(f"An error occurred while downloading data: {e}")
        return
    
    # 3. Preprocess Data
    X_train, X_test, y_train, y_test, scaler, dates_test = preprocess_data(df, LOOKBACK, TEST_RATIO)
    
    print(f"Training Data Shape: {X_train.shape}")
    print(f"Testing Data Shape: {X_test.shape}")
    
    predictions = {}
    
    # 3. Linear Regression
    print("\n--- Training Linear Regression ---")
    lr_model = train_linear_model(X_train, y_train)
    lr_preds = predict_linear_model(lr_model, X_test)
    predictions["Linear Regression"] = inverse_transform(scaler, lr_preds)
    
    # 4. Random Forest
    print("\n--- Training Random Forest ---")
    rf_model = train_rf_model(X_train, y_train)
    rf_preds = predict_rf_model(rf_model, X_test)
    predictions["Random Forest"] = inverse_transform(scaler, rf_preds)
    
    # 5. LSTM
    print("\n--- Training LSTM ---")
    # Reshape for LSTM: (samples, lookback, 1) - already in this shape from preprocess_data
    lstm_model = build_lstm_model((LOOKBACK, 1))
    train_lstm_model(lstm_model, X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
    lstm_preds = predict_lstm_model(lstm_model, X_test)
    predictions["LSTM"] = inverse_transform(scaler, lstm_preds)
    
    # 6. Evaluation
    y_test_inv = inverse_transform(scaler, y_test)
    
    print("\n--- Evaluation Metrics ---")
    for name, preds in predictions.items():
        mse = mean_squared_error(y_test_inv, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_inv, preds)
        print(f"{name}: RMSE={rmse:.4f}, MAE={mae:.4f}")
        
    # 7. Future Prediction (Next 30 Days)
    print("\n--- Generating Future Predictions (Next 30 Days) ---")
    future_days = 30
    future_predictions = {}
    
    # Get the last sequence from the data to start predicting
    last_sequence = df["Close"].values[-LOOKBACK:].reshape(-1, 1)
    last_sequence_scaled = scaler.transform(last_sequence)
    
    # Helper to predict future
    def predict_future(model, initial_sequence, days, model_type="lstm"):
        curr_seq = initial_sequence.copy()
        future_preds = []
        
        for _ in range(days):
            if model_type == "lstm":
                # Reshape to (1, lookback, 1)
                input_seq = curr_seq.reshape(1, LOOKBACK, 1)
                pred = model.predict(input_seq, verbose=0)[0, 0]
            else:
                # Flatten for ML models: (1, lookback)
                input_seq = curr_seq.reshape(1, LOOKBACK)
                pred = model.predict(input_seq)[0]
                # If pred is an array (e.g. [[val]]), extract scalar
                if isinstance(pred, (np.ndarray, list)):
                    pred = pred[0]
            
            future_preds.append(pred)
            
            # Update sequence: remove first, add new prediction
            curr_seq = np.append(curr_seq[1:], [[pred]], axis=0)
            
        return inverse_transform(scaler, np.array(future_preds))

    future_predictions["Linear Regression"] = predict_future(lr_model, last_sequence_scaled, future_days, "ml")
    future_predictions["Random Forest"] = predict_future(rf_model, last_sequence_scaled, future_days, "ml")
    future_predictions["LSTM"] = predict_future(lstm_model, last_sequence_scaled, future_days, "lstm")

    # Generate future dates
    last_date = df["Date"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days)

    # 8. Visualization
    plot_predictions(dates_test, y_test_inv, predictions, future_dates, future_predictions, title=f"{TICKER} Stock Price Prediction")

if __name__ == "__main__":
    main()
