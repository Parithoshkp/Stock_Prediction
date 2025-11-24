import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data(ticker, period="2y"):
    """
    Downloads historical stock data for a given ticker.
    """
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, period=period, progress=False)
    df = df[["Close"]].dropna()
    df.reset_index(inplace=True)
    return df

def create_sequences(data, lookback):
    """
    Creates sequences for LSTM/Time-series models.
    X: (samples, lookback, 1)
    y: (samples,)
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback : i])
        y.append(data[i])
    return np.array(X), np.array(y)

def preprocess_data(df, lookback=60, test_ratio=0.2):
    """
    Preprocesses data: normalization, train/test split, and sequence creation.
    Returns:
        X_train, X_test, y_train, y_test, scaler, dates_test
    """
    prices = df["Close"].values.reshape(-1, 1)
    dates = df["Date"].values
    
    # Normalize
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices)
    
    # Create sequences
    X, y = create_sequences(scaled_prices, lookback)
    
    # Split
    split = int(len(X) * (1 - test_ratio))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Dates corresponding to test set (for plotting)
    # The first 'lookback' points are consumed for the first prediction
    # So the target y[0] corresponds to prices[lookback]
    # y_test starts at index 'split' of y
    # So y_test[0] corresponds to y[split] which is prices[lookback + split]
    dates_test = dates[lookback + split:]
    
    return X_train, X_test, y_train, y_test, scaler, dates_test
