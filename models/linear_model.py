from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def train_linear_model(X_train, y_train):
    """
    Trains a Linear Regression model.
    X_train: (samples, lookback, 1) -> needs flattening for Linear Regression
    """
    # Flatten input for Linear Regression: (samples, lookback * 1)
    nsamples, nx, ny = X_train.shape
    X_train_flat = X_train.reshape((nsamples, nx*ny))
    
    model = LinearRegression()
    model.fit(X_train_flat, y_train)
    return model

def predict_linear_model(model, X_test):
    """
    Predicts using the trained Linear Regression model.
    """
    nsamples, nx, ny = X_test.shape
    X_test_flat = X_test.reshape((nsamples, nx*ny))
    return model.predict(X_test_flat)
