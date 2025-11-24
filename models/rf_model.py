from sklearn.ensemble import RandomForestRegressor
import numpy as np

def train_rf_model(X_train, y_train, n_estimators=100):
    """
    Trains a Random Forest Regressor.
    """
    # Flatten input
    nsamples, nx, ny = X_train.shape
    X_train_flat = X_train.reshape((nsamples, nx*ny))
    
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    model.fit(X_train_flat, y_train.ravel()) # y_train might need ravel if it's (n, 1)
    return model

def predict_rf_model(model, X_test):
    """
    Predicts using the trained Random Forest model.
    """
    nsamples, nx, ny = X_test.shape
    X_test_flat = X_test.reshape((nsamples, nx*ny))
    return model.predict(X_test_flat)
