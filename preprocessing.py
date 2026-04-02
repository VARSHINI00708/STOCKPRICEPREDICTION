import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def create_dataset(dataset, look_back=60):
    """
    Converts an array of values into a dataset matrix.
    """
    X, Y = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), 0]
        X.append(a)
        Y.append(dataset[i + look_back, 0])
    return np.array(X), np.array(Y)

def preprocess_data(data, look_back=60):
    """
    Normalizes data and splits into train/test sets.
    Returns X_train, y_train, X_test, y_test, scaler, and the raw test data (for plotting/evaluation)
    """
    # Filter only 'Close' price
    # yfinance returns a MultiIndex column if not handled, but usually it's simple. 
    # We will ensure we select just the 'Close' column.
    if 'Close' not in data.columns:
         raise ValueError("Data must likely contain a 'Close' column")

    data_close = data[['Close']].values.astype('float32')
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data_close)
    
    train_size = int(len(scaled_data) * 0.8)
    test_size = len(scaled_data) - train_size
    train, test = scaled_data[0:train_size,:], scaled_data[train_size:len(scaled_data),:]
    
    X_train, y_train = create_dataset(train, look_back)
    X_test, y_test = create_dataset(test, look_back)
    
    # Reshape input to be [samples, time steps, features]
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    return X_train, y_train, X_test, y_test, scaler
