import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import os

from data_loader import load_data
from preprocessing import preprocess_data
from model import build_model, train_model

# Constants
TICKER = 'BTC-USD'
START_DATE = '2018-01-01'
LOOK_BACK = 60
EPOCHS = 10  # Reduced for quicker initial run
BATCH_SIZE = 32

def main():
    # 1. Load Data
    print(f"Loading data for {TICKER}...")
    try:
        data, _ = load_data(TICKER, start_date=START_DATE)
        print(f"Data loaded. Shape: {data.shape}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Preprocess Data
    print("Preprocessing data...")
    try:
        X_train, y_train, X_test, y_test, scaler = preprocess_data(data, LOOK_BACK)
        print(f"Training data shape: {X_train.shape}")
        print(f"Testing data shape: {X_test.shape}")
    except Exception as e:
        print(f"Error preprocessing data: {e}")
        return

    # 3. Build Model
    print("Building model...")
    model = build_model((X_train.shape[1], 1))
    
    # 4. Train Model
    print("Training model...")
    try:
        train_model(model, X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
    except Exception as e:
        print(f"Error training model: {e}")
        return
    
    # 5. Predict
    print("Predicting...")
    train_predict = model.predict(X_train)
    test_predict = model.predict(X_test)
    
    # 6. Inverse Transform (to get actual prices)
    train_predict = scaler.inverse_transform(train_predict)
    y_train_orig = scaler.inverse_transform([y_train])
    test_predict = scaler.inverse_transform(test_predict)
    y_test_orig = scaler.inverse_transform([y_test])
    
    # 7. Evaluate
    print("Evaluating...")
    # Calculate RMSE
    train_rmse = math.sqrt(mean_squared_error(y_train_orig[0], train_predict[:,0]))
    test_rmse = math.sqrt(mean_squared_error(y_test_orig[0], test_predict[:,0]))
    
    print(f'Train RMSE: {train_rmse}')
    print(f'Test RMSE: {test_rmse}')
    
    # Calculate MAE
    train_mae = mean_absolute_error(y_train_orig[0], train_predict[:,0])
    test_mae = mean_absolute_error(y_test_orig[0], test_predict[:,0])
    
    print(f'Train MAE: {train_mae}')
    print(f'Test MAE: {test_mae}')
    
    # 8. Visualization
    print("Generating plot...")
    plt.figure(figsize=(16,8))
    plt.title(f'{TICKER} Price Prediction')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    
    # Original data
    plt.plot(data.index, data['Close'], label='Original Price', alpha=0.6)
    
    # Train Predictions
    # Calculate indices for plotting
    train_len = int(len(data) * 0.8) if len(data) > 0 else 0
    
    # X_train starts at Look_back index of the training set
    # The training set is data[:train_len]
    # So X_train corresponds to data.index[LOOK_BACK : train_len] (approx, check lengths)
    
    # To be precise:
    # len(X_train) = train_len - LOOK_BACK
    train_dates = data.index[LOOK_BACK : LOOK_BACK + len(train_predict)]
    plt.plot(train_dates, train_predict, label='Train Prediction')
    
    # Test Predictions
    # Test data starts at train_len
    # X_test starts at LOOK_BACK into the test set
    # So absolute index is train_len + LOOK_BACK
    test_start_idx = train_len + LOOK_BACK
    
    if test_start_idx < len(data):
        test_dates = data.index[test_start_idx : test_start_idx + len(test_predict)]
        # Ensure lengths match
        if len(test_dates) == len(test_predict):
             plt.plot(test_dates, test_predict, label='Test Prediction')
        else:
            print(f"Warning: dimension mismatch for plotting test. Dates: {len(test_dates)}, Preds: {len(test_predict)}")
        
    plt.legend()
    plot_path = os.path.join(os.getcwd(), 'prediction_plot.png')
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")

if __name__ == '__main__':
    main()
