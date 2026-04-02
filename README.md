# Cryptocurrency Price Prediction using LSTM

## Overview
This project predicts Bitcoin prices using an LSTM neutral network.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   **Note**: This project specifically uses `multitasking==0.0.9` to ensure compatibility with Python 3.8 and `yfinance`.

3. Run the Web Website (Streamlit):
   ```bash
   streamlit run app.py
   ```

## Files
- `data_loader.py`: Fetches data from Yahoo/CoinGecko/Synthetic.
- `preprocessing.py`: Scales and sequences data.
- `model.py`: LSTM architecture.
- `main.py`: Entry point.
