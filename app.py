import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import math
import os

from data_loader import load_data
from preprocessing import preprocess_data
from model import build_model, train_model

# Page config
st.set_page_config(page_title="LSTM Price Predictor", layout="wide")

st.title("🚀 Multi-Asset Price Prediction using LSTM")
st.markdown("""
This application uses a Long Short-Term Memory (LSTM) neural network to analyze historical price trends 
and predict future movements.
""")

# Sidebar
st.sidebar.header("🎯 Asset Configuration")
ticker_input = st.sidebar.text_input("Enter Ticker Symbol", value="RELIANCE.NS")

st.sidebar.markdown("""
**How to enter any share:**
- **Indian Stocks (NSE):** Add `.NS` (e.g., `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`)
- **Indian Stocks (BSE):** Add `.BO` (e.g., `500209.BO`)
- **Crypto:** Use `-USD` (e.g., `BTC-USD`, `ETH-USD`)
- **US Stocks:** e.g., `AAPL`, `TSLA`
""")

# Target Date Selection
latest_possible_data = datetime.now()
target_date = st.sidebar.date_input("Target Prediction Date", latest_possible_data + timedelta(days=1))

start_date = st.sidebar.date_input("Start Date", latest_possible_data - timedelta(days=365*3))
look_back = st.sidebar.slider("Look Back Days", 10, 100, 60)
epochs = st.sidebar.slider("Training Epochs", 1, 50, 10)

ticker = ticker_input.strip().upper()

# Data Loading
st.subheader(f"Data for {ticker}")
with st.spinner(f"Loading data for {ticker}..."):
    try:
        data, data_source = load_data(ticker, start_date=start_date.strftime('%Y-%m-%d'))
        latest_close = data['Close'].iloc[-1]
        latest_open = data['Open'].iloc[-1]
        latest_date = data.index[-1]
        
        # Data Source Badge
        src_color = "green" if "Live" in data_source else "orange"
        st.markdown(f"**Data Source:** :{src_color}[{data_source}]")
        
        if "Simulated" in data_source:
             st.warning("⚠️ Real-time data for this ticker is currently unavailable. Showing a realistic simulation.")

        # Currency Detection
        currency_symbol = "₹" if ticker.endswith(".NS") or ticker.endswith(".BO") else "$"
        currency_code = "INR" if currency_symbol == "₹" else "USD"
        
        # Display Latest Price Metric
        st.markdown(f"### 🗓️ Latest Available Data: {latest_date.strftime('%Y-%m-%d')}")
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Market Open", f"{currency_symbol}{latest_open:,.2f}")
        col_m2.metric("Market Close", f"{currency_symbol}{latest_close:,.2f}")
        
        # Trend
        day_change = latest_close - latest_open
        day_pct = (day_change / latest_open) * 100
        col_m3.metric("Day Change", f"{currency_symbol}{day_change:,.2f}", delta=f"{day_pct:.2f}%")
        
        # Plotly chart for raw data
        fig_raw = go.Figure()
        fig_raw.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close Price'))
        fig_raw.update_layout(title=f"{ticker} Historical Close Price", xaxis_title="Date", yaxis_title=f"Price ({currency_code})")
        st.plotly_chart(fig_raw, use_container_width=True)

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

# Validate Target Date
target_date_ts = pd.Timestamp(target_date)
if target_date_ts <= latest_date:
    st.sidebar.warning("Target date is in the past or today. The model will simulate a prediction using data available BEFORE that date.")

# Training Trigger
if st.button(f"Predict for {target_date.strftime('%Y-%m-%d')}"):
    st.divider()
    
    with st.status("Solving for Target Date...", expanded=True) as status:
        st.write("Preparing data...")
        
        # Determine relevant data slice for training
        if target_date_ts <= latest_date:
            # Historical prediction: use data only up to target_date - 1
            train_data = data[data.index < target_date_ts]
            if len(train_data) < look_back + 10:
                st.error("Not enough historical data before target date.")
                st.stop()
        else:
            train_data = data
            
        X_train, y_train, X_test, y_test, scaler = preprocess_data(train_data, look_back)
        
        st.write("Initializing Intelligence (LSTM)...")
        model = build_model((X_train.shape[1], 1))
        train_model(model, X_train, y_train, epochs=epochs, batch_size=32)
        
        st.write("Forecasting Path...")
        
        # --- Multi-step Forecasting Logic ---
        forecast_dates = []
        forecast_values = []
        
        # Start from the end of our training data
        current_seq = train_data[['Close']].values[-look_back:]
        last_data_point = train_data.index[-1]
        
        # Normalize to start of day to avoid off-by-one due to time-of-day (e.g., 21:00 UTC)
        current_date = pd.Timestamp(last_data_point.date())
        
        # How many steps to reach target?
        days_to_target = (target_date_ts - current_date).days
        
        if days_to_target <= 0:
            # Edge case: Target is exactly current or very close
            days_to_target = 1 
            
        # Limit future steps to prevent runaway inaccuracy (max 30 days)
        if days_to_target > 30:
            st.warning("Forecasting more than 30 days ahead significantly reduces accuracy. Capping at 30 days.")
            days_to_target = 30
            
        temp_seq = scaler.transform(current_seq)
        
        for i in range(days_to_target):
            # Predict one day ahead
            input_batch = np.reshape(temp_seq, (1, look_back, 1))
            pred_scaled = model.predict(input_batch)
            
            # Record result
            forecast_val = scaler.inverse_transform(pred_scaled)[0][0]
            current_date = current_date + timedelta(days=1)
            
            forecast_dates.append(current_date)
            forecast_values.append(forecast_val)
            
            # Update sequence (append new, slide out old)
            temp_seq = np.append(temp_seq[1:], pred_scaled)
            temp_seq = temp_seq.reshape(look_back, 1)

        # Final Target Prediction
        final_pred = forecast_values[-1]
        
        status.update(label="Forecast Complete!", state="complete", expanded=False)

    # Prediction Result Header
    st.subheader(f"🔮 Prediction for {forecast_dates[-1].strftime('%Y-%m-%d')}")
    st.write(f"Based on trends ending {train_data.index[-1].strftime('%Y-%m-%d')}:")
    
    # Calculate change from the start of forecast
    initial_price = train_data['Close'].iloc[-1]
    total_change = final_pred - initial_price
    total_pct = (total_change / initial_price) * 100
    
    # Sentiment
    sentiment = "BULLISH 🚀" if total_change > 0 else "BEARISH 📉"
    sentiment_color = "green" if total_change > 0 else "red"
    st.markdown(f"### Overall Sentiment: :{sentiment_color}[{sentiment}]")
    
    res_col1, res_col2 = st.columns(2)
    res_col1.metric("Predicted Price", f"{currency_symbol}{final_pred:,.2f}", 
                   delta=f"{currency_symbol}{total_change:,.2f} ({total_pct:.2f}%)")
    
    st.info(f"The model predicts the price will { 'rise' if total_change > 0 else 'fall' } by the target date.")

    # Visualization
    st.subheader("Forecast Analysis Chart")
    
    fig_pred = go.Figure()
    
    # Historical Data
    fig_pred.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Actual Price (History)', opacity=0.3, line=dict(color='gray')))
    
    # Training Data (for past-date predictions)
    fig_pred.add_trace(go.Scatter(x=train_data.index, y=train_data['Close'], name='Training Range', line=dict(color='blue', width=1)))
    
    # Forecast Path
    path_dates = [train_data.index[-1]] + forecast_dates
    path_values = [train_data['Close'].iloc[-1]] + forecast_values
    
    fig_pred.add_trace(go.Scatter(x=path_dates, y=path_values, 
                                 name='Projected Path', line=dict(color='gold', width=3, dash='dash')))
    
    # Target Point marker
    fig_pred.add_trace(go.Scatter(x=[forecast_dates[-1]], y=[final_pred], 
                                 mode='markers+text', name='Target Prediction',
                                 marker=dict(size=12, color='gold', symbol='star'),
                                 text=[f"{currency_symbol}{final_pred:,.2f}"], textposition="top center"))

    fig_pred.update_layout(title=f"{ticker} Forecast Journey to {forecast_dates[-1].strftime('%b %d, %Y')}", 
                          xaxis_title="Date", yaxis_title=f"Price ({currency_code})")
    st.plotly_chart(fig_pred, use_container_width=True)
    
    if days_to_target > 1:
        st.caption(f"Note: This is a {days_to_target}-day recursive forecast. Predictions further in the future are less reliable.")
    
    st.balloons()

st.sidebar.markdown("---")
st.sidebar.info("Developed by Antigravity")
st.sidebar.markdown("**Note:** Market prediction carries significant risk.")
