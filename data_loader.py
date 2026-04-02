import yfinance as yf
import pandas as pd
import requests
import io
import numpy as np

def load_data(ticker='BTC-USD', start_date='2015-01-01', end_date=None):
    """
    Downloads historical data for a given ticker.
    1. Tries yfinance.
    2. Tries direct Yahoo download with User-Agent.
    3. Tries CoinMetrics GitHub CSV (Real Data Fallback for BTC).
    4. Generates synthetic data as absolute last resort (Ticker-aware).
    Returns (data, source_name)
    """
    print(f"Attempting to download data for {ticker}...")
    
    # Method 1: yfinance
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if not data.empty and len(data) > 10:
             print("Loaded via yfinance.")
             return data, "Live Market Data (yfinance)"
    except Exception as e:
        print(f"yfinance failed: {e}")

    # Method 2: Yahoo Chart API (v8) - Highly Reliable JSON format
    print(f"Attempting Chart API for {ticker}...")
    try:
        p1 = int(pd.Timestamp(start_date).timestamp())
        p2 = int(pd.Timestamp("now").timestamp()) if end_date is None else int(pd.Timestamp(end_date).timestamp())
        
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d&events=history"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            json_data = r.json()
            res = json_data['chart']['result'][0]
            timestamps = res['timestamp']
            quotes = res['indicators']['quote'][0]
            
            df = pd.DataFrame({
                'Date': pd.to_datetime(timestamps, unit='s'),
                'Open': quotes['open'],
                'High': quotes['high'],
                'Low': quotes['low'],
                'Close': quotes['close'],
                'Volume': quotes['volume']
            })
            df.set_index('Date', inplace=True)
            df.dropna(subset=['Close'], inplace=True)
            
            if len(df) > 10:
                print("Loaded via Chart API.")
                return df, "Live Market Data (Yahoo API)"
    except Exception as e:
        print(f"Chart API failed: {e}")

    # Method 3: Direct Yahoo Download with Headers (CSV)
    print("Attempting direct CSV download from Yahoo...")
    try:
        period1 = int(pd.Timestamp(start_date).timestamp())
        period2 = int(pd.Timestamp("now").timestamp()) if end_date is None else int(pd.Timestamp(end_date).timestamp())
        
        url = f"https://query1.finance.yahoo.com/v7/finance/download/{ticker}?period1={period1}&period2={period2}&interval=1d&events=history&includeAdjustedClose=true"
        headers = {'User-Agent': 'Mozilla/5.0'}
        
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            df = pd.read_csv(io.StringIO(response.text))
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            print("Loaded via direct request.")
            return df, "Live Market Data (Direct Yahoo)"
        else:
            print(f"Direct download failed: {response.status_code}")
    except Exception as e:
        print(f"Direct download error: {e}")

    # Method 3: CoinMetrics GitHub CSV (Real Data Fallback for BTC)
    if ticker == 'BTC-USD':
        print("Attempting to fetch data from CoinMetrics GitHub...")
        try:
            url = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
            df = pd.read_csv(url, usecols=['time', 'PriceUSD'])
            
            # Rename columns to match yfinance structure
            df.rename(columns={'time': 'Date', 'PriceUSD': 'Close'}, inplace=True)
            
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # Filter by start date
            df = df[df.index >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df.index <= pd.to_datetime(end_date)]
            
            # Add missing columns (Open, High, Low, Volume) by copying Close
            # This is an approximation sufficient for 'Close' based prediction
            df['Open'] = df['Close']
            df['High'] = df['Close']
            df['Low'] = df['Close']
            df['Volume'] = 0
            df['Adj Close'] = df['Close']
            
            print(f"Successfully loaded {len(df)} rows from CoinMetrics.")
            return df, "Historical Data (CoinMetrics)"
        except Exception as e:
            print(f"CoinMetrics fallback failed: {e}")

    # Method 4: Synthetic Data (Last Resort)
    print("Generating synthetic data (absolute last resort)...")
    end_dt = pd.Timestamp("now") if end_date is None else pd.Timestamp(end_date)
    dates = pd.date_range(start=start_date, end=end_dt, freq='D')
    
    # Determine realistic base price
    # Indian stocks usually range 100-5000, BTC 50000, ETH 3000
    base_price = 500.0  # Default for unknown stocks
    if 'BTC' in ticker: base_price = 60000.0
    elif 'ETH' in ticker: base_price = 3000.0
    elif '.NS' in ticker or '.BO' in ticker:
        if 'COAL' in ticker: base_price = 450.0  # Approx Coal India
        elif 'RELI' in ticker: base_price = 2500.0 # Approx Reliance
        else: base_price = 1000.0
    
    # Random walk with drift
    np.random.seed(42)
    returns = np.random.normal(loc=0.0002, scale=0.015, size=len(dates))
    price_path = base_price * (1 + returns).cumprod()
    
    df = pd.DataFrame({'Close': price_path}, index=dates)
    df['Open'] = df['Close'] * (1 - 0.005) # Small variation
    df['High'] = df['Close'] * 1.01
    df['Low'] = df['Close'] * 0.99
    df['Volume'] = 1000000
    df['Adj Close'] = df['Close']
    
    return df, f"Simulated Data (Ticker-Aware: {ticker})"
