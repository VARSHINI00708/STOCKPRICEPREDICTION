# How to Run the LSTM Price Predictor Website

Follow these steps to set up and run the interactive price prediction dashboard on your local machine.

## Prerequisites
- Python 3.8 or higher installed.
- Internet connection (to fetch market data).

## Step-by-step Procedure

### 1. Open Terminal
Open your terminal (PowerShell, Command Prompt, or terminal in VS Code) and navigate to the project directory:
```powershell
cd "c:\Users\Selvaraj\Documents\INTERNSHIPS\ALONGLIVE\DATA SCIENCE\TASK 2"
```

### 2. Install Dependencies
It is recommended to install the required libraries. Run the following command:
```powershell
python -m pip install -r requirements.txt
```
> [!NOTE]
> If you have a virtual environment (`.venv`), ensure it is activated before installing.

### 3. Run the Streamlit App
Launch the web application using the following command:
```powershell
python -m streamlit run app.py
```

### 4. Access the Website
Once the command is running, you will see a local URL in your terminal (usually `http://localhost:8501`). 
- **Open your browser** and go to that URL.
- The website should load with the "LSTM Price Predictor" interface.

## Using the Dashboard
1. **Enter Ticker**: In the sidebar, enter a symbol (e.g., `BTC-USD`, `AAPL`, or `TCS.NS` for NSE stocks).
2. **Configure Settings**: Adjust the "Start Date", "Look Back Days", and "Training Epochs" as needed.
3. **Predict**: Click the **"Predict"** button.
4. **Wait for Training**: The app will download data and train the model (this takes a few seconds/minutes depending on the epochs).
5. **Analyze Results**: View the "Overall Sentiment", "Predicted Price", and the interactive "Forecast Analysis Chart".

---
**Note**: To stop the website, go back to your terminal and press `Ctrl + C`.
