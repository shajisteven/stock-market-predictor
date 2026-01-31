import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
import plotly.graph_objects as go

# --- PAGE CONFIG ---
st.set_page_config(page_title="Stock Predictor", layout="wide")
st.title("📈 Interactive Stock Market Predictor")

# --- SIDEBAR INPUTS ---
st.sidebar.header("Model Configuration")
ticker_symbol = st.sidebar.text_input("Ticker Symbol", value="^GSPC")
confidence_threshold = st.sidebar.slider("Model Confidence Threshold", 0.5, 0.9, 0.6, 0.05)

st.sidebar.markdown("---")
st.sidebar.header("Chart Settings")
# User selects which Moving Averages to display
selected_mas = st.sidebar.multiselect(
    "Select Moving Averages to Show", 
    options=[10, 20, 50, 100, 200], 
    default=[50, 200]
)

# --- 1. DATA LOADING (Cached) ---
@st.cache_data
def load_data(ticker):
    try:
        data = yf.Ticker(ticker)
        data = data.history(period="max")
        # Basic Cleaning
        if "Dividends" in data.columns: del data["Dividends"]
        if "Stock Splits" in data.columns: del data["Stock Splits"]
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

data = load_data(ticker_symbol)

if not data.empty:
    # --- 2. DATA PREPROCESSING ---
    # Setup Target
    data["Target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)
    
    # Feature Engineering (Internal for the AI)
    # The AI uses a fixed set of horizons to learn patterns
    horizons = [2, 5, 60, 250, 1000]
    new_predictors = []

    for horizon in horizons:
        rolling_averages = data.rolling(horizon).mean()
        ratio_column = f"Close_Ratio_{horizon}"
        data[ratio_column] = data["Close"] / rolling_averages["Close"]
        trend_column = f"Trend_{horizon}"
        data[trend_column] = data.shift(1).rolling(horizon).sum()["Target"]
        new_predictors += [ratio_column, trend_column]

    data = data.dropna()

    # --- 3. TRAIN MODEL ---
    @st.cache_resource
    def train_model(data, predictors, threshold):
        # Train on all data except the last 200 rows (reserve for validation/charting)
        # We increase validation set size so the chart looks interesting
        split_point = -200
        train = data.iloc[:split_point]
        test = data.iloc[split_point:]
        
        model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)
        model.fit(train[predictors], train["Target"])
        
        preds = model.predict_proba(test[predictors])[:,1]
        preds = pd.Series(preds, index=test.index)
        preds[preds >= threshold] = 1
        preds[preds < threshold] = 0
        
        combined = pd.concat([test["Target"], preds], axis=1)
        combined.columns = ["Target", "Predictions"]
        return combined, test

    results, test_data = train_model(data, new_predictors, confidence_threshold)

    # --- 4. DATE RANGE SELECTOR (Visual Zoom) ---
    # We allow the user to filter the chart view without retraining the model
    min_date = test_data.index.min().date()
    max_date = test_data.index.max().date()
    
    st.subheader("Stock Chart with AI Signals")
    
    # Date Range Slider
    start_date, end_date = st.slider(
        "Select Date Range for Chart",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="YYYY-MM-DD"
    )
    
    # Filter data based on slider
    chart_data = test_data.loc[str(start_date):str(end_date)]
    chart_results = results.loc[str(start_date):str(end_date)]

    # --- 5. PLOTTING ---
    fig = go.Figure()

    # 1. Plot Actual Price
    fig.add_trace(go.Scatter(
        x=chart_data.index, 
        y=chart_data["Close"], 
        name="Stock Price",
        line=dict(color="blue", width=2)
    ))

    # 2. Plot User-Selected Moving Averages
    # We calculate these on the fly based on the user's selection
    for ma in selected_mas:
        # Calculate MA on the full dataset first to avoid gaps, then slice
        full_ma = data["Close"].rolling(window=ma).mean()
        sliced_ma = full_ma.loc[chart_data.index]
        
        fig.add_trace(go.Scatter(
            x=sliced_ma.index,
            y=sliced_ma,
            name=f"{ma}-Day MA",
            line=dict(width=1, dash='dot')
        ))

    # 3. Plot Buy Signals (Green Triangles)
    buy_signals = chart_data[chart_results["Predictions"] == 1]
    fig.add_trace(go.Scatter(
        x=buy_signals.index, 
        y=buy_signals["Close"], 
        mode="markers", 
        marker=dict(color="green", size=12, symbol="triangle-up"),
        name="AI Buy Signal"
    ))

    fig.update_layout(height=600, xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(fig, use_container_width=True)

    # Precision Score for the selected period
    if not chart_results.empty:
        score = precision_score(chart_results["Target"], chart_results["Predictions"], zero_division=0)
        st.caption(f"Precision in this view: {score:.2%} (How often the AI was right when it said 'Buy')")

else:
    st.warning("Please enter a valid Ticker Symbol.")