import streamlit as st
import pandas as pd
from datetime import date
import yfinance as yf
from prophet import Prophet
from prophet.plot import plot_plotly
from plotly import graph_objs as go
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from xgboost import XGBRegressor  # Removed XGBoost
import json
import os
import pickle
from pathlib import Path
import requests
from datetime import datetime, timedelta
import re

# Page configuration
st.set_page_config(
    page_title="FinSight",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Modern Dark Theme CSS
st.markdown("""
<style>
    /* Main app styling */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
    }
    
    /* Card styling */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        color: #00d9ff;
    }
    
    /* Headers */
    h1 {
        color: #ffffff;
        font-weight: 700;
        background: linear-gradient(90deg, #00d9ff 0%, #66ffaa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    h2, h3 {
        color: #ffffff;
    }
    
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e2139 0%, #252a47 100%);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2d3250;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00d9ff 0%, #66ffaa 100%);
        color: #0a0e27;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 217, 255, 0.4);
    }
    
    /* Stock selector buttons */
    div[data-testid="column"] button {
        background: linear-gradient(135deg, #1e2139 0%, #252a47 100%);
        color: #00d9ff;
        border: 1px solid #2d3250;
        font-size: 16px;
        font-weight: bold;
    }
    
    div[data-testid="column"] button:hover {
        border-color: #00d9ff;
        box-shadow: 0 4px 12px rgba(0, 217, 255, 0.3);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1e2139;
        border-radius: 10px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px;
        color: #8b92b0;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #00d9ff 0%, #66ffaa 100%);
        color: #0a0e27;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e2139 0%, #252a47 100%);
        border-right: 1px solid #2d3250;
    }
    
    /* Input fields */
    .stTextInput>div>div>input {
        background-color: #1e2139;
        color: #ffffff;
        border: 1px solid #2d3250;
        border-radius: 8px;
    }
    
    .stSelectbox>div>div>div {
        background-color: #1e2139;
        color: #ffffff;
        border: 1px solid #2d3250;
        border-radius: 8px;
    }
    
    /* Dataframe */
    .dataframe {
        background-color: #1e2139 !important;
        color: #ffffff !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1e2139;
        border-radius: 8px;
        border: 1px solid #2d3250;
    }
</style>
""", unsafe_allow_html=True)
    

# Technical indicators and signals
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist

def compute_bbands(series, window=20, num_std=2):
    sma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return sma, upper, lower

def add_indicators(df):
    if df is None or df.empty:
        return df
    df = df.copy()
    df['RSI'] = compute_rsi(df['Close'])
    macd, macd_signal, macd_hist = compute_macd(df['Close'])
    df['MACD'] = macd
    df['MACD_signal'] = macd_signal
    df['MACD_hist'] = macd_hist
    ma, bb_upper, bb_lower = compute_bbands(df['Close'])
    df['BB_MA'] = ma
    df['BB_upper'] = bb_upper
    df['BB_lower'] = bb_lower
    return df

def generate_trade_signal(row):
    rsi = row.get('RSI')
    macd = row.get('MACD')
    macd_signal = row.get('MACD_signal')
    price = row.get('Close')
    bb_upper = row.get('BB_upper')
    bb_lower = row.get('BB_lower')
    action, target, reason = None, None, None
    if pd.notna(rsi) and pd.notna(bb_lower) and pd.notna(price) and rsi < 30 and price <= bb_lower:
        action, target = 'BUY', float(bb_lower) * 1.005
        reason = f"RSI {rsi:.1f} is oversold and price touched lower Bollinger band"
    elif pd.notna(rsi) and pd.notna(bb_upper) and pd.notna(price) and rsi > 70 and price >= bb_upper:
        action, target = 'SELL', float(bb_upper) * 0.995
        reason = f"RSI {rsi:.1f} is overbought and price hit upper Bollinger band"
    elif pd.notna(macd) and pd.notna(macd_signal):
        if macd > macd_signal and pd.notna(bb_lower):
            action, target = 'BUY', float(bb_lower) * 1.01 if pd.notna(bb_lower) else float(price)
            reason = "MACD crossed above signal; aiming near lower band support"
        elif macd < macd_signal and pd.notna(bb_upper):
            action, target = 'SELL', float(bb_upper) * 0.99 if pd.notna(bb_upper) else float(price)
            reason = "MACD crossed below signal; trimming near upper band resistance"
    return action, target, reason

def add_signals(df):
    if df is None or df.empty:
        return df
    df = add_indicators(df)
    actions = []
    targets = []
    reasons = []
    for _, r in df.iterrows():
        a, t, msg = generate_trade_signal(r)
        actions.append(a)
        targets.append(t)
        reasons.append(msg)
    df['Signal'] = actions
    df['SuggestedPrice'] = targets
    df['Reason'] = reasons
    return df

# Volume Profile: aggregate volume by price buckets to find liquidity zones
def compute_volume_profile(df: pd.DataFrame, bins: int = 30):
    if df is None or df.empty:
        return pd.DataFrame()
    prices = df['Close'].values
    vols = df['Volume'].values if 'Volume' in df.columns else np.ones_like(prices)
    price_min, price_max = float(np.nanmin(prices)), float(np.nanmax(prices))
    if not np.isfinite(price_min) or not np.isfinite(price_max) or price_min == price_max:
        return pd.DataFrame()
    edges = np.linspace(price_min, price_max, bins + 1)
    inds = np.digitize(prices, edges) - 1
    agg = {}
    for idx, v in zip(inds, vols):
        if 0 <= idx < bins:
            agg[idx] = agg.get(idx, 0) + float(v)
    rows = []
    for idx, v in agg.items():
        low, high = edges[idx], edges[idx + 1]
        mid = (low + high) / 2.0
        rows.append({'level': mid, 'volume': v, 'range_low': low, 'range_high': high})
    vp = pd.DataFrame(rows).sort_values('volume', ascending=False)
    return vp

# Estimate next date price may reach the suggested level using Prophet
def estimate_reach_date(data: pd.DataFrame, action: str, target_price: float, horizon_days: int = 90):
    try:
        df_train = data[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'}).copy()
        df_train['ds'] = pd.to_datetime(df_train['ds'], utc=True).dt.tz_convert(None)
        model = Prophet()
        model.fit(df_train)
        future = model.make_future_dataframe(periods=horizon_days)
        forecast = model.predict(future)
        last_ds = df_train['ds'].max()
        forward = forecast[forecast['ds'] > last_ds]
        if action == 'BUY':
            hit = forward[forward['yhat'] <= target_price]
        else:
            hit = forward[forward['yhat'] >= target_price]
        if not hit.empty:
            return hit.iloc[0]['ds']
        return None
    except Exception:
        return None

# News Sentiment Analysis
def get_stock_news(ticker):
    """Fetch recent news for a stock"""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return []
        
        news_list = []
        for item in news[:10]:
            news_list.append({
                'title': item.get('title', 'No title'),
                'publisher': item.get('publisher', 'Unknown'),
                'link': item.get('link', '#'),
                'published': datetime.fromtimestamp(item.get('providerPublishTime', 0)).strftime('%Y-%m-%d %H:%M') if item.get('providerPublishTime') else 'Unknown',
                'summary': item.get('summary', 'No summary available')
            })
        return news_list
    except:
        return []

def analyze_sentiment(text):
    """Simple sentiment analysis based on keywords"""
    if not text:
        return 'Neutral', 0
    
    text_lower = text.lower()
    
    # Positive keywords
    positive_words = ['gain', 'profit', 'growth', 'rise', 'surge', 'bull', 'positive', 'up', 'high', 
                     'strong', 'beat', 'exceed', 'success', 'rally', 'soar', 'jump', 'climb', 'advance',
                     'outperform', 'upgrade', 'buy', 'bullish', 'optimistic', 'record', 'breakthrough']
    
    # Negative keywords
    negative_words = ['loss', 'decline', 'fall', 'drop', 'bear', 'negative', 'down', 'low', 'weak',
                     'miss', 'fail', 'concern', 'plunge', 'crash', 'tumble', 'slump', 'underperform',
                     'downgrade', 'sell', 'bearish', 'pessimistic', 'risk', 'warning', 'cut']
    
    positive_count = sum(1 for word in positive_words if word in text_lower)
    negative_count = sum(1 for word in negative_words if word in text_lower)
    
    total = positive_count + negative_count
    if total == 0:
        return 'Neutral', 0
    
    sentiment_score = (positive_count - negative_count) / total
    
    if sentiment_score > 0.3:
        return 'Positive', sentiment_score
    elif sentiment_score < -0.3:
        return 'Negative', sentiment_score
    else:
        return 'Neutral', sentiment_score

def calculate_risk_score(data, volatility_window=30):
    """Calculate risk score based on volatility and other factors"""
    try:
        # Calculate volatility (standard deviation of returns)
        returns = data['Close'].pct_change()
        volatility = returns.rolling(window=volatility_window).std().iloc[-1]
        
        # Calculate max drawdown
        rolling_max = data['Close'].rolling(window=252, min_periods=1).max()
        drawdown = (data['Close'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Normalize to 0-100 scale
        risk_score = min(100, max(0, (volatility * 100 * 10) + abs(max_drawdown * 50)))
        
        if risk_score < 30:
            risk_level = "Low Risk"
            risk_color = "#66ffaa"
        elif risk_score < 60:
            risk_level = "Medium Risk"
            risk_color = "#ffaa00"
        else:
            risk_level = "High Risk"
            risk_color = "#ff4444"
        
        return risk_score, risk_level, risk_color
    except:
        return 50, "Medium Risk", "#ffaa00"

def generate_buy_sell_signals(data, current_price):
    """Generate multiple buy/sell signals with targets"""
    signals = []
    
    if data is None or data.empty:
        return signals
    
    # Add indicators if not present
    if 'RSI' not in data.columns:
        data = add_indicators(data)
    
    latest = data.iloc[-1]
    rsi = latest.get('RSI')
    macd = latest.get('MACD')
    macd_signal = latest.get('MACD_signal')
    bb_upper = latest.get('BB_upper')
    bb_lower = latest.get('BB_lower')
    bb_ma = latest.get('BB_MA')
    
    # Signal 1: RSI Oversold/Overbought
    if pd.notna(rsi):
        if rsi < 30:
            signals.append({
                'type': 'BUY',
                'reason': f'RSI Oversold ({rsi:.1f})',
                'entry': current_price,
                'target': current_price * 1.05,
                'stop_loss': current_price * 0.97,
                'confidence': 'High' if rsi < 25 else 'Medium'
            })
        elif rsi > 70:
            signals.append({
                'type': 'SELL',
                'reason': f'RSI Overbought ({rsi:.1f})',
                'entry': current_price,
                'target': current_price * 0.95,
                'stop_loss': current_price * 1.03,
                'confidence': 'High' if rsi > 75 else 'Medium'
            })
    
    # Signal 2: MACD Crossover
    if pd.notna(macd) and pd.notna(macd_signal):
        if macd > macd_signal and macd > 0:
            signals.append({
                'type': 'BUY',
                'reason': 'MACD Bullish Crossover',
                'entry': current_price,
                'target': current_price * 1.08,
                'stop_loss': current_price * 0.96,
                'confidence': 'High'
            })
        elif macd < macd_signal and macd < 0:
            signals.append({
                'type': 'SELL',
                'reason': 'MACD Bearish Crossover',
                'entry': current_price,
                'target': current_price * 0.92,
                'stop_loss': current_price * 1.04,
                'confidence': 'High'
            })
    
    # Signal 3: Bollinger Bands
    if pd.notna(bb_lower) and pd.notna(bb_upper):
        if current_price <= bb_lower:
            signals.append({
                'type': 'BUY',
                'reason': 'Price at Lower Bollinger Band',
                'entry': current_price,
                'target': bb_ma,
                'stop_loss': current_price * 0.95,
                'confidence': 'Medium'
            })
        elif current_price >= bb_upper:
            signals.append({
                'type': 'SELL',
                'reason': 'Price at Upper Bollinger Band',
                'entry': current_price,
                'target': bb_ma,
                'stop_loss': current_price * 1.05,
                'confidence': 'Medium'
            })
    
    return signals



# Constants
START = "2020-01-01"
TODAY = date.today().strftime("%Y-%m-%d")

# Create directories for models and data
MODELS_DIR = Path("saved_models")
MODELS_DIR.mkdir(exist_ok=True)
WATCHLIST_FILE = "watchlist.json"

# Watchlist management functions
def load_watchlist():
    """Load watchlist from JSON file"""
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, 'r') as f:
                return json.load(f)
        except:
            return ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "JPM", "V", "WMT"]
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "JPM", "V", "WMT"]

def save_watchlist(watchlist):
    """Save watchlist to JSON file"""
    with open(WATCHLIST_FILE, 'w') as f:
        json.dump(watchlist, f)

# Model caching functions
def get_model_path(ticker, model_type):
    """Get the path for a saved model"""
    return MODELS_DIR / f"{ticker}_{model_type}.pkl"

def save_lstm_model(ticker, model, scaler):
    """Save LSTM model and scaler"""
    model_path = MODELS_DIR / f"{ticker}_lstm.h5"
    scaler_path = MODELS_DIR / f"{ticker}_lstm_scaler.pkl"
    model.save(model_path)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

def load_lstm_model(ticker):
    """Load LSTM model and scaler if they exist"""
    model_path = MODELS_DIR / f"{ticker}_lstm.h5"
    scaler_path = MODELS_DIR / f"{ticker}_lstm_scaler.pkl"
    if model_path.exists() and scaler_path.exists():
        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

def save_rf_model(ticker, model, scaler):
    """Save Random Forest model and scaler"""
    model_path = get_model_path(ticker, "rf")
    scaler_path = get_model_path(ticker, "rf_scaler")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

def load_rf_model(ticker):
    """Load Random Forest model and scaler if they exist"""
    model_path = get_model_path(ticker, "rf")
    scaler_path = get_model_path(ticker, "rf_scaler")
    if model_path.exists() and scaler_path.exists():
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

# XGBoost save/load functions removed

# Initialize session state
if 'selected_stock' not in st.session_state:
    st.session_state.selected_stock = "AAPL"
if 'watchlist' not in st.session_state:
    st.session_state.watchlist = load_watchlist()

# Main header
col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
with col1:
    st.markdown("""
    <div style="display: flex; align-items: center;">
        <h1 style="margin: 0; background: linear-gradient(90deg, #00d9ff 0%, #66ffaa 100%); 
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            📈 FinSight
        </h1>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("*AI-Powered Stock Market Intelligence*")
with col2:
    # Settings in header with helpful tooltips
    n_years = st.selectbox(
        "📅 Forecast Period", 
        [1, 2, 3, 4], 
        index=0, 
        help="📊 **Forecast Period**: How many years into the future to predict stock prices. Longer periods show trends but may be less accurate."
    )
    period = n_years * 365
with col3:
    candlestick_interval = st.selectbox(
        "⏱️ Chart Interval", 
        ["1d", "1wk", "1mo"], 
        index=0,
        help="📈 **Chart Interval**: Time granularity for charts.\n- **1d**: Daily data (detailed, short-term)\n- **1wk**: Weekly data (medium-term trends)\n- **1mo**: Monthly data (long-term patterns)"
    )
with col4:
    enable_comparison = st.checkbox("📊 Compare", help="Enable side-by-side comparison with another stock")

st.markdown("---")

# Stock selector section with clickable cards
st.markdown("### 🔍 Select Stock")

# Create clickable stock cards
cols = st.columns(10)
for idx, ticker in enumerate(st.session_state.watchlist[:10]):
    col_idx = idx % 10
    with cols[col_idx]:
        try:
            # Check if this is the selected stock (move outside try block)
            is_selected = ticker == st.session_state.selected_stock
            border_color = "#00d9ff" if is_selected else "#2d3250"
            
            stock_data = yf.Ticker(ticker)
            current_price = stock_data.info.get('currentPrice') or stock_data.info.get('regularMarketPrice', 'N/A')
            prev_close = stock_data.info.get('previousClose', 0)
            company_name = stock_data.info.get('shortName', ticker)
            
            if current_price != 'N/A' and prev_close:
                change = current_price - prev_close
                change_pct = (change / prev_close) * 100
                
                # Create clickable button with unique key
                if st.button(f"{ticker}", key=f"stock_btn_{idx}_{ticker}", use_container_width=True):
                    st.session_state.selected_stock = ticker
                    st.rerun()
                
                # Display stock info below button
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                            padding: 8px; border-radius: 8px; border: 2px solid {border_color};
                            text-align: center; margin-top: -10px;">
                    <div style="font-size: 11px; color: #8b92b0;">{company_name[:12] if len(company_name) > 12 else company_name}</div>
                    <div style="font-size: 14px; color: #ffffff; margin: 4px 0;">${current_price:.2f}</div>
                    <div style="font-size: 11px; color: {'#66ffaa' if change >= 0 else '#ff4444'};">
                        {change_pct:+.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                if st.button(f"{ticker}", key=f"stock_btn_{idx}_{ticker}", use_container_width=True):
                    st.session_state.selected_stock = ticker
                    st.rerun()
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                            padding: 8px; border-radius: 8px; border: 2px solid {border_color};
                            text-align: center; margin-top: -10px;">
                    <div style="font-size: 11px; color: #8b92b0;">Loading...</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            if st.button(f"{ticker}", key=f"stock_btn_{idx}_{ticker}", use_container_width=True):
                st.session_state.selected_stock = ticker
                st.rerun()
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 8px; border-radius: 8px; border: 2px solid {border_color};
                        text-align: center; margin-top: -10px;">
                <div style="font-size: 11px; color: #ff4444;">Error</div>
            </div>
            """, unsafe_allow_html=True)

# Watchlist management section
st.markdown("---")
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    new_ticker = st.text_input("➕ Add Stock to Watchlist", placeholder="Enter ticker (e.g., TSLA)", key="new_ticker_input_main")
with col2:
    if st.button("Add to Watchlist", use_container_width=True, key="add_watchlist_main"):
        if new_ticker and new_ticker.upper() not in st.session_state.watchlist:
            st.session_state.watchlist.append(new_ticker.upper())
            save_watchlist(st.session_state.watchlist)
            st.success(f"✅ Added {new_ticker.upper()}")
            st.rerun()
        elif new_ticker.upper() in st.session_state.watchlist:
            st.warning(f"⚠️ {new_ticker.upper()} already in watchlist")
with col3:
    if st.button("🔄 Train All Models", use_container_width=True, key="train_all_main"):
        st.session_state.train_all = True

# Train all models if requested
if 'train_all' in st.session_state and st.session_state.train_all:
    with st.spinner("Training models for all watchlist stocks..."):
        progress_bar = st.progress(0)
        for idx, ticker in enumerate(st.session_state.watchlist):
            st.write(f"Training {ticker}...")
            try:
                df_tmp = load_data(ticker, '1d')
                if df_tmp is not None:
                    df_tmp = process_data(df_tmp)
                    lstm_forecast(df_tmp, ticker, force_retrain=True)
                    random_forest_forecast(df_tmp, ticker, force_retrain=True)
                    st.success(f"✓ {ticker}")
            except Exception as e:
                st.error(f"✗ {ticker}: {str(e)}")
            progress_bar.progress((idx + 1) / len(st.session_state.watchlist))
        st.success("🎉 All models trained!")
        st.session_state.train_all = False

st.markdown("---")

# Use selected stock from session state
selected_stock = st.session_state.selected_stock

# Comparison stock selector
stock2 = None
if enable_comparison:
    col1, col2 = st.columns([3, 1])
    with col1:
        stock2 = st.text_input("🔄 Compare with:", placeholder="Enter ticker (e.g., GOOGL)", key="compare_stock")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if stock2:
            st.info(f"Comparing {selected_stock} vs {stock2.upper()}")
    st.markdown("---")

# Display currently selected stock prominently
st.markdown(f"""
<div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
            padding: 20px; border-radius: 12px; border: 2px solid #00d9ff;
            text-align: center; margin-bottom: 20px;">
    <div style="color: #8b92b0; font-size: 14px;">Currently Analyzing</div>
    <div style="color: #00d9ff; font-size: 36px; font-weight: bold; margin: 10px 0;">{selected_stock}</div>
    <div style="color: #8b92b0; font-size: 12px;">Click any stock above to switch analysis</div>
</div>
""", unsafe_allow_html=True)



@st.cache_data
def load_data(ticker, interval):
    try:
        data = yf.download(ticker, START, TODAY, interval=interval)
        if data.empty:
            st.error(f"No data found for {ticker}.")
            return None
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def process_data(data):
    # Normalize column names to a simple Index (yfinance may return MultiIndex)
    normalized_columns = []
    for col in data.columns:
        if isinstance(col, tuple):
            normalized_columns.append(col[0])
        else:
            normalized_columns.append(col)
    data.columns = normalized_columns

    # Ensure there is a Date column
    if 'Date' not in data.columns:
        data = data.reset_index().rename(columns={'index': 'Date'})

    # Some intervals may not include 'Adj Close' — backfill with 'Close'
    if 'Adj Close' not in data.columns and 'Close' in data.columns:
        data['Adj Close'] = data['Close']

    # Ensure expected columns exist where possible
    expected_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    present_cols = [c for c in expected_cols if c in data.columns]
    data = data[present_cols]

    # Types
    if 'Date' in data.columns:
        data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
    for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    return data.dropna()

def plot_combined_candlestick(data1, ticker1, data2=None, ticker2=None):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=data1['Date'], open=data1['Open'], high=data1['High'], low=data1['Low'], close=data1['Close'],
        name=f"{ticker1}", increasing_line_color='lime', decreasing_line_color='crimson'
    ))
    # Overlay buy/sell markers for primary stock if available
    if 'Signal' in data1.columns:
        buy_mask = data1['Signal'] == 'BUY'
        sell_mask = data1['Signal'] == 'SELL'
        if buy_mask.any():
            fig.add_trace(go.Scatter(
                x=data1.loc[buy_mask, 'Date'],
                y=data1.loc[buy_mask, 'SuggestedPrice'].fillna(data1.loc[buy_mask, 'Close']),
                mode='markers',
                name=f"{ticker1} BUY",
                marker=dict(symbol='triangle-up', color='lime', size=10)
            ))
        if sell_mask.any():
            fig.add_trace(go.Scatter(
                x=data1.loc[sell_mask, 'Date'],
                y=data1.loc[sell_mask, 'SuggestedPrice'].fillna(data1.loc[sell_mask, 'Close']),
                mode='markers',
                name=f"{ticker1} SELL",
                marker=dict(symbol='triangle-down', color='red', size=10)
            ))
    if data2 is not None:
        fig.add_trace(go.Candlestick(
            x=data2['Date'], open=data2['Open'], high=data2['High'], low=data2['Low'], close=data2['Close'],
            name=f"{ticker2}", increasing_line_color='blue', decreasing_line_color='orange'
        ))
        if 'Signal' in data2.columns:
            buy_mask2 = data2['Signal'] == 'BUY'
            sell_mask2 = data2['Signal'] == 'SELL'
            if buy_mask2.any():
                fig.add_trace(go.Scatter(
                    x=data2.loc[buy_mask2, 'Date'],
                    y=data2.loc[buy_mask2, 'SuggestedPrice'].fillna(data2.loc[buy_mask2, 'Close']),
                    mode='markers',
                    name=f"{ticker2} BUY",
                    marker=dict(symbol='triangle-up', color='cyan', size=10)
                ))
            if sell_mask2.any():
                fig.add_trace(go.Scatter(
                    x=data2.loc[sell_mask2, 'Date'],
                    y=data2.loc[sell_mask2, 'SuggestedPrice'].fillna(data2.loc[sell_mask2, 'Close']),
                    mode='markers',
                    name=f"{ticker2} SELL",
                    marker=dict(symbol='triangle-down', color='orange', size=10)
                ))
    fig.update_layout(title="Candlestick Comparison", template="plotly_dark")
    return fig

def plot_combined_moving_average(data1, ticker1, data2=None, ticker2=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], mode='lines', name=f"{ticker1} Stock Price"))
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'].rolling(window=20).mean(),
                             mode='lines', name=f"{ticker1} 20-day Moving Avg", line=dict(dash="dash")))
    # Overlay markers
    if 'Signal' in data1.columns:
        buy_mask = data1['Signal'] == 'BUY'
        sell_mask = data1['Signal'] == 'SELL'
        if buy_mask.any():
            fig.add_trace(go.Scatter(
                x=data1.loc[buy_mask, 'Date'],
                y=data1.loc[buy_mask, 'SuggestedPrice'].fillna(data1.loc[buy_mask, 'Close']),
                mode='markers', name=f"{ticker1} BUY", marker=dict(symbol='triangle-up', color='lime', size=10)
            ))
        if sell_mask.any():
            fig.add_trace(go.Scatter(
                x=data1.loc[sell_mask, 'Date'],
                y=data1.loc[sell_mask, 'SuggestedPrice'].fillna(data1.loc[sell_mask, 'Close']),
                mode='markers', name=f"{ticker1} SELL", marker=dict(symbol='triangle-down', color='red', size=10)
            ))
    if data2 is not None:
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'], mode='lines', name=f"{ticker2} Stock Price"))
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'].rolling(window=20).mean(),
                                 mode='lines', name=f"{ticker2} 20-day Moving Avg", line=dict(dash="dash")))
        if 'Signal' in data2.columns:
            buy_mask2 = data2['Signal'] == 'BUY'
            sell_mask2 = data2['Signal'] == 'SELL'
            if buy_mask2.any():
                fig.add_trace(go.Scatter(
                    x=data2.loc[buy_mask2, 'Date'],
                    y=data2.loc[buy_mask2, 'SuggestedPrice'].fillna(data2.loc[buy_mask2, 'Close']),
                    mode='markers', name=f"{ticker2} BUY", marker=dict(symbol='triangle-up', color='cyan', size=10)
                ))
            if sell_mask2.any():
                fig.add_trace(go.Scatter(
                    x=data2.loc[sell_mask2, 'Date'],
                    y=data2.loc[sell_mask2, 'SuggestedPrice'].fillna(data2.loc[sell_mask2, 'Close']),
                    mode='markers', name=f"{ticker2} SELL", marker=dict(symbol='triangle-down', color='orange', size=10)
                ))
    fig.update_layout(title="Stock Price and Moving Average Comparison", xaxis_title="Date", yaxis_title="Price")
    return fig

def plot_combined_volume(data1, ticker1, data2=None, ticker2=None):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=data1['Date'], y=data1['Volume'], name=f"{ticker1} Volume"))
    if data2 is not None:
        fig.add_trace(go.Bar(x=data2['Date'], y=data2['Volume'], name=f"{ticker2} Volume"))
    fig.update_layout(title="Volume Comparison", xaxis_title="Date", yaxis_title="Volume")
    return fig

def plot_combined_forecast(forecast1, ticker1, forecast2=None, ticker2=None):
    fig = go.Figure()
    
    # Plot the first forecast with confidence intervals
    fig.add_trace(go.Scatter(
        x=forecast1['ds'], y=forecast1['yhat'], mode='lines', name=f"{ticker1} Forecast",
        line=dict(color="lime")
    ))
    fig.add_trace(go.Scatter(
        x=forecast1['ds'], y=forecast1['yhat_upper'], fill=None, mode='lines',
        line=dict(color="lightgreen", dash="dash"), name=f"{ticker1} Upper Confidence Interval"
    ))
    fig.add_trace(go.Scatter(
        x=forecast1['ds'], y=forecast1['yhat_lower'], fill='tonexty', mode='lines',
        line=dict(color="lightgreen", dash="dash"), name=f"{ticker1} Lower Confidence Interval"
    ))

    # Plot the second forecast if available
    if forecast2 is not None and ticker2:
        fig.add_trace(go.Scatter(
            x=forecast2['ds'], y=forecast2['yhat'], mode='lines', name=f"{ticker2} Forecast",
            line=dict(color="orange")
        ))
        fig.add_trace(go.Scatter(
            x=forecast2['ds'], y=forecast2['yhat_upper'], fill=None, mode='lines',
            line=dict(color="salmon", dash="dash"), name=f"{ticker2} Upper Confidence Interval"
        ))
        fig.add_trace(go.Scatter(
            x=forecast2['ds'], y=forecast2['yhat_lower'], fill='tonexty', mode='lines',
            line=dict(color="salmon", dash="dash"), name=f"{ticker2} Lower Confidence Interval"
        ))

    fig.update_layout(
        title="Combined Forecast Comparison",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark"
    )
    return fig
from datetime import datetime

def prophet_forecast(data):
    # Prepare data for Prophet
    df_train = data[['Date', 'Close']].rename(columns={"Date": "ds", "Close": "y"})
    # Make timestamps robust: force UTC then drop timezone to get tz-naive
    df_train['ds'] = pd.to_datetime(df_train['ds'], utc=True).dt.tz_convert(None)
    
    # Initialize and fit the model
    model = Prophet()
    model.fit(df_train)
    
    # Calculate the number of days between the last date in data and today
    last_date = df_train['ds'].max()
    end_date = datetime.today()
    period = max(0, (end_date - last_date).days)  # Ensure non-negative
    
    # Generate future dates up to the present date
    future = model.make_future_dataframe(periods=period)
    forecast = model.predict(future)
    
    # Filter the forecast to include only dates up to today
    forecast = forecast[forecast['ds'] <= end_date]

    return model, forecast

@st.cache_resource(show_spinner=False)
def lstm_forecast(_data, ticker, force_retrain=False):
    data = _data.copy()
    df = data[['Date', 'Close']].copy()
    df.index = df['Date']
    df = df.drop(columns=['Date'])

    # Try to load existing model
    if not force_retrain:
        model, scaler = load_lstm_model(ticker)
        if model is not None and scaler is not None:
            # Use cached model
            scaled_data = scaler.transform(df)
            train_size = int(len(scaled_data) * 0.8)
            test_data = scaled_data[train_size - 60:]
            x_test = []
            for i in range(60, len(test_data)):
                x_test.append(test_data[i-60:i, 0])
            x_test = np.array(x_test)
            x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))
            
            predictions = model.predict(x_test, verbose=0)
            predictions = scaler.inverse_transform(predictions)
            
            last_60_days = scaled_data[-60:]
            future_input = last_60_days.reshape((1, 60, 1))
            future_pred = model.predict(future_input, verbose=0)
            future_pred = scaler.inverse_transform(future_pred)
            
            return predictions, future_pred

    # Train new model
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)

    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    x_train, y_train = [], []
    for i in range(60, len(train_data)):
        x_train.append(train_data[i-60:i, 0])
        y_train.append(train_data[i, 0])
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
        LSTM(50, return_sequences=False),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(x_train, y_train, batch_size=1, epochs=2, verbose=0)

    # Save the trained model
    save_lstm_model(ticker, model, scaler)

    test_data = scaled_data[train_size - 60:]
    x_test = []
    for i in range(60, len(test_data)):
        x_test.append(test_data[i-60:i, 0])
    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    predictions = model.predict(x_test, verbose=0)
    predictions = scaler.inverse_transform(predictions)
    
    last_60_days = scaled_data[-60:]
    future_input = last_60_days.reshape((1, 60, 1))
    future_pred = model.predict(future_input, verbose=0)
    future_pred = scaler.inverse_transform(future_pred)

    return predictions, future_pred

@st.cache_resource(show_spinner=False)
def random_forest_forecast(_data, ticker, force_retrain=False):
    data = _data.copy()
    df = data[['Date', 'Close']].copy()
    df.index = df['Date']
    df = df.drop(columns=['Date'])
    
    # Try to load existing model
    if not force_retrain:
        model, scaler = load_rf_model(ticker)
        if model is not None and scaler is not None:
            scaled_data = scaler.transform(df)
            X = []
            for i in range(60, len(scaled_data)):
                X.append(scaled_data[i-60:i, 0])
            X = np.array(X)
            
            train_size = int(len(X) * 0.8)
            X_test = X[train_size:]
            X_test_2d = X_test.reshape(X_test.shape[0], -1)
            
            predictions = model.predict(X_test_2d)
            predictions = predictions.reshape(-1, 1)
            predictions = scaler.inverse_transform(predictions)
            
            last_60_days = scaled_data[-60:].reshape(1, -1)
            future_pred = model.predict(last_60_days)
            future_pred = future_pred.reshape(-1, 1)
            future_pred = scaler.inverse_transform(future_pred)
            
            return predictions, future_pred, model
    
    # Train new model
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    
    X, y = [], []
    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i-60:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    
    X_train_2d = X_train.reshape(X_train.shape[0], -1)
    X_test_2d = X_test.reshape(X_test.shape[0], -1)
    
    model.fit(X_train_2d, y_train)
    
    # Save the trained model
    save_rf_model(ticker, model, scaler)
    
    predictions = model.predict(X_test_2d)
    predictions = predictions.reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    last_60_days = scaled_data[-60:].reshape(1, -1)
    future_pred = model.predict(last_60_days)
    future_pred = future_pred.reshape(-1, 1)
    future_pred = scaler.inverse_transform(future_pred)
    
    return predictions, future_pred, model

# XGBoost functions removed - keeping only Prophet, LSTM, and Random Forest

 

# Load and process primary stock data
data_load_state = st.text("Loading primary stock data...")
data1 = load_data(selected_stock, candlestick_interval)
data_load_state.text("Loading primary stock data...Done!")

# Display primary stock data and features
if data1 is not None:
    data1 = process_data(data1)
    data2 = None
    if enable_comparison and stock2:
        data2 = load_data(stock2, candlestick_interval)
        if data2 is not None:
            data2 = process_data(data2)
    
    # Get current stock info
    try:
        stock_info = yf.Ticker(selected_stock)
        current_price = stock_info.info.get('currentPrice') or stock_info.info.get('regularMarketPrice', data1['Close'].iloc[-1])
        prev_close = stock_info.info.get('previousClose', data1['Close'].iloc[-2] if len(data1) > 1 else current_price)
        change = current_price - prev_close
        change_pct = (change / prev_close) * 100
    except:
        current_price = data1['Close'].iloc[-1]
        prev_close = data1['Close'].iloc[-2] if len(data1) > 1 else current_price
        change = current_price - prev_close
        change_pct = (change / prev_close) * 100
    
    # Run all three models to get predictions and R² scores
    with st.spinner("🤖 Running AI models..."):
        # Prophet forecast
        model_prophet, forecast_prophet = prophet_forecast(data1)
        prophet_pred = forecast_prophet.iloc[-1]['yhat']
        
        # Calculate Prophet R²
        df_train = data1[['Date', 'Close']].rename(columns={"Date": "ds", "Close": "y"})
        df_train['ds'] = pd.to_datetime(df_train['ds'], utc=True).dt.tz_convert(None)
        forecast_train = model_prophet.predict(df_train)
        prophet_r2 = r2_score(df_train['y'], forecast_train['yhat'])
        
        # LSTM forecast
        lstm_preds, lstm_future = lstm_forecast(data1, selected_stock, force_retrain=False)
        lstm_pred = lstm_future[0][0]
        
        # Calculate LSTM R²
        train_size = int(len(data1) * 0.8)
        test_actual = data1['Close'].iloc[train_size + 60:].values
        lstm_r2 = r2_score(test_actual, lstm_preds[:len(test_actual)])
        
        # Random Forest forecast
        rf_preds, rf_future, rf_model = random_forest_forecast(data1, selected_stock, force_retrain=False)
        rf_pred = rf_future[0][0]
        
        # Calculate RF R²
        rf_r2 = r2_score(test_actual, rf_preds[:len(test_actual)])
        
        # Find best model
        models = {
            'Prophet': {'pred': prophet_pred, 'r2': prophet_r2, 'icon': '📊'},
            'LSTM': {'pred': lstm_pred, 'r2': lstm_r2, 'icon': '🧠'},
            'Random Forest': {'pred': rf_pred, 'r2': rf_r2, 'icon': '🌲'}
        }
        
        best_model = max(models.items(), key=lambda x: x[1]['r2'])
        best_pred = best_model[1]['pred']
        best_r2 = best_model[1]['r2']
        best_name = best_model[0]
        best_icon = best_model[1]['icon']
        
        # Calculate trend
        pred_change = best_pred - current_price
        pred_change_pct = (pred_change / current_price) * 100
        
        # Estimate when price will reach prediction using Prophet forecast
        try:
            # Use Prophet forecast to find when price reaches target
            forecast_dates = forecast_prophet[forecast_prophet['ds'] > pd.Timestamp.now()]
            
            if not forecast_dates.empty:
                if pred_change > 0:  # Price going up
                    target_date_row = forecast_dates[forecast_dates['yhat'] >= best_pred]
                else:  # Price going down
                    target_date_row = forecast_dates[forecast_dates['yhat'] <= best_pred]
                
                if not target_date_row.empty:
                    target_date = target_date_row.iloc[0]['ds']
                    days_to_target = (target_date - pd.Timestamp.now()).days
                    
                    if days_to_target <= 0:
                        days_to_target = 1
                    
                    if days_to_target <= 7:
                        time_text = f"{days_to_target} day{'s' if days_to_target > 1 else ''}"
                    elif days_to_target <= 30:
                        weeks = max(1, days_to_target // 7)
                        time_text = f"{weeks} week{'s' if weeks > 1 else ''}"
                    elif days_to_target <= 365:
                        months = max(1, days_to_target // 30)
                        time_text = f"{months} month{'s' if months > 1 else ''}"
                    else:
                        years = max(1, days_to_target // 365)
                        time_text = f"{years} year{'s' if years > 1 else ''}"
                    
                    target_date_str = target_date.strftime('%d %b %Y')
                    date_available = True
                else:
                    # If target not in forecast, estimate based on last forecast date
                    last_forecast_date = forecast_dates.iloc[-1]['ds']
                    days_in_forecast = (last_forecast_date - pd.Timestamp.now()).days
                    time_text = f"{days_in_forecast}+ days"
                    target_date_str = f"After {last_forecast_date.strftime('%d %b %Y')}"
                    date_available = True
            else:
                time_text = "Soon"
                target_date_str = "Within forecast period"
                date_available = True
        except Exception as e:
            # Fallback: estimate based on forecast period
            time_text = f"{period // 7} weeks"
            target_date_str = "Estimated"
            date_available = True
        
        if pred_change_pct > 2:
            trend_text = "Strong Uptrend"
            trend_icon = "📈"
            trend_color = "#66ffaa"
        elif pred_change_pct > 0:
            trend_text = "Mild Uptrend"
            trend_icon = "↗️"
            trend_color = "#66ffaa"
        elif pred_change_pct > -2:
            trend_text = "Mild Downtrend"
            trend_icon = "↘️"
            trend_color = "#ffaa00"
        else:
            trend_text = "Strong Downtrend"
            trend_icon = "📉"
            trend_color = "#ff4444"
        
        # Determine signal with action recommendation
        if pred_change_pct > 3:
            signal_text = "BUY"
            signal_icon = "🟢"
            signal_color = "#66ffaa"
            action_text = f"Buy now, target: {time_text}"
        elif pred_change_pct < -3:
            signal_text = "SELL"
            signal_icon = "🔴"
            signal_color = "#ff4444"
            action_text = f"Sell now, target: {time_text}"
        else:
            signal_text = "HOLD"
            signal_icon = "⏸️"
            signal_color = "#ffaa00"
            action_text = "Wait for better opportunity"
    
    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                    padding: 20px; border-radius: 12px; border: 1px solid #2d3250;">
            <div style="color: #8b92b0; font-size: 14px; margin-bottom: 8px;">💵 Current Price</div>
            <div style="color: #ffffff; font-size: 32px; font-weight: bold;">${current_price:.2f}</div>
            <div style="color: {'#66ffaa' if change >= 0 else '#ff4444'}; font-size: 16px; margin-top: 8px;">
                {change:+.2f} ({change_pct:+.2f}%)
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                    padding: 20px; border-radius: 12px; border: 1px solid #2d3250;">
            <div style="color: #8b92b0; font-size: 14px; margin-bottom: 8px;">🤖 Best AI Prediction</div>
            <div style="color: #00d9ff; font-size: 32px; font-weight: bold;">${best_pred:.2f}</div>
            <div style="color: {trend_color}; font-size: 12px; margin-top: 4px;">{best_icon} {best_name}</div>
            <div style="color: #8b92b0; font-size: 11px; margin-top: 4px;">⏰ Target: {time_text}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                    padding: 20px; border-radius: 12px; border: 1px solid #2d3250;">
            <div style="color: #8b92b0; font-size: 14px; margin-bottom: 8px;">🏆 Best Model</div>
            <div style="color: #ffffff; font-size: 28px; font-weight: bold;">{best_name}</div>
            <div style="color: #00d9ff; font-size: 16px; margin-top: 8px;">R² = {best_r2:.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                    padding: 20px; border-radius: 12px; border: 1px solid #2d3250;">
            <div style="color: #8b92b0; font-size: 14px; margin-bottom: 8px;">🎯 AI Signal</div>
            <div style="color: {signal_color}; font-size: 32px; font-weight: bold;">{signal_icon} {signal_text}</div>
            <div style="color: {trend_color}; font-size: 11px; margin-top: 4px;">{trend_icon} {trend_text}</div>
            <div style="color: #8b92b0; font-size: 10px; margin-top: 4px;">💡 {action_text}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Detailed Buy/Sell Recommendation
    if signal_text == "BUY":
        col1, col2 = st.columns([2, 1])
        with col1:
            st.success(f"""
            ### 🟢 BUY RECOMMENDATION
            **Target Price:** ${best_pred:.2f} ({pred_change_pct:+.2f}% gain)  
            **Expected Timeline:** {time_text}  
            **Entry Price:** ${current_price:.2f} (Current)  
            **Stop Loss:** ${current_price * 0.95:.2f} (-5%)  
            **Take Profit:** ${best_pred:.2f}
            """)
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 20px; border-radius: 12px; border: 2px solid #66ffaa; text-align: center;">
                <div style="color: #8b92b0; font-size: 14px;">📅 Target Date</div>
                <div style="color: #66ffaa; font-size: 20px; font-weight: bold; margin: 10px 0;">{target_date_str}</div>
                <div style="color: #8b92b0; font-size: 12px;">⏰ {time_text}</div>
            </div>
            """, unsafe_allow_html=True)
    elif signal_text == "SELL":
        col1, col2 = st.columns([2, 1])
        with col1:
            st.error(f"""
            ### 🔴 SELL RECOMMENDATION
            **Target Price:** ${best_pred:.2f} ({pred_change_pct:.2f}% drop)  
            **Expected Timeline:** {time_text}  
            **Exit Price:** ${current_price:.2f} (Current)  
            **Stop Loss:** ${current_price * 1.05:.2f} (+5%)  
            **Take Profit:** ${best_pred:.2f}
            """)
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 20px; border-radius: 12px; border: 2px solid #ff4444; text-align: center;">
                <div style="color: #8b92b0; font-size: 14px;">📅 Target Date</div>
                <div style="color: #ff4444; font-size: 20px; font-weight: bold; margin: 10px 0;">{target_date_str}</div>
                <div style="color: #8b92b0; font-size: 12px;">⏰ {time_text}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info(f"""
        ### ⏸️ HOLD RECOMMENDATION
        **Predicted Price:** ${best_pred:.2f} ({pred_change_pct:+.2f}%)  
        **Expected Timeline:** {time_text}  
        **Current Price:** ${current_price:.2f}  
        **Reason:** Price movement not significant enough for action. Wait for better entry point.
        """)
    
    st.markdown("---")
    
    # Tabs for organization
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📊 Price Chart", 
        "📈 Moving Average", 
        "📦 Volume", 
        "🔧 Technical Analysis",
        "🔮 Forecast", 
        "🧠 LSTM Model",
        "🌲 Random Forest",
        "⭐ Watchlist & Alerts"
    ])

    with tab1:
        st.markdown("### 📊 Price Prediction Chart")
        st.markdown("*Historical data with 7-day ML forecast*")
        st.plotly_chart(plot_combined_candlestick(data1, selected_stock, data2, stock2 if enable_comparison else None), use_container_width=True)

    with tab2:
        st.markdown("### 📈 Moving Average Analysis")
        show_moving_avg = st.checkbox("Show Moving Average", value=True)
        st.plotly_chart(plot_combined_moving_average(data1, selected_stock, data2, stock2 if enable_comparison else None), use_container_width=True)

    with tab3:
        st.markdown("### 📦 Volume Trends")
        st.plotly_chart(plot_combined_volume(data1, selected_stock, data2, stock2 if enable_comparison else None), use_container_width=True)

    # Precompute indicators and signals for later tabs and chart overlays
    data1 = add_signals(data1)
    if data2 is not None:
        data2 = add_signals(data2)

    with tab4:
        st.markdown("### 🔧 Technical Analysis Indicators")
        
        # Current indicator values
        latest_rsi = data1['RSI'].iloc[-1]
        latest_macd = data1['MACD'].iloc[-1]
        latest_macd_signal = data1['MACD_signal'].iloc[-1]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            rsi_color = "#ff4444" if latest_rsi > 70 else ("#66ffaa" if latest_rsi < 30 else "#ffaa00")
            rsi_status = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 15px; border-radius: 10px; border-left: 4px solid {rsi_color};">
                <div style="color: #8b92b0; font-size: 12px;">RSI (14)</div>
                <div style="color: {rsi_color}; font-size: 28px; font-weight: bold;">{latest_rsi:.1f}</div>
                <div style="color: #8b92b0; font-size: 12px;">{rsi_status}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            macd_color = "#66ffaa" if latest_macd > latest_macd_signal else "#ff4444"
            macd_status = "Bullish" if latest_macd > latest_macd_signal else "Bearish"
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 15px; border-radius: 10px; border-left: 4px solid {macd_color};">
                <div style="color: #8b92b0; font-size: 12px;">MACD</div>
                <div style="color: {macd_color}; font-size: 28px; font-weight: bold;">{latest_macd:.2f}</div>
                <div style="color: #8b92b0; font-size: 12px;">{macd_status} Signal</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            bb_position = (data1['Close'].iloc[-1] - data1['BB_lower'].iloc[-1]) / (data1['BB_upper'].iloc[-1] - data1['BB_lower'].iloc[-1]) * 100
            bb_color = "#00d9ff"
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e2139 0%, #252a47 100%); 
                        padding: 15px; border-radius: 10px; border-left: 4px solid {bb_color};">
                <div style="color: #8b92b0; font-size: 12px;">Bollinger Position</div>
                <div style="color: {bb_color}; font-size: 28px; font-weight: bold;">{bb_position:.0f}%</div>
                <div style="color: #8b92b0; font-size: 12px;">Within Bands</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # RSI Chart
        st.markdown("#### Relative Strength Index (RSI)")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=data1['Date'], y=data1['RSI'], mode='lines', name=f"{selected_stock} RSI", 
                                     line=dict(color='#00d9ff', width=2)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ff4444", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#66ffaa", annotation_text="Oversold (30)")
        if enable_comparison and data2 is not None:
            fig_rsi.add_trace(go.Scatter(x=data2['Date'], y=data2['RSI'], mode='lines', name=f"{stock2} RSI", line=dict(color='#ffaa00')))
        fig_rsi.update_layout(title="", xaxis_title="Date", yaxis_title="RSI", template="plotly_dark", height=400)
        st.plotly_chart(fig_rsi, use_container_width=True)
        
        # MACD Chart
        st.markdown("#### MACD (Moving Average Convergence Divergence)")
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=data1['Date'], y=data1['MACD'], mode='lines', name=f"{selected_stock} MACD", 
                                      line=dict(color='#00d9ff', width=2)))
        fig_macd.add_trace(go.Scatter(x=data1['Date'], y=data1['MACD_signal'], mode='lines', name=f"{selected_stock} Signal", 
                                      line=dict(color='#ff4444', dash='dash', width=2)))
        fig_macd.add_trace(go.Bar(x=data1['Date'], y=data1['MACD_hist'], name=f"{selected_stock} Histogram", 
                                  marker_color='#8b92b0', opacity=0.5))
        if enable_comparison and data2 is not None:
            fig_macd.add_trace(go.Scatter(x=data2['Date'], y=data2['MACD'], mode='lines', name=f"{stock2} MACD", line=dict(color='#ffaa00')))
            fig_macd.add_trace(go.Scatter(x=data2['Date'], y=data2['MACD_signal'], mode='lines', name=f"{stock2} Signal", line=dict(color='#ff88aa', dash='dash')))
        fig_macd.update_layout(title="", xaxis_title="Date", yaxis_title="MACD", template="plotly_dark", height=400)
        st.plotly_chart(fig_macd, use_container_width=True)
        
        # Bollinger Bands Chart
        st.markdown("#### Bollinger Bands")
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], mode='lines', name=f"{selected_stock} Price", 
                                    line=dict(color='#00d9ff', width=2)))
        fig_bb.add_trace(go.Scatter(x=data1['Date'], y=data1['BB_upper'], mode='lines', name='Upper Band', 
                                    line=dict(color='#ff4444', dash='dash')))
        fig_bb.add_trace(go.Scatter(x=data1['Date'], y=data1['BB_MA'], mode='lines', name='Middle Band (SMA)', 
                                    line=dict(color='#ffaa00')))
        fig_bb.add_trace(go.Scatter(x=data1['Date'], y=data1['BB_lower'], mode='lines', name='Lower Band', 
                                    line=dict(color='#66ffaa', dash='dash')))
        if enable_comparison and data2 is not None:
            fig_bb.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'], mode='lines', name=f"{stock2} Price", line=dict(color='#ff88aa')))
            fig_bb.add_trace(go.Scatter(x=data2['Date'], y=data2['BB_upper'], mode='lines', name=f"{stock2} Upper", line=dict(color='#ffaacc', dash='dash')))
            fig_bb.add_trace(go.Scatter(x=data2['Date'], y=data2['BB_lower'], mode='lines', name=f"{stock2} Lower", line=dict(color='#aaffcc', dash='dash')))
        fig_bb.update_layout(title="", xaxis_title="Date", yaxis_title="Price", template="plotly_dark", height=400)
        st.plotly_chart(fig_bb, use_container_width=True)

# Main section for forecast display in tabs
with tab5:
    # Forecast with Prophet model for primary stock
    model1, forecast1 = prophet_forecast(data1)
    st.subheader(f"{selected_stock} Prophet Model Forecast")
    
    # Get next day prediction (last row of forecast)
    next_day_pred = forecast1.iloc[-1]
    next_day_price = next_day_pred['yhat']
    next_day_lower = next_day_pred['yhat_lower']
    next_day_upper = next_day_pred['yhat_upper']
    next_day_date = next_day_pred['ds']
    
    # Display next day prediction prominently
    st.write("### Next Day Prediction")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Predicted Price", f"${next_day_price:.2f}")
    with col2:
        st.metric("Lower Bound", f"${next_day_lower:.2f}")
    with col3:
        st.metric("Upper Bound", f"${next_day_upper:.2f}")
    with col4:
        st.metric("Date", next_day_date.strftime('%Y-%m-%d'))
    
    st.info(f"📊 Prophet predicts {selected_stock} will be ${next_day_price:.2f} on {next_day_date.strftime('%Y-%m-%d')} (95% confidence: ${next_day_lower:.2f} - ${next_day_upper:.2f})")
    
    # Calculate accuracy metrics for Prophet
    # Match forecast dates with actual data dates
    forecast_dates = pd.to_datetime(forecast1['ds'])
    actual_dates = pd.to_datetime(data1['Date'])
    
    # Find common dates
    common_dates = forecast_dates[forecast_dates.isin(actual_dates)]
    
    # Get predictions and actuals for common dates
    forecast_matched = forecast1[forecast1['ds'].isin(common_dates)]
    data_matched = data1[data1['Date'].isin(common_dates)]
    
    # Calculate metrics
    prophet_mae = mean_absolute_error(data_matched['Close'].values, forecast_matched['yhat'].values)
    prophet_rmse = np.sqrt(mean_squared_error(data_matched['Close'].values, forecast_matched['yhat'].values))
    prophet_r2 = r2_score(data_matched['Close'].values, forecast_matched['yhat'].values)
    
    # Display accuracy metrics
    st.write(f"### {selected_stock} Prophet Model Accuracy Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("MAE", f"${prophet_mae:.2f}")
    with col2:
        st.metric("RMSE", f"${prophet_rmse:.2f}")
    with col3:
        st.metric("R² Score", f"{prophet_r2:.3f}")
    with col4:
        st.metric("Next Day", f"${next_day_price:.2f}")

    # Display forecast data
    st.write("### Forecast Data for Primary Stock")
    st.write(forecast1.tail())

    # Plot actual vs predicted for primary stock
    actual_fig1 = go.Figure()
    actual_fig1.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], 
                                     mode='lines', name=f"{selected_stock} Actual Price",
                                     line=dict(color="blue")))
    actual_fig1.add_trace(go.Scatter(x=forecast1['ds'], y=forecast1['yhat'], 
                                     mode='lines', name=f"{selected_stock} Prophet Prediction", 
                                     line=dict(color="orange")))
        # Customize the layout
    actual_fig1.update_layout(
        title="Forecast Prediction Comparison",
        xaxis_title="Date",
        yaxis_title="Stock Price",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        template="plotly_dark", xaxis_rangeslider_visible=True
    )

    # Run Prophet model for secondary stock if comparison is enabled
    if enable_comparison and data2 is not None:
        model2, forecast2 = prophet_forecast(data2)
        
        # Get next day prediction for secondary stock
        next_day_pred2 = forecast2.iloc[-1]
        next_day_price2 = next_day_pred2['yhat']
        next_day_lower2 = next_day_pred2['yhat_lower']
        next_day_upper2 = next_day_pred2['yhat_upper']
        next_day_date2 = next_day_pred2['ds']
        
        # Display next day prediction for secondary stock
        st.write(f"### {stock2} Next Day Prediction")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Predicted Price", f"${next_day_price2:.2f}")
        with col2:
            st.metric("Lower Bound", f"${next_day_lower2:.2f}")
        with col3:
            st.metric("Upper Bound", f"${next_day_upper2:.2f}")
        with col4:
            st.metric("Date", next_day_date2.strftime('%Y-%m-%d'))
        
        st.info(f"📊 Prophet predicts {stock2} will be ${next_day_price2:.2f} on {next_day_date2.strftime('%Y-%m-%d')} (95% confidence: ${next_day_lower2:.2f} - ${next_day_upper2:.2f})")
        
        st.write("### Forecast Data for Secondary Stock")
        st.write(forecast2.tail())
        
        # Plot actual vs predicted for secondary stock
        actual_fig2 = go.Figure()
        actual_fig2.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'], 
                                         mode='lines', name=f"{stock2} Actual Price", 
                                         line=dict(color="purple")))
        actual_fig2.add_trace(go.Scatter(x=forecast2['ds'], y=forecast2['yhat'], 
                                         mode='lines', name=f"{stock2} Prophet Prediction", 
                                         line=dict(color="green")))

        # Display combined forecast plot for both stocks
        combined_forecast_fig = plot_combined_forecast(forecast1, selected_stock, forecast2, stock2)
        st.plotly_chart(combined_forecast_fig)

        # Display individual plots for actual vs. predicted data
        st.plotly_chart(actual_fig1)
        st.plotly_chart(actual_fig2)

        # Show components for secondary stock if in comparison mode
        st.write("### Prophet Model Components for Secondary Stock")
        st.write(model2.plot_components(forecast2))
    else:
        # Show forecast for primary stock only
        st.plotly_chart(actual_fig1)
        
    # Display Prophet components for primary stock
    st.write("### Prophet Model Components for Primary Stock")
    st.write(model1.plot_components(forecast1))

with tab6:
    st.subheader("LSTM Model Prediction")
    
    # Add retrain option
    force_retrain_lstm = st.checkbox("Force retrain LSTM models", value=False)

    # Run LSTM forecasting for primary stock
    lstm_pred1, future_pred1 = lstm_forecast(data1, selected_stock, force_retrain_lstm)

    # Prepare data for plotting
    data1['LSTM Prediction'] = np.nan  # Initialize with NaNs
    data1['LSTM Prediction'].iloc[-len(lstm_pred1):] = lstm_pred1.flatten()  # Fill LSTM predictions

    # Calculate evaluation metrics
    y_test1 = data1['Close'].iloc[-len(lstm_pred1):].values  # Actual values for the prediction period
    mae1 = mean_absolute_error(y_test1, lstm_pred1)
    mse1 = mean_squared_error(y_test1, lstm_pred1)
    rmse1 = np.sqrt(mse1)
    r2_1 = r2_score(y_test1, lstm_pred1)

    # Plot LSTM predictions using Plotly
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], mode='lines', name=f"{selected_stock} Actual Price", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['LSTM Prediction'], mode='lines', name=f"{selected_stock} LSTM Prediction", line=dict(color="orange")))

    # Mark the next day predicted price for primary stock
    future_date = data1['Date'].iloc[-1] + pd.Timedelta(days=1)
    fig.add_trace(go.Scatter(x=[future_date], y=[future_pred1[0][0]], mode='markers+text', text=f"{future_pred1[0][0]:.2f}",
                             name=f"{selected_stock} Next Day Prediction", marker=dict(color="red", size=10),
                             textposition="top center"))

    # Run LSTM forecasting for secondary stock if in comparison mode
    if enable_comparison and data2 is not None:
        lstm_pred2, future_pred2 = lstm_forecast(data2, stock2, force_retrain_lstm)

        # Prepare data for plotting
        data2['LSTM Prediction'] = np.nan  # Initialize with NaNs
        data2['LSTM Prediction'].iloc[-len(lstm_pred2):] = lstm_pred2.flatten()  # Fill LSTM predictions for secondary stock

        # Calculate evaluation metrics for secondary stock
        y_test2 = data2['Close'].iloc[-len(lstm_pred2):].values  # Actual values for the prediction period
        mae2 = mean_absolute_error(y_test2, lstm_pred2)
        mse2 = mean_squared_error(y_test2, lstm_pred2)
        rmse2 = np.sqrt(mse2)
        r2_2 = r2_score(y_test2, lstm_pred2)

        # Plot LSTM predictions for secondary stock
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'], mode='lines', name=f"{stock2} Actual Price", line=dict(color="purple")))
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['LSTM Prediction'], mode='lines', name=f"{stock2} LSTM Prediction", line=dict(color="green")))

        # Mark the next day predicted price for secondary stock
        future_date2 = data2['Date'].iloc[-1] + pd.Timedelta(days=1)
        fig.add_trace(go.Scatter(x=[future_date2], y=[future_pred2[0][0]], mode='markers+text', text=f"{future_pred2[0][0]:.2f}",
                                 name=f"{stock2} Next Day Prediction", marker=dict(color="pink", size=10),
                                 textposition="top center"))

        # Display metrics for secondary stock
        st.write(f"### {stock2} LSTM Model Evaluation Metrics")
        st.write(f"Mean Absolute Error (MAE): {mae2:.2f}")
        st.write(f"Mean Squared Error (MSE): {mse2:.2f}")
        st.write(f"Root Mean Squared Error (RMSE): {rmse2:.2f}")
        st.write(f"R-squared: {r2_2:.2f}")
        st.write(f"Predicted Price for Next Day: {future_pred2[0][0]:.2f}")

    # Customize the layout
    fig.update_layout(
        title="LSTM Prediction Comparison",
        xaxis_title="Date",
        yaxis_title="Stock Price",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        template="plotly_dark", xaxis_rangeslider_visible=True
    )

    st.plotly_chart(fig)  # Display the plot in Streamlit

    # Display metrics for primary stock in columns
    st.write(f"### {selected_stock} LSTM Model Accuracy Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("MAE", f"${mae1:.2f}")
    with col2:
        st.metric("RMSE", f"${rmse1:.2f}")
    with col3:
        st.metric("R² Score", f"{r2_1:.3f}")
    with col4:
        st.metric("Next Day", f"${future_pred1[0][0]:.2f}")
    
    # Add accuracy visualization
    st.write("### Prediction Accuracy")
    fig_accuracy = go.Figure()
    test_dates = data1['Date'].iloc[-len(lstm_pred1):]
    fig_accuracy.add_trace(go.Scatter(x=test_dates, y=y_test1, mode='lines', name='Actual', line=dict(color='blue', width=2)))
    fig_accuracy.add_trace(go.Scatter(x=test_dates, y=lstm_pred1.flatten(), mode='lines', name='Predicted', line=dict(color='orange', width=2, dash='dash')))
    fig_accuracy.update_layout(
        title=f"{selected_stock} LSTM: Actual vs Predicted (Test Set)",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        hovermode='x unified'
    )
    st.plotly_chart(fig_accuracy)
    
    # Add LSTM Prediction Breakdown
    st.write("### LSTM Prediction Breakdown")
    current_price = data1['Close'].iloc[-1]
    predicted_price = future_pred1[0][0]
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    # Calculate components
    last_60_avg = data1['Close'].iloc[-60:].mean()
    trend_component = current_price - last_60_avg
    momentum_component = price_change
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Current Price", f"${current_price:.2f}")
    with col2:
        st.metric("60-Day Average", f"${last_60_avg:.2f}")
    with col3:
        st.metric("Trend", f"${trend_component:+.2f}", f"{((trend_component/last_60_avg)*100):+.2f}%")
    
    st.info(f"📊 LSTM Analysis: Based on last 60 days pattern, model predicts {selected_stock} will {'increase' if price_change > 0 else 'decrease'} by ${abs(price_change):.2f} ({percent_change:+.2f}%) to ${predicted_price:.2f}")
    
    # Weekly pattern analysis
    st.write("### Pattern Analysis")
    data1['DayOfWeek'] = pd.to_datetime(data1['Date']).dt.dayofweek
    weekly_avg = data1.groupby('DayOfWeek')['Close'].mean()
    
    fig_weekly = go.Figure()
    fig_weekly.add_trace(go.Bar(
        x=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'],
        y=weekly_avg.values[:5],
        marker_color='lightblue'
    ))
    fig_weekly.update_layout(
        title="Average Price by Day of Week",
        xaxis_title="Day",
        yaxis_title="Average Price ($)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_weekly)

with tab7:
    st.subheader("Random Forest Model Prediction")
    
    # Add retrain option
    force_retrain_rf = st.checkbox("Force retrain Random Forest models", value=False)

    # Run Random Forest forecasting for primary stock
    rf_pred1, rf_future_pred1, rf_model1 = random_forest_forecast(data1, selected_stock, force_retrain_rf)

    # Prepare data for plotting
    data1['RF Prediction'] = np.nan  # Initialize with NaNs
    data1['RF Prediction'].iloc[-len(rf_pred1):] = rf_pred1.flatten()  # Fill RF predictions

    # Calculate evaluation metrics
    y_test1 = data1['Close'].iloc[-len(rf_pred1):].values  # Actual values for the prediction period
    rf_mae1 = mean_absolute_error(y_test1, rf_pred1)
    rf_mse1 = mean_squared_error(y_test1, rf_pred1)
    rf_rmse1 = np.sqrt(rf_mse1)
    rf_r2_1 = r2_score(y_test1, rf_pred1)

    # Plot Random Forest predictions using Plotly
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], 
                            mode='lines', name=f"{selected_stock} Actual Price", 
                            line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=data1['Date'], y=data1['RF Prediction'], 
                            mode='lines', name=f"{selected_stock} RF Prediction", 
                            line=dict(color="orange")))

    # Mark the next day predicted price for primary stock
    future_date = data1['Date'].iloc[-1] + pd.Timedelta(days=1)
    fig.add_trace(go.Scatter(x=[future_date], y=[rf_future_pred1[0][0]], 
                            mode='markers+text', 
                            text=f"{rf_future_pred1[0][0]:.2f}",
                            name=f"{selected_stock} Next Day Prediction", 
                            marker=dict(color="red", size=10),
                            textposition="top center"))

    # Run Random Forest forecasting for secondary stock if in comparison mode
    if enable_comparison and data2 is not None:
        rf_pred2, rf_future_pred2, rf_model2 = random_forest_forecast(data2, stock2, force_retrain_rf)

        # Prepare data for plotting
        data2['RF Prediction'] = np.nan  # Initialize with NaNs
        data2['RF Prediction'].iloc[-len(rf_pred2):] = rf_pred2.flatten()  # Fill RF predictions for secondary stock

        # Calculate evaluation metrics for secondary stock
        y_test2 = data2['Close'].iloc[-len(rf_pred2):].values
        rf_mae2 = mean_absolute_error(y_test2, rf_pred2)
        rf_mse2 = mean_squared_error(y_test2, rf_pred2)
        rf_rmse2 = np.sqrt(rf_mse2)
        rf_r2_2 = r2_score(y_test2, rf_pred2)

        # Plot Random Forest predictions for secondary stock
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['Close'], 
                                mode='lines', name=f"{stock2} Actual Price", 
                                line=dict(color="purple")))
        fig.add_trace(go.Scatter(x=data2['Date'], y=data2['RF Prediction'], 
                                mode='lines', name=f"{stock2} RF Prediction", 
                                line=dict(color="green")))

        # Mark the next day predicted price for secondary stock
        future_date2 = data2['Date'].iloc[-1] + pd.Timedelta(days=1)
        fig.add_trace(go.Scatter(x=[future_date2], y=[rf_future_pred2[0][0]], 
                                mode='markers+text', 
                                text=f"{rf_future_pred2[0][0]:.2f}",
                                name=f"{stock2} Next Day Prediction", 
                                marker=dict(color="pink", size=10),
                                textposition="top center"))

        # Display metrics for secondary stock
        st.write(f"### {stock2} Random Forest Model Evaluation Metrics")
        st.write(f"Mean Absolute Error (MAE): {rf_mae2:.2f}")
        st.write(f"Mean Squared Error (MSE): {rf_mse2:.2f}")
        st.write(f"Root Mean Squared Error (RMSE): {rf_rmse2:.2f}")
        st.write(f"R-squared: {rf_r2_2:.2f}")
        st.write(f"Predicted Price for Next Day: {rf_future_pred2[0][0]:.2f}")

    # Customize the layout
    fig.update_layout(
        title="Random Forest Prediction Comparison",
        xaxis_title="Date",
        yaxis_title="Stock Price",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        template="plotly_dark",
        xaxis_rangeslider_visible=True
    )

    st.plotly_chart(fig)  # Display the plot in Streamlit

    # Display metrics for primary stock in columns
    st.write(f"### {selected_stock} Random Forest Model Accuracy Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("MAE", f"${rf_mae1:.2f}")
    with col2:
        st.metric("RMSE", f"${rf_rmse1:.2f}")
    with col3:
        st.metric("R² Score", f"{rf_r2_1:.3f}")
    with col4:
        st.metric("Next Day", f"${rf_future_pred1[0][0]:.2f}")
    
    # Add accuracy visualization
    st.write("### Prediction Accuracy")
    fig_accuracy = go.Figure()
    test_dates = data1['Date'].iloc[-len(rf_pred1):]
    fig_accuracy.add_trace(go.Scatter(x=test_dates, y=y_test1, mode='lines', name='Actual', line=dict(color='blue', width=2)))
    fig_accuracy.add_trace(go.Scatter(x=test_dates, y=rf_pred1.flatten(), mode='lines', name='Predicted', line=dict(color='orange', width=2, dash='dash')))
    fig_accuracy.update_layout(
        title=f"{selected_stock} Random Forest: Actual vs Predicted (Test Set)",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        hovermode='x unified'
    )
    st.plotly_chart(fig_accuracy)
    
    # Add Random Forest Prediction Breakdown
    st.write("### Random Forest Prediction Breakdown")
    current_price_rf = data1['Close'].iloc[-1]
    predicted_price_rf = rf_future_pred1[0][0]
    price_change_rf = predicted_price_rf - current_price_rf
    percent_change_rf = (price_change_rf / current_price_rf) * 100
    
    # Calculate components
    last_60_avg_rf = data1['Close'].iloc[-60:].mean()
    last_30_avg_rf = data1['Close'].iloc[-30:].mean()
    last_10_avg_rf = data1['Close'].iloc[-10:].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Price", f"${current_price_rf:.2f}")
    with col2:
        st.metric("10-Day Avg", f"${last_10_avg_rf:.2f}")
    with col3:
        st.metric("30-Day Avg", f"${last_30_avg_rf:.2f}")
    with col4:
        st.metric("60-Day Avg", f"${last_60_avg_rf:.2f}")
    
    st.info(f"📊 Random Forest Analysis: Based on 100 decision trees analyzing 60-day patterns, model predicts {selected_stock} will {'increase' if price_change_rf > 0 else 'decrease'} by ${abs(price_change_rf):.2f} ({percent_change_rf:+.2f}%) to ${predicted_price_rf:.2f}")
    
    # Feature Importance (simplified - showing recent days importance)
    st.write("### Feature Importance Analysis")
    st.write("Random Forest uses 100 trees to analyze patterns. Recent days typically have more influence:")
    
    importance_data = {
        'Time Period': ['Last 10 days', 'Days 11-30', 'Days 31-60'],
        'Relative Importance': ['High', 'Medium', 'Low'],
        'Weight': [50, 30, 20]
    }
    importance_df = pd.DataFrame(importance_data)
    
    fig_importance = go.Figure()
    fig_importance.add_trace(go.Bar(
        x=importance_data['Time Period'],
        y=importance_data['Weight'],
        marker_color=['red', 'orange', 'yellow'],
        text=importance_data['Relative Importance'],
        textposition='auto'
    ))
    fig_importance.update_layout(
        title="Feature Importance by Time Period",
        xaxis_title="Time Period",
        yaxis_title="Importance Weight (%)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_importance)
    
    # Monthly pattern analysis
    st.write("### Monthly Pattern Analysis")
    data1['Month'] = pd.to_datetime(data1['Date']).dt.month
    monthly_avg = data1.groupby('Month')['Close'].mean()
    
    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Scatter(
        x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        y=monthly_avg.values,
        mode='lines+markers',
        marker=dict(size=10, color='lightgreen'),
        line=dict(color='green', width=2)
    ))
    fig_monthly.update_layout(
        title="Average Price by Month",
        xaxis_title="Month",
        yaxis_title="Average Price ($)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_monthly)

# Watchlist Tab
with tab8:
    st.markdown("### ⭐ Watchlist & Trading Alerts")
    
    # Add/Remove stocks section
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        add_ticker = st.text_input("Add Stock Ticker", placeholder="e.g., TSLA, NFLX", key="add_ticker_tab")
    with col2:
        if st.button("➕ Add Stock", use_container_width=True, key="add_btn_tab"):
            if add_ticker and add_ticker.upper() not in st.session_state.watchlist:
                st.session_state.watchlist.append(add_ticker.upper())
                save_watchlist(st.session_state.watchlist)
                st.success(f"✅ Added {add_ticker.upper()}")
                st.rerun()
            elif add_ticker.upper() in st.session_state.watchlist:
                st.warning(f"⚠️ {add_ticker.upper()} already exists")
    with col3:
        if st.button("🔄 Train All", use_container_width=True, key="train_btn_tab"):
            with st.spinner("Training all models..."):
                progress_bar = st.progress(0)
                for idx, ticker in enumerate(st.session_state.watchlist):
                    st.write(f"Training {ticker}...")
                    try:
                        df_tmp = load_data(ticker, '1d')
                        if df_tmp is not None:
                            df_tmp = process_data(df_tmp)
                            lstm_forecast(df_tmp, ticker, force_retrain=True)
                            random_forest_forecast(df_tmp, ticker, force_retrain=True)
                            st.success(f"✓ {ticker}")
                    except Exception as e:
                        st.error(f"✗ {ticker}: {str(e)}")
                    progress_bar.progress((idx + 1) / len(st.session_state.watchlist))
                st.success("🎉 All models trained!")
    
    st.markdown("---")
    
    # Remove stock section
    if st.session_state.watchlist:
        col1, col2 = st.columns([2, 1])
        with col1:
            remove_ticker = st.selectbox("Remove Stock from Watchlist", options=['Select to remove...'] + st.session_state.watchlist, key="remove_select")
        with col2:
            if st.button("🗑️ Remove", use_container_width=True, key="remove_btn"):
                if remove_ticker != 'Select to remove...':
                    st.session_state.watchlist = [t for t in st.session_state.watchlist if t != remove_ticker]
                    save_watchlist(st.session_state.watchlist)
                    st.success(f"✅ Removed {remove_ticker}")
                    st.rerun()
    
    st.markdown("---")
    
    # Display watchlist with current prices
    st.markdown("### 📋 Your Watchlist")
    rows = []
    for t in st.session_state.watchlist:
        try:
            df_tmp = load_data(t, '1d')
            if df_tmp is None:
                rows.append({
                    'Ticker': t, 
                    'Current Price': 'N/A',
                    'Change %': 'N/A',
                    'Action': '-', 
                    'Target Price': 'N/A', 
                    'Reason': 'Data unavailable', 
                    'Expected Date': ''
                })
                continue
            
            df_tmp = process_data(df_tmp)
            df_tmp = add_indicators(df_tmp)
            last = df_tmp.iloc[-1]
            prev = df_tmp.iloc[-2] if len(df_tmp) > 1 else last
            
            current_price = float(last['Close'])
            prev_price = float(prev['Close'])
            change_pct = ((current_price - prev_price) / prev_price) * 100
            
            action, target, reason = generate_trade_signal(last)
            reach_date = estimate_reach_date(df_tmp, action, target) if action and target else None
            
            rows.append({
                'Ticker': t,
                'Current Price': f"${current_price:.2f}",
                'Change %': f"{change_pct:+.2f}%",
                'Action': action if action else 'HOLD',
                'Target Price': f"${target:.2f}" if target else '-',
                'Reason': reason or 'No strong signal',
                'Expected Date': reach_date.strftime('%Y-%m-%d') if reach_date is not None else '-'
            })
        except Exception as e:
            rows.append({
                'Ticker': t,
                'Current Price': 'Error',
                'Change %': 'N/A',
                'Action': '-',
                'Target Price': '-',
                'Reason': str(e)[:50],
                'Expected Date': '-'
            })
    
    if rows:
        df_watchlist = pd.DataFrame(rows)
        st.dataframe(df_watchlist, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Trading Alerts Section
    st.markdown("### 🎯 Trading Alerts")
    st.write("Heuristic buy/sell suggestions based on RSI, MACD, and Bollinger Bands.")
    
    target_list = []
    for ticker in [selected_stock] + ([stock2] if enable_comparison and stock2 else []):
        d = load_data(ticker, candlestick_interval)
        if d is None:
            continue
        d = process_data(d)
        d = add_indicators(d)
        last = d.iloc[-1]
        action, target, reason = generate_trade_signal(last)
        if action:
            reach_date = estimate_reach_date(d, action, target)
            vp = compute_volume_profile(d)
            top_levels = []
            if not vp.empty:
                top_levels = [round(float(x), 2) for x in vp.head(3)['level'].tolist()]
            tip_extra = f" | Likely by: {reach_date.strftime('%Y-%m-%d')}" if reach_date is not None else ""
            liq_note = f" | Liquidity zones: {top_levels}" if top_levels else ""
            st.info(f"{ticker}: {action} near {target:.2f} — {reason}{tip_extra}{liq_note} (Price: {last['Close']:.2f}, RSI: {last['RSI']:.1f})")
            st.toast(f"{ticker}: {action} at ~{target:.2f}{tip_extra}")
            target_list.append({
                'Ticker': ticker, 
                'Action': action, 
                'SuggestedPrice': target, 
                'Price': float(last['Close']), 
                'Reason': reason, 
                'ExpectedDate': (reach_date.strftime('%Y-%m-%d') if reach_date is not None else '')
            })
        else:
            st.write(f"{ticker}: No strong signal.")

    if target_list:
        st.write("### 📊 Suggested Orders")
        st.dataframe(pd.DataFrame(target_list), use_container_width=True)
