import streamlit as st
import pandas as pd
from datetime import date
import yfinance as yf
from prophet import Prophet
from plotly import graph_objs as go
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os
import pickle
from pathlib import Path
from datetime import datetime, timedelta

# Page config
st.set_page_config(
    page_title="FinSight",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for modern dark theme
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header */
    .main-header {
        background: linear-gradient(135deg, #1e2139 0%, #252a47 100%);
        padding: 20px 30px;
        border-radius: 15px;
        margin-bottom: 30px;
        border: 1px solid #2d3250;
    }
    
    /* Stock selector cards */
    .stock-card {
        background: linear-gradient(135deg, #1e2139 0%, #252a47 100%);
        border-radius: 12px;
        padding: 15px;
        border: 1px solid #2d3250;
        transition: all 0.3s ease;
        cursor: pointer;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)
