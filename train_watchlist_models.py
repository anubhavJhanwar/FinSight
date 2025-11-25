"""
Script to pre-train models for all stocks in the watchlist.
Run this once to train models for all your watchlist stocks.
"""

import json
import os
from pathlib import Path
import yfinance as yf
import pandas as pd
from datetime import date

# Import functions from main.py
import sys
sys.path.append('.')

print("Loading modules...")
from main import (
    load_data, process_data, lstm_forecast, 
    random_forest_forecast, load_watchlist
)

def train_all_models():
    """Train models for all stocks in the watchlist"""
    watchlist = load_watchlist()
    
    print(f"\n{'='*60}")
    print(f"Training models for {len(watchlist)} stocks")
    print(f"{'='*60}\n")
    
    for idx, ticker in enumerate(watchlist, 1):
        print(f"[{idx}/{len(watchlist)}] Processing {ticker}...")
        
        try:
            # Load data
            data = load_data(ticker, '1d')
            if data is None:
                print(f"  ✗ Failed to load data for {ticker}")
                continue
            
            data = process_data(data)
            
            # Train LSTM
            print(f"  → Training LSTM...")
            lstm_forecast(data, ticker, force_retrain=True)
            print(f"  ✓ LSTM trained")
            
            # Train Random Forest
            print(f"  → Training Random Forest...")
            random_forest_forecast(data, ticker, force_retrain=True)
            print(f"  ✓ Random Forest trained")
            
            print(f"  ✓ All models trained for {ticker}\n")
            
        except Exception as e:
            print(f"  ✗ Error training {ticker}: {str(e)}\n")
            continue
    
    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    train_all_models()
