# 📈 FinSight - AI-Powered Stock Market Intelligence

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-red?style=flat-square&logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange?style=flat-square&logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**Advanced stock market analysis platform powered by machine learning and technical indicators**

</div>

---

## 🌟 Overview

FinSight is a comprehensive stock market analysis platform that combines multiple machine learning models, technical indicators, and real-time data to provide actionable trading insights. Built with Streamlit and powered by LSTM, Random Forest, and Prophet models.

## ✨ Key Features

- **🤖 Multi-Model Predictions** - LSTM, Random Forest, and Prophet forecasting
- **📊 Technical Analysis** - RSI, MACD, Bollinger Bands, Volume Profile
- **🎯 Smart Trading Signals** - AI-generated buy/sell recommendations with targets
- **📰 News & Sentiment** - Real-time news aggregation with sentiment analysis
- **💼 Portfolio Management** - Customizable watchlist and risk assessment
- **🎨 Modern UI** - Dark theme with interactive candlestick charts

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/anubhavJhanwar/FinSight.git
cd FinSight

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run main.py
```

The app will open at `http://localhost:8501`

### Requirements

```
streamlit>=1.45.0
pandas>=2.0.0
numpy>=1.23.0
yfinance>=0.2.0
prophet>=1.1.0
tensorflow>=2.0.0
scikit-learn>=1.3.0
plotly>=5.0.0
```

## 🤖 Machine Learning Models

| Model | Purpose | Strength |
|-------|---------|----------|
| **LSTM** | Time series forecasting | Captures long-term dependencies |
| **Random Forest** | Price prediction | Robust to overfitting |
| **Prophet** | Trend analysis | Seasonality detection |

## 📊 Technical Indicators

- **RSI** - Identifies overbought/oversold conditions
- **MACD** - Trend momentum and direction
- **Bollinger Bands** - Volatility and price levels
- **Volume Profile** - Support/resistance zones

## 💡 Usage

1. **Select Stock** - Click any stock card or add custom ticker
2. **Analyze** - View real-time prices, indicators, and AI predictions
3. **Trade Signals** - Review buy/sell recommendations with targets
4. **Compare** - Enable comparison mode for side-by-side analysis
5. **Train Models** - Batch train models for entire watchlist

## 📸 Screenshots

<div align="center">

### Main Dashboard
![Dashboard](images/candlestick_chart.png)

### Model Comparison
![Models](images/model_comparison.png)

### Volume Analysis
![Volume](images/volume_trends.png)

</div>

## 🗂️ Project Structure

```
finsight/
├── main.py                    # Main application
├── main_modern.py             # Modern UI version
├── train_watchlist_models.py  # Batch training script
├── saved_models/              # Trained models storage
├── images/                    # Screenshots
├── watchlist.json             # User watchlist
└── README.md                  # Documentation
```

## 🎯 Trading Signals

**Signal Generation:**
- RSI < 30 → Buy (Oversold)
- RSI > 70 → Sell (Overbought)
- MACD Bullish Crossover → Buy
- MACD Bearish Crossover → Sell
- Price at Lower BB → Buy
- Price at Upper BB → Sell

**Confidence Levels:**
- High: Multiple indicators align
- Medium: Single strong indicator
- Low: Weak signals

## 🛡️ Risk Assessment

Risk scores based on:
- 30-day volatility
- Maximum drawdown
- Price momentum

**Levels:** 🟢 Low (<30) | 🟡 Medium (30-60) | 🔴 High (>60)

## 📈 Data Source

**Yahoo Finance API** via [yfinance](https://github.com/ranaroussi/yfinance)
- Real-time stock prices
- Historical data
- Company information
- Stock news

## ⚠️ Disclaimer

**For educational purposes only. Not financial advice.**

- Past performance doesn't guarantee future results
- Always do your own research (DYOR)
- Consult a financial advisor before investing
- Developers not responsible for financial losses

## 🤝 Contributing

Contributions welcome! Fork the repo and submit a pull request.

## 📝 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [yfinance](https://github.com/ranaroussi/yfinance) - Yahoo Finance API wrapper
- [Streamlit](https://streamlit.io/) - Web framework
- [Prophet](https://facebook.github.io/prophet/) - Forecasting library
- [TensorFlow](https://www.tensorflow.org/) - Deep learning
- [Plotly](https://plotly.com/) - Interactive charts

---

<div align="center">

**Made with ❤️ for traders and developers**

⭐ Star this repo if you find it helpful!

</div>
