# TradeSphere X | Financial Intelligence Platform

**An India-focused financial market research, portfolio analytics and risk intelligence platform built with Python and Streamlit.**

TradeSphere X is an integrated financial intelligence application designed to bring stock market research, portfolio management, quantitative analysis, valuation and risk assessment into one platform.

The project focuses on Indian financial markets, particularly NSE-listed equities, and combines financial analysis concepts with interactive dashboards and quantitative models.

---

## Project Overview

TradeSphere X aims to provide a structured environment for exploring financial markets, analysing companies, managing investment portfolios and understanding financial risk.

It brings together fundamental analysis, technical analysis, portfolio analytics, quantitative research and financial modelling in a single application.

## Key Features

### 1. Market Overview
- Financial market dashboard.
- Market indicators and portfolio overview.
- Interactive financial visualisations.

  <img width="1917" height="937" alt="Screenshot 2026-12-31 014818" src="https://github.com/user-attachments/assets/9e235459-95c5-4618-845d-94d24f30596e" />

### 2. NSE Stock Screener
- Search NSE-listed companies.
- Retrieve historical stock market data through Yahoo Finance.
- Multiple timeframes, including intraday and longer-term intervals where supported.
- Candlestick and OHLC charts.
- Technical indicators:
  - SMA and EMA
  - Bollinger Bands
  - RSI
  - MACD
  - VWAP
- Support and resistance analysis.
- Historical price data export.
  

### 3. Portfolio Management
- Record portfolio transactions.
- Track holdings and investment values.
- Calculate portfolio performance and profit/loss.
- Review portfolio allocation.
- Manual market price updates.
- Portfolio Monte Carlo simulation.

### 4. Portfolio Optimization
- Portfolio allocation analysis.
- Quantitative portfolio optimisation.
- Risk and return assessment.

### 5. Risk Intelligence
- Portfolio volatility and Sharpe ratio.
- Sortino ratio and maximum drawdown.
- Historical Value at Risk (VaR).
- Conditional Value at Risk (CVaR).
- Asset-level risk contributions.
- Correlation analysis.
- Stress testing and custom shock scenarios.
- Reverse stress testing.
- Monte Carlo market simulations.

### 6. Quantitative Research
- Historical return analysis.
- Technical indicator calculations.
- Strategy backtesting.
- Performance and risk metrics.
- Quantitative market research.

### 7. Equity Research
- Company financial analysis.
- Fundamental financial metrics.
- Financial statement-based research.
- Company valuation analysis.

### 8. DCF Valuation
- Discounted Cash Flow valuation.
- Free Cash Flow to Firm (FCFF) projections.
- Weighted Average Cost of Capital (WACC).
- Terminal value calculation.
- Sensitivity analysis using WACC and terminal growth assumptions.

### 9. Options Analytics
- Options pricing calculations.
- Options payoff analysis.
- Strategy payoff visualisations.
- Options-related quantitative analysis.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Financial data processing |
| NumPy | Numerical calculations |
| Plotly | Interactive charts and visualisations |
| SciPy | Scientific and quantitative calculations |
| SQLAlchemy | Database operations and ORM |
| SQLite | Local portfolio data storage |
| yfinance | Historical market data |
| Pytest | Testing framework |
| ReportLab | PDF generation support |

## Project Architecture

```text
TradeSphere-X/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
│   ├── styles.css
│   └── images/
│
├── components/
│   ├── charts.py
│   ├── metric_cards.py
│   └── sidebar.py
│
├── config/
│   └── settings.py
│
├── core/
│   ├── market_data.py
│   ├── portfolio_engine.py
│   ├── performance_engine.py
│   ├── risk_engine.py
│   ├── var_engine.py
│   ├── optimization_engine.py
│   ├── stress_testing.py
│   ├── options_engine.py
│   ├── valuation_engine.py
│   ├── fundamental_engine.py
│   ├── dcf_engine.py
│   ├── dcf_sensitivity_engine.py
│   ├── credit_risk_engine.py
│   ├── advanced_strategy_engine.py
│   ├── portfolio_monte_carlo_engine.py
│   └── market_monte_carlo_engine.py
│
├── database/
│   ├── db.py
│   ├── models.py
│   ├── portfolio_repository.py
│   └── price_repository.py
│
└── pages/
    ├── overview.py
    ├── portfolio_management.py
    ├── portfolio_optimization.py
    ├── nse_stock_screener.py
    ├── risk_intelligence.py
    ├── quantitative_research.py
    ├── equity_research.py
    ├── options_analytics.py
    └── dcf_valuation.py
```

*Note: This is a representative architecture. Keep the directory listing aligned with the actual files in your repository.*

---

## Installation and Setup

### Prerequisites

- Python 3.10 or later recommended.
- pip package manager.
- Internet connection for market data retrieval.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd TradeSphere-X
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser through Streamlit.

---

## Financial Models and Concepts

TradeSphere X incorporates several financial and quantitative concepts, including:

- Return and volatility analysis.
- Risk-adjusted performance measurement.
- Sharpe and Sortino ratios.
- Value at Risk and Conditional Value at Risk.
- Portfolio diversification and correlation.
- Monte Carlo simulation.
- Stress testing.
- Technical indicators.
- Discounted Cash Flow valuation.
- WACC and terminal value.
- Options pricing and payoff analysis.
- Strategy backtesting.

These models are intended for financial research and educational analysis.

---

## Data Sources and Limitations

- Historical equity market data is retrieved using Yahoo Finance through `yfinance`.
- NSE ticker availability and historical data coverage depend on the data provider.
- Intraday data availability is subject to Yahoo Finance interval and retention restrictions.
- Market data may be delayed, incomplete or unavailable for certain securities.
- Portfolio prices and manually entered values depend on the information provided by the user.
- Some dashboard examples or demonstration values may be simulated rather than live market data.

TradeSphere X is an independent research project and is not affiliated with NSE or Yahoo Finance.

## Future Scope

Potential future improvements include:

- More comprehensive financial statement analysis.
- Additional quantitative trading strategies.
- Improved market data integrations.
- Automated financial research reports.
- Expanded portfolio analytics.
- More extensive testing and validation.

## Disclaimer

TradeSphere X is developed for educational, research and portfolio demonstration purposes.

It does not provide personalised investment advice, guaranteed returns or recommendations to buy or sell securities. Financial calculations and market data should be independently verified before being used in real investment decisions.

## Author

**Developed as an individual financial technology and quantitative research project.**

**Project:** TradeSphere X  
**Domain:** Financial Technology | Equity Research | Quantitative Finance | Risk Analytics  


<img width="1917" height="937" alt="Screenshot 2026-12-31 014818" src="https://github.com/user-attachments/assets/9e235459-95c5-4618-845d-94d24f30596e" />
<img width="1917" height="937" alt="Screenshot 2026-12-31 014835" src="https://github.com/user-attachments/assets/584e20be-ae3f-46d0-b841-e19532592a53" />
<img width="1917" height="942" alt="Screenshot 2026-12-31 014855" src="https://github.com/user-attachments/assets/f1bdc6ee-3630-4109-98d6-8467cde69f1a" />
<img width="1917" height="936" alt="Screenshot 2026-12-31 014911" src="https://github.com/user-attachments/assets/27ebb7e4-ca44-467a-9632-33086ec2f072" />
<img width="1917" height="936" alt="Screenshot 2026-12-31 014931" src="https://github.com/user-attachments/assets/8746248c-245c-40b3-8186-5d4cea06e99d" />
<img width="1917" height="940" alt="Screenshot 2026-12-31 014920" src="https://github.com/user-attachments/assets/a9517e51-2ea2-4190-bbd2-6b7c328c4d11" />
<img width="1917" height="935" alt="Screenshot 2026-12-31 014944" src="https://github.com/user-attachments/assets/a176b4da-3a89-4bd1-9fa3-2431c5f47b41" />
<img width="1917" height="943" alt="Screenshot 2026-12-31 014950" src="https://github.com/user-attachments/assets/cb8b988a-3b14-4e54-b175-c7fddc60874b" />

---

**Built with Python, financial modelling and quantitative research.**
