# AI Agent for Financial Forecasting

Reinforcement Learning + Traditional Forecasting for Stock Market Prediction

## Overview

This project combines **Reinforcement Learning** (Q-Learning) with traditional forecasting techniques to create an adaptive AI agent that learns optimal trading strategies from historical stock data.

### Key Features

- **RL Agent**: Q-Learning algorithm for trading decisions
- **Traditional Models**: ARIMA, Prophet, Linear Regression, Random Forest
- **Real-time Data**: Yahoo Finance API integration
- **Technical Indicators**: RSI, MACD, SMA, Bollinger Bands
- **Backtesting**: Compare strategies with buy-and-hold
- **Interactive Dashboard**: Streamlit visualization
- **Performance Metrics**: Sharpe ratio, max drawdown, returns

## Project Structure

```
7. AI Agent for Financial Forecasting/
├── data/                    # Stock data (CSV files)
├── models/                  # Saved forecasting models
├── agents/                  # Saved RL agents
├── src/
│   ├── data_fetcher.py     # Yahoo Finance data retrieval
│   ├── trading_env.py      # OpenAI Gym trading environment
│   ├── rl_agent.py         # Q-Learning agent
│   ├── forecasting_models.py  # ARIMA, Prophet, ML models
│   └── utils.py            # Metrics and utilities
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Installation

```bash
cd "7. AI Agent for Financial Forecasting"
pip install -r requirements.txt
```

## Quick Start

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

### Python API Usage

**Fetch Stock Data:**
```python
from src.data_fetcher import StockDataFetcher

fetcher = StockDataFetcher()
df = fetcher.fetch_stock_data('AAPL', period='2y')
df = fetcher.add_technical_indicators(df)
```

**Train RL Agent:**
```python
from src.trading_env import TradingEnvironment
from src.rl_agent import QLearningAgent

env = TradingEnvironment(df, initial_balance=10000)
agent = QLearningAgent(state_size=10, action_size=3)

history = agent.train(env, episodes=100)

agent.save('agents/aapl_agent.pkl')
```

**Forecasting:**
```python
from src.forecasting_models import ForecastingModel, compare_models

results = compare_models(df, models=['linear', 'random_forest', 'arima'])

for model_name, result in results.items():
    print(f"{model_name}: MAE = {result['mae']:.4f}")
```

## Reinforcement Learning

### Q-Learning Agent

**Algorithm:**
- State: Technical indicators + portfolio status
- Actions: BUY (1), SELL (2), HOLD (0)
- Reward: Change in portfolio value
- Learning: Temporal Difference (TD) updates

**State Features (10 dimensions):**
1. Daily returns
2. SMA 20 / Current Price
3. SMA 50 / Current Price
4. RSI (0-100) normalized
5. MACD value
6. Volatility (20-day rolling std)
7. Normalized balance
8. Shares held
9. Normalized total portfolio value
10. Time progress (0-1)

**Q-Table:**
- Discretized state space
- Hash table implementation
- Epsilon-greedy exploration

**Training Process:**
```python
for episode in range(episodes):
    state = env.reset()
    while not done:
        action = agent.get_action(state)  # Epsilon-greedy
        next_state, reward, done, info = env.step(action)
        agent.update(state, action, reward, next_state, done)  # Q-learning
        state = next_state
```

**Hyperparameters:**
- Learning Rate: 0.001
- Discount Factor: 0.95
- Epsilon: 1.0 → 0.01 (decay: 0.995)

### Trading Environment

**OpenAI Gym Interface:**
```python
class TradingEnvironment(gym.Env):
    action_space = Discrete(3)  # BUY, SELL, HOLD
    observation_space = Box(shape=(10,))
```

**Transaction Costs:**
- 0.1% per trade (configurable)
- Realistic market simulation

**Portfolio Management:**
- Cash balance tracking
- Shares held tracking
- Total value calculation

## Traditional Forecasting

### Models Implemented

**1. ARIMA (AutoRegressive Integrated Moving Average)**
```python
model = ARIMA(data, order=(5, 1, 0))
forecast = model.fit().forecast(steps=30)
```

**2. Prophet (Facebook)**
```python
model = Prophet(daily_seasonality=True)
model.fit(train_data)
forecast = model.predict(future_dates)
```

**3. Linear Regression**
```python
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**4. Random Forest**
```python
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)
```

### Feature Engineering

**Lookback Windows:**
- Use previous N days to predict next day
- Configurable window size (default: 5)

**Technical Indicators:**
- SMA (Simple Moving Average)
- EMA (Exponential Moving Average)
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands
- Volatility

## Dashboard Features

### 1. Data Explorer
- Load stock data from Yahoo Finance
- Interactive candlestick charts
- Technical indicator visualization
- Volume analysis
- Raw data table

### 2. Train RL Agent
- Configure training parameters
- Real-time training progress
- Reward visualization
- Portfolio value tracking
- Q-table statistics

### 3. Forecasting Models
- Train multiple models
- Compare performance (MSE, MAE, MAPE)
- Actual vs Predicted plots
- Model selection

### 4. Backtest & Compare
- Compare RL Agent vs Buy-and-Hold
- Performance metrics
- Sharpe ratio, max drawdown
- Portfolio value over time

### 5. Live Simulation
- Step-by-step decision visualization
- Current market state
- Agent action recommendations

## Performance Metrics

### Sharpe Ratio
**Formula:**
```
Sharpe = sqrt(252) * (mean(excess_returns) / std(excess_returns))
```

**Interpretation:**
- < 1: Poor
- 1-2: Good
- 2-3: Very Good
- > 3: Excellent

### Maximum Drawdown
**Formula:**
```
MaxDD = min((Value - RunningMax) / RunningMax)
```

**Interpretation:**
- Lower is better
- Measures worst peak-to-trough decline

### Total Return
**Formula:**
```
Return = (Final_Value - Initial_Value) / Initial_Value
```

## Backtesting

### Buy-and-Hold Baseline
```python
from src.utils import buy_and_hold_baseline

baseline = buy_and_hold_baseline(df, initial_balance=10000)
print(f"Buy & Hold Return: {baseline['return']:.2%}")
```

### Custom Strategy
```python
def sma_crossover_strategy(df_slice):
    if len(df_slice) < 2:
        return 'HOLD'

    current = df_slice.iloc[-1]
    previous = df_slice.iloc[-2]

    if current['SMA_20'] > current['SMA_50'] and previous['SMA_20'] <= previous['SMA_50']:
        return 'BUY'
    elif current['SMA_20'] < current['SMA_50'] and previous['SMA_20'] >= previous['SMA_50']:
        return 'SELL'

    return 'HOLD'

from src.utils import backtest_strategy

result = backtest_strategy(df, sma_crossover_strategy)
```

## Real-World Deployment

### API Trading Integration

```python
# Example: Alpaca Trading API
import alpaca_trade_api as tradeapi

api = tradeapi.REST('API_KEY', 'SECRET_KEY', base_url='https://paper-api.alpaca.markets')

# Get agent decision
action = agent.get_action(current_state, training=False)

# Execute trade
if action == 1:  # BUY
    api.submit_order(symbol='AAPL', qty=10, side='buy', type='market')
elif action == 2:  # SELL
    api.submit_order(symbol='AAPL', qty=10, side='sell', type='market')
```

### Scheduled Retraining

```python
from apscheduler.schedulers.background import BackgroundScheduler

def retrain_agent():
    df = fetcher.fetch_stock_data('AAPL', period='2y')
    df = fetcher.add_technical_indicators(df)

    env = TradingEnvironment(df)
    agent.train(env, episodes=50)
    agent.save('agents/aapl_agent.pkl')

scheduler = BackgroundScheduler()
scheduler.add_job(retrain_agent, 'cron', hour=18)  # Daily at 6 PM
scheduler.start()
```

## Advanced Features

### Portfolio Optimization

```python
# Multi-asset trading
symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA']

for symbol in symbols:
    df = fetcher.fetch_stock_data(symbol)
    env = TradingEnvironment(df)
    agent = QLearningAgent(state_size=10, action_size=3)
    agent.train(env, episodes=100)
    agent.save(f'agents/{symbol}_agent.pkl')
```

### Ensemble Forecasting

```python
from src.forecasting_models import ForecastingModel

models = {
    'linear': ForecastingModel('linear'),
    'rf': ForecastingModel('random_forest'),
    'arima': ForecastingModel('arima')
}

predictions = []
for name, model in models.items():
    result = model.train(df)
    predictions.append(result['predictions'])

ensemble_pred = np.mean(predictions, axis=0)
```

## Limitations & Risks

### Technical Limitations
- Q-Learning struggles with large state spaces
- Assumes market stationarity
- Transaction costs reduce profitability
- Limited to historical patterns

### Market Risks
- Past performance ≠ future results
- Black swan events unpredictable
- Market regime changes
- Slippage and liquidity issues
- Overnight gaps

### Overfitting
- Agent may overfit to training data
- Solution: Regular retraining, validation sets

## Best Practices

### Risk Management
1. **Position Sizing**: Never risk more than 2% per trade
2. **Stop Losses**: Set maximum acceptable loss
3. **Diversification**: Trade multiple uncorrelated assets
4. **Backtesting**: Always test on out-of-sample data

### Model Maintenance
1. **Retrain Regularly**: Weekly or monthly
2. **Monitor Performance**: Track live vs expected results
3. **Version Control**: Save different model versions
4. **A/B Testing**: Compare strategies

## Datasets

### S&P 500 Stocks
```python
symbols = fetcher.get_sp500_symbols(limit=20)

# Top 20: AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA, JPM, V, WMT, etc.
```

### Cryptocurrencies
```python
crypto_symbols = ['BTC-USD', 'ETH-USD', 'BNB-USD']
df = fetcher.fetch_stock_data('BTC-USD', period='2y')
```

### Historical Data
- Yahoo Finance: Free, real-time, historical
- Alpha Vantage: API key required
- Quandl: Premium data sources

## Future Enhancements

### Deep Reinforcement Learning
- Deep Q-Network (DQN)
- Actor-Critic methods
- Proximal Policy Optimization (PPO)

### Advanced Features
- News sentiment analysis
- Social media sentiment
- Macro-economic indicators
- Multi-timeframe analysis
- Options trading strategies

### Production Features
- Real-time data streaming
- Auto-scaling infrastructure
- Risk monitoring dashboard
- Trade execution API
- Performance analytics

## Troubleshooting

### Data Fetch Errors
```python
# Check internet connection
# Verify symbol is valid
ticker = yf.Ticker('AAPL')
info = ticker.info
```

### Training Not Converging
- Increase episodes
- Adjust learning rate
- Check reward function
- Reduce epsilon decay

### Poor Backtest Performance
- More training data needed
- Transaction costs too high
- Overfitting to training period
- Try different features

## License

MIT License

---

**⚠️ DISCLAIMER:** This is for educational purposes only. Not financial advice. Trading involves substantial risk of loss. Always consult licensed financial advisors before making investment decisions. Past performance does not guarantee future results.
