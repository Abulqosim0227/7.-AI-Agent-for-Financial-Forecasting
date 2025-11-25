import numpy as np
import pandas as pd
import pickle
from pathlib import Path

def calculate_returns(df):
    df = df.copy()
    df['Daily_Return'] = df['Close'].pct_change()
    df['Cumulative_Return'] = (1 + df['Daily_Return']).cumprod() - 1
    return df

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    excess_returns = returns - risk_free_rate / 252
    return np.sqrt(252) * excess_returns.mean() / excess_returns.std()

def calculate_max_drawdown(portfolio_values):
    cumulative = np.array(portfolio_values)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()

def calculate_metrics(portfolio_values, initial_balance):
    portfolio_values = np.array(portfolio_values)

    total_return = (portfolio_values[-1] - initial_balance) / initial_balance
    daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]

    sharpe = calculate_sharpe_ratio(pd.Series(daily_returns))
    max_dd = calculate_max_drawdown(portfolio_values)

    metrics = {
        'total_return': total_return,
        'final_value': portfolio_values[-1],
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'avg_daily_return': daily_returns.mean(),
        'volatility': daily_returns.std()
    }

    return metrics

def save_agent(agent, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'wb') as f:
        pickle.dump(agent, f)

    print(f"Agent saved to {filepath}")

def load_agent(filepath):
    with open(filepath, 'rb') as f:
        agent = pickle.load(f)

    print(f"Agent loaded from {filepath}")
    return agent

def backtest_strategy(df, strategy, initial_balance=10000):
    balance = initial_balance
    shares = 0
    portfolio_values = [initial_balance]
    trades = []

    for i in range(1, len(df)):
        current_price = df.iloc[i]['Close']
        signal = strategy(df.iloc[:i])

        if signal == 'BUY' and balance > current_price:
            shares_to_buy = int(balance * 0.95 / current_price)
            cost = shares_to_buy * current_price
            balance -= cost
            shares += shares_to_buy
            trades.append(('BUY', i, current_price, shares_to_buy))

        elif signal == 'SELL' and shares > 0:
            revenue = shares * current_price
            balance += revenue
            trades.append(('SELL', i, current_price, shares))
            shares = 0

        portfolio_value = balance + shares * current_price
        portfolio_values.append(portfolio_value)

    return {
        'portfolio_values': portfolio_values,
        'trades': trades,
        'final_balance': balance,
        'shares_held': shares
    }

def buy_and_hold_baseline(df, initial_balance=10000):
    initial_price = df.iloc[0]['Close']
    shares = int(initial_balance / initial_price)
    balance = initial_balance - (shares * initial_price)

    portfolio_values = []
    for i in range(len(df)):
        current_price = df.iloc[i]['Close']
        portfolio_value = balance + shares * current_price
        portfolio_values.append(portfolio_value)

    return {
        'portfolio_values': portfolio_values,
        'final_value': portfolio_values[-1],
        'return': (portfolio_values[-1] - initial_balance) / initial_balance
    }
