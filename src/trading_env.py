import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TradingEnvironment(gym.Env):
    def __init__(self, df, initial_balance=10000, transaction_cost=0.001):
        super(TradingEnvironment, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        self.reset()

    def reset(self):
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_value = self.initial_balance
        self.trades = []

        return self._get_observation()

    def _get_observation(self):
        if self.current_step >= len(self.df):
            return np.zeros(10)

        row = self.df.iloc[self.current_step]

        obs = np.array([
            row.get('Returns', 0),
            row.get('SMA_20', 0) / row['Close'] if row['Close'] > 0 else 0,
            row.get('SMA_50', 0) / row['Close'] if row['Close'] > 0 else 0,
            row.get('RSI', 50) / 100,
            row.get('MACD', 0),
            row.get('Volatility', 0),
            self.balance / self.initial_balance,
            self.shares_held,
            self.total_value / self.initial_balance,
            (self.current_step / len(self.df))
        ])

        return obs.astype(np.float32)

    def step(self, action):
        if self.current_step >= len(self.df) - 1:
            return self._get_observation(), 0, True, {}

        current_price = self.df.iloc[self.current_step]['Close']

        if action == 1:
            shares_to_buy = int(self.balance * 0.95 / current_price)
            if shares_to_buy > 0:
                cost = shares_to_buy * current_price * (1 + self.transaction_cost)
                if cost <= self.balance:
                    self.balance -= cost
                    self.shares_held += shares_to_buy
                    self.trades.append(('BUY', self.current_step, current_price, shares_to_buy))

        elif action == 2:
            if self.shares_held > 0:
                revenue = self.shares_held * current_price * (1 - self.transaction_cost)
                self.balance += revenue
                self.trades.append(('SELL', self.current_step, current_price, self.shares_held))
                self.shares_held = 0

        self.current_step += 1

        next_price = self.df.iloc[self.current_step]['Close']
        new_total_value = self.balance + self.shares_held * next_price

        reward = (new_total_value - self.total_value) / self.initial_balance

        self.total_value = new_total_value

        done = self.current_step >= len(self.df) - 1

        info = {
            'balance': self.balance,
            'shares_held': self.shares_held,
            'total_value': self.total_value,
            'current_price': next_price
        }

        return self._get_observation(), reward, done, info

    def get_portfolio_value(self):
        if len(self.df) == 0:
            return self.balance

        if self.current_step >= len(self.df):
            current_price = self.df.iloc[-1]['Close']
        else:
            current_price = self.df.iloc[min(self.current_step, len(self.df)-1)]['Close']

        return self.balance + self.shares_held * current_price
