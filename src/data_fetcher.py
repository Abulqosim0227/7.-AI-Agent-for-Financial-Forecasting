import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

class StockDataFetcher:
    def __init__(self):
        self.data_dir = Path('data')
        self.data_dir.mkdir(exist_ok=True)

    def load_from_csv(self, symbol, csv_path='archive/sp500_stocks.csv'):
        try:
            df = pd.read_csv(csv_path)

            df_symbol = df[df['Symbol'] == symbol].copy()

            if len(df_symbol) == 0:
                print(f"No data found for {symbol} in CSV")
                return None

            df_symbol = df_symbol.dropna(subset=['Close'])

            if len(df_symbol) == 0:
                print(f"{symbol} has no valid price data in CSV")
                return None

            df_symbol['Date'] = pd.to_datetime(df_symbol['Date'])
            df_symbol = df_symbol.sort_values('Date').reset_index(drop=True)

            required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in df_symbol.columns for col in required_cols):
                print(f"Missing required columns for {symbol}")
                return None

            return df_symbol[required_cols + ['Symbol']]

        except Exception as e:
            print(f"Error loading CSV data for {symbol}: {e}")
            return None

    def fetch_stock_data(self, symbol, start_date=None, end_date=None, period='2y', source='yahoo'):
        if source == 'csv':
            return self.load_from_csv(symbol)

        if start_date is None:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365 * 2)

        try:
            ticker = yf.Ticker(symbol)

            if start_date and end_date:
                df = ticker.history(start=start_date, end=end_date)
            else:
                df = ticker.history(period=period)

            df = df.reset_index()
            df['Symbol'] = symbol

            return df

        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None

    def fetch_multiple_stocks(self, symbols, start_date=None, end_date=None):
        all_data = {}

        for symbol in symbols:
            print(f"Fetching {symbol}...")
            data = self.fetch_stock_data(symbol, start_date, end_date)

            if data is not None:
                all_data[symbol] = data

        return all_data

    def save_data(self, data, filename):
        filepath = self.data_dir / filename
        data.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")

    def load_data(self, filename):
        filepath = self.data_dir / filename

        if filepath.exists():
            return pd.read_csv(filepath, parse_dates=['Date'])
        else:
            print(f"File not found: {filepath}")
            return None

    def get_csv_symbols(self, csv_path='archive/sp500_stocks.csv', limit=None):
        try:
            df = pd.read_csv(csv_path)
            df_with_data = df.dropna(subset=['Close'])
            symbols = sorted(df_with_data['Symbol'].unique())

            if limit:
                return symbols[:limit]
            return symbols

        except Exception as e:
            print(f"Error reading CSV symbols: {e}")
            return []

    def get_sp500_symbols(self, limit=10):
        sp500_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA',
            'META', 'NVDA', 'JPM', 'V', 'WMT',
            'PG', 'MA', 'UNH', 'HD', 'DIS',
            'NFLX', 'PYPL', 'INTC', 'CSCO', 'PFE'
        ]

        return sp500_symbols[:limit]

    def add_technical_indicators(self, df):
        if df is None or len(df) == 0:
            return df

        df = df.copy()

        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))

        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()

        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)

        df['Volatility'] = df['Returns'].rolling(window=20).std()

        df_clean = df.dropna()

        if len(df_clean) < 50:
            print(f"Warning: Only {len(df_clean)} valid rows after adding indicators")

        return df_clean
