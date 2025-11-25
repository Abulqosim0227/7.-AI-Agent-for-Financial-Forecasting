import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

class ForecastingModel:
    def __init__(self, model_type='linear'):
        self.model_type = model_type
        self.model = None
        self.predictions = None

    def prepare_features(self, df, lookback=5):
        features = []
        targets = []

        for i in range(lookback, len(df)):
            feature_row = df.iloc[i-lookback:i]['Close'].values
            target_row = df.iloc[i]['Close']

            features.append(feature_row)
            targets.append(target_row)

        return np.array(features), np.array(targets)

    def train(self, df, target_col='Close', lookback=5):
        if self.model_type == 'arima':
            return self._train_arima(df, target_col)
        elif self.model_type == 'prophet':
            return self._train_prophet(df, target_col)
        else:
            return self._train_ml(df, target_col, lookback)

    def _train_ml(self, df, target_col, lookback):
        X, y = self.prepare_features(df, lookback)

        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        if self.model_type == 'linear':
            self.model = LinearRegression()
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        return {
            'predictions': predictions,
            'actual': y_test,
            'train_score': self.model.score(X_train, y_train),
            'test_score': self.model.score(X_test, y_test)
        }

    def _train_arima(self, df, target_col):
        try:
            data = df[target_col].values

            train_size = int(len(data) * 0.8)
            train, test = data[:train_size], data[train_size:]

            model = ARIMA(train, order=(5, 1, 0))
            fitted_model = model.fit()

            predictions = fitted_model.forecast(steps=len(test))

            return {
                'predictions': predictions,
                'actual': test,
                'model': fitted_model
            }

        except Exception as e:
            print(f"ARIMA training error: {e}")
            return None

    def _train_prophet(self, df, target_col):
        try:
            prophet_df = df[['Date', target_col]].copy()
            prophet_df.columns = ['ds', 'y']

            train_size = int(len(prophet_df) * 0.8)
            train_df = prophet_df[:train_size]

            model = Prophet(daily_seasonality=True)
            model.fit(train_df)

            future = prophet_df[['ds']][train_size:]
            forecast = model.predict(future)

            return {
                'predictions': forecast['yhat'].values,
                'actual': prophet_df[train_size:]['y'].values,
                'forecast': forecast,
                'model': model
            }

        except Exception as e:
            print(f"Prophet training error: {e}")
            return None

    def predict(self, recent_data):
        if self.model is None:
            raise ValueError("Model not trained yet")

        if isinstance(recent_data, pd.Series):
            recent_data = recent_data.values

        if self.model_type in ['linear', 'random_forest']:
            return self.model.predict([recent_data])[0]
        else:
            return None

def compare_models(df, models=['linear', 'random_forest', 'arima']):
    results = {}

    for model_type in models:
        print(f"\nTraining {model_type}...")
        model = ForecastingModel(model_type)

        try:
            result = model.train(df)

            if result:
                predictions = result['predictions']
                actual = result['actual']

                mse = np.mean((predictions - actual) ** 2)
                mae = np.mean(np.abs(predictions - actual))
                mape = np.mean(np.abs((actual - predictions) / actual)) * 100

                results[model_type] = {
                    'predictions': predictions,
                    'actual': actual,
                    'mse': mse,
                    'mae': mae,
                    'mape': mape,
                    'model': model
                }

                print(f"{model_type.upper()} - MSE: {mse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")

        except Exception as e:
            print(f"Error training {model_type}: {e}")

    return results
