import sys
from pathlib import Path

current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_fetcher import StockDataFetcher
from src.trading_env import TradingEnvironment
from src.rl_agent import QLearningAgent
from src.forecasting_models import ForecastingModel, compare_models
from src.utils import calculate_metrics, buy_and_hold_baseline

st.set_page_config(
    page_title="AI Financial Forecasting",
    page_icon="📈",
    layout="wide"
)

@st.cache_data
def load_stock_data(symbol, period='2y', source='yahoo'):
    fetcher = StockDataFetcher()
    df = fetcher.fetch_stock_data(symbol, period=period, source=source)
    if df is not None:
        df = fetcher.add_technical_indicators(df)
    return df

def main():
    st.title("AI Agent for Financial Forecasting")
    st.markdown("Reinforcement Learning + Traditional Forecasting for Stock Market Prediction")

    tabs = st.tabs([
        "Data Explorer",
        "Train RL Agent",
        "Forecasting Models",
        "Backtest & Compare",
        "Live Simulation",
        "About"
    ])

    fetcher = StockDataFetcher()

    with tabs[0]:
        st.header("Stock Data Explorer")

        data_source = st.radio("Data Source", ["Local CSV", "Yahoo Finance"], index=0)

        if data_source == "Local CSV":
            symbols = fetcher.get_csv_symbols(limit=50)
            if not symbols:
                st.error("Could not load symbols from CSV. Using default list.")
                symbols = fetcher.get_sp500_symbols(20)
            st.info(f"Loaded {len(symbols)} stocks from CSV")
        else:
            symbols = fetcher.get_sp500_symbols(20)

        col1, col2 = st.columns([2, 1])

        with col1:
            symbol = st.selectbox("Select Stock Symbol", symbols, index=0)

        with col2:

            if data_source == "Yahoo Finance":
                period = st.selectbox("Time Period", ['1mo', '3mo', '6mo', '1y', '2y', '5y'], index=4)
            else:
                period = '2y'
                st.write("Period: All available")

        if st.button("Load Data"):
            source = 'csv' if data_source == "Local CSV" else 'yahoo'
            with st.spinner(f"Loading {symbol} data from {data_source}..."):
                df = load_stock_data(symbol, period, source=source)

                if df is not None:
                    st.session_state['stock_data'] = df
                    st.session_state['symbol'] = symbol
                    st.success(f"Loaded {len(df)} days of {symbol} data")
                else:
                    st.error("Failed to load data")

        if 'stock_data' in st.session_state:
            df = st.session_state['stock_data']

            st.subheader(f"{st.session_state['symbol']} Price Chart")

            fig = go.Figure()

            fig.add_trace(go.Candlestick(
                x=df['Date'],
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                name='Price'
            ))

            if 'SMA_20' in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['Date'],
                    y=df['SMA_20'],
                    name='SMA 20',
                    line=dict(color='orange', width=1)
                ))

            if 'SMA_50' in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['Date'],
                    y=df['SMA_50'],
                    name='SMA 50',
                    line=dict(color='blue', width=1)
                ))

            fig.update_layout(
                title=f"{st.session_state['symbol']} Stock Price",
                yaxis_title='Price ($)',
                xaxis_rangeslider_visible=False
            )

            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Technical Indicators")

                if 'RSI' in df.columns:
                    fig_rsi = go.Figure()
                    fig_rsi.add_trace(go.Scatter(x=df['Date'], y=df['RSI'], name='RSI'))
                    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                    fig_rsi.update_layout(title="RSI (Relative Strength Index)", yaxis_title="RSI")
                    st.plotly_chart(fig_rsi, use_container_width=True)

            with col2:
                st.subheader("Volume")

                fig_vol = go.Figure()
                fig_vol.add_trace(go.Bar(x=df['Date'], y=df['Volume'], name='Volume'))
                fig_vol.update_layout(title="Trading Volume", yaxis_title="Volume")
                st.plotly_chart(fig_vol, use_container_width=True)

            with st.expander("View Raw Data"):
                st.dataframe(df.tail(100))

    with tabs[1]:
        st.header("Train Reinforcement Learning Agent")

        if 'stock_data' not in st.session_state:
            st.warning("Please load stock data first in the Data Explorer tab")
        else:
            df = st.session_state['stock_data']

            st.subheader("Training Configuration")

            col1, col2, col3 = st.columns(3)

            with col1:
                episodes = st.slider("Training Episodes", 10, 500, 100, step=10)

            with col2:
                initial_balance = st.number_input("Initial Balance ($)", 1000, 100000, 10000, step=1000)

            with col3:
                learning_rate = st.select_slider(
                    "Learning Rate",
                    options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
                    value=0.001
                )

            if st.button("Train Agent", type="primary"):
                with st.spinner(f"Training RL agent for {episodes} episodes..."):
                    env = TradingEnvironment(df, initial_balance=initial_balance)

                    agent = QLearningAgent(
                        state_size=10,
                        action_size=3,
                        learning_rate=learning_rate
                    )

                    history = agent.train(env, episodes=episodes)

                    st.session_state['trained_agent'] = agent
                    st.session_state['training_history'] = history

                    st.success("Training complete!")

            if 'training_history' in st.session_state:
                history = st.session_state['training_history']

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Training Rewards")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=history['episodes'],
                        y=history['rewards'],
                        mode='lines',
                        name='Episode Reward'
                    ))
                    fig.update_layout(xaxis_title="Episode", yaxis_title="Total Reward")
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.subheader("Portfolio Value")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=history['episodes'],
                        y=history['portfolio_values'],
                        mode='lines',
                        name='Portfolio Value',
                        fill='tozeroy'
                    ))
                    fig.add_hline(y=initial_balance, line_dash="dash", annotation_text="Initial Balance")
                    fig.update_layout(xaxis_title="Episode", yaxis_title="Portfolio Value ($)")
                    st.plotly_chart(fig, use_container_width=True)

                final_value = history['portfolio_values'][-1]
                total_return = (final_value - initial_balance) / initial_balance

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Final Portfolio Value", f"${final_value:,.2f}")

                with col2:
                    st.metric("Total Return", f"{total_return:.2%}")

                with col3:
                    st.metric("Q-Table Size", len(st.session_state['trained_agent'].q_table))

    with tabs[2]:
        st.header("Traditional Forecasting Models")

        if 'stock_data' not in st.session_state:
            st.warning("Please load stock data first in the Data Explorer tab")
        else:
            df = st.session_state['stock_data']

            st.subheader("Model Selection")

            models_to_compare = st.multiselect(
                "Select models to compare",
                ['linear', 'random_forest', 'arima', 'prophet'],
                default=['linear', 'random_forest']
            )

            if st.button("Train & Compare Models"):
                with st.spinner("Training models..."):
                    results = compare_models(df, models_to_compare)

                    st.session_state['forecast_results'] = results

                    st.success(f"Trained {len(results)} models")

            if 'forecast_results' in st.session_state:
                results = st.session_state['forecast_results']

                st.subheader("Model Comparison")

                comparison_df = pd.DataFrame({
                    'Model': list(results.keys()),
                    'MSE': [results[m]['mse'] for m in results.keys()],
                    'MAE': [results[m]['mae'] for m in results.keys()],
                    'MAPE (%)': [results[m]['mape'] for m in results.keys()]
                })

                st.dataframe(comparison_df.style.highlight_min(subset=['MSE', 'MAE', 'MAPE (%)'], axis=0))

                for model_name, result in results.items():
                    with st.expander(f"{model_name.upper()} - Predictions"):
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(
                            y=result['actual'],
                            mode='lines',
                            name='Actual',
                            line=dict(color='blue')
                        ))

                        fig.add_trace(go.Scatter(
                            y=result['predictions'],
                            mode='lines',
                            name='Predicted',
                            line=dict(color='red', dash='dash')
                        ))

                        fig.update_layout(
                            title=f"{model_name.upper()} - Actual vs Predicted",
                            yaxis_title="Price ($)"
                        )

                        st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.header("Backtest & Performance Comparison")

        if 'stock_data' not in st.session_state:
            st.warning("Please load stock data first")
        else:
            df = st.session_state['stock_data']

            st.subheader("Compare Strategies")

            strategies = []

            if 'trained_agent' in st.session_state:
                strategies.append("RL Agent")

            strategies.extend(["Buy & Hold", "SMA Crossover"])

            selected_strategies = st.multiselect(
                "Select strategies to compare",
                strategies,
                default=strategies[:2] if len(strategies) >= 2 else strategies
            )

            if st.button("Run Backtest"):
                initial_balance = 10000
                results = {}

                if "Buy & Hold" in selected_strategies:
                    bh_result = buy_and_hold_baseline(df, initial_balance)
                    results['Buy & Hold'] = bh_result

                if "RL Agent" in selected_strategies and 'trained_agent' in st.session_state:
                    env = TradingEnvironment(df, initial_balance=initial_balance)
                    agent = st.session_state['trained_agent']

                    state = env.reset()
                    done = False
                    portfolio_values = [initial_balance]

                    while not done:
                        action = agent.get_action(state, training=False)
                        state, reward, done, info = env.step(action)
                        portfolio_values.append(info['total_value'])

                    results['RL Agent'] = {'portfolio_values': portfolio_values}

                st.session_state['backtest_results'] = results

            if 'backtest_results' in st.session_state:
                results = st.session_state['backtest_results']

                st.subheader("Portfolio Value Over Time")

                fig = go.Figure()

                for strategy_name, result in results.items():
                    fig.add_trace(go.Scatter(
                        y=result['portfolio_values'],
                        mode='lines',
                        name=strategy_name
                    ))

                fig.update_layout(
                    xaxis_title="Time Steps",
                    yaxis_title="Portfolio Value ($)"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Performance Metrics")

                metrics_data = []
                for strategy_name, result in results.items():
                    metrics = calculate_metrics(result['portfolio_values'], 10000)
                    metrics['Strategy'] = strategy_name
                    metrics_data.append(metrics)

                metrics_df = pd.DataFrame(metrics_data)
                metrics_df = metrics_df[['Strategy', 'final_value', 'total_return', 'sharpe_ratio', 'max_drawdown']]
                metrics_df.columns = ['Strategy', 'Final Value ($)', 'Total Return (%)', 'Sharpe Ratio', 'Max Drawdown (%)']

                metrics_df['Total Return (%)'] *= 100
                metrics_df['Max Drawdown (%)'] *= 100

                st.dataframe(metrics_df.style.format({
                    'Final Value ($)': '${:,.2f}',
                    'Total Return (%)': '{:.2f}%',
                    'Sharpe Ratio': '{:.3f}',
                    'Max Drawdown (%)': '{:.2f}%'
                }))

    with tabs[4]:
        st.header("Live Trading Simulation")

        st.info("This tab would connect to real-time market data for live simulation. Currently showing historical simulation.")

        if 'stock_data' not in st.session_state or 'trained_agent' not in st.session_state:
            st.warning("Please load data and train an agent first")
        else:
            st.subheader("Real-time Decision Visualization")

            st.write("Agent makes decisions based on current market state:")

            df = st.session_state['stock_data']

            current_idx = st.slider("Current Time Step", 0, len(df)-1, len(df)//2)

            current_data = df.iloc[:current_idx+1]

            if len(current_data) > 20:
                env = TradingEnvironment(current_data.tail(50), initial_balance=10000)
                agent = st.session_state['trained_agent']

                state = env.reset()
                action = agent.get_action(state, training=False)

                action_names = ['HOLD', 'BUY', 'SELL']

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Current Price", f"${df.iloc[current_idx]['Close']:.2f}")

                with col2:
                    st.metric("Agent Action", action_names[action])

                with col3:
                    if 'RSI' in df.columns:
                        st.metric("RSI", f"{df.iloc[current_idx]['RSI']:.2f}")

    with tabs[5]:
        st.header("About AI Financial Forecasting")

        st.markdown("""
        ### Overview

        This system combines **Reinforcement Learning** with **Traditional Forecasting** to predict stock movements
        and make trading decisions.

        ### Components

        **1. Reinforcement Learning Agent (Q-Learning)**
        - Learns optimal trading strategy through trial and error
        - Receives rewards based on portfolio returns
        - Actions: BUY, SELL, HOLD
        - State: Technical indicators, portfolio status

        **2. Traditional Forecasting Models**
        - **ARIMA**: Time series forecasting
        - **Prophet**: Facebook's forecasting tool
        - **Linear Regression**: Simple baseline
        - **Random Forest**: Ensemble method

        **3. Trading Environment**
        - Simulated stock market
        - Transaction costs
        - Portfolio management
        - Reward calculation

        ### Reinforcement Learning

        **Q-Learning Algorithm:**
        - Agent learns Q-values for state-action pairs
        - Q(s, a) = expected future reward for action a in state s
        - Epsilon-greedy exploration strategy
        - Temporal difference learning

        **State Features:**
        - Price returns
        - Moving averages (SMA 20, SMA 50)
        - RSI (momentum indicator)
        - MACD (trend indicator)
        - Volatility
        - Portfolio balance and shares

        **Reward Function:**
        - Based on portfolio value change
        - Penalized by transaction costs
        - Normalized by initial balance

        ### Performance Metrics

        **Sharpe Ratio:**
        - Risk-adjusted return measure
        - Higher is better (> 1 is good)

        **Maximum Drawdown:**
        - Largest peak-to-trough decline
        - Lower is better

        **Total Return:**
        - (Final Value - Initial Value) / Initial Value

        ### Use Cases

        - Algorithmic trading research
        - Portfolio optimization
        - Risk management
        - Strategy backtesting

        ### Limitations

        **RL Agent:**
        - Requires significant training data
        - May overfit to training period
        - Transaction costs impact performance
        - No guarantee of future performance

        **Market Conditions:**
        - Past performance != future results
        - Black swan events not predictable
        - Market regime changes
        - Slippage and liquidity issues

        ### Best Practices

        1. **Diversification**: Don't rely on single stock
        2. **Risk Management**: Set stop-losses
        3. **Backtesting**: Test on out-of-sample data
        4. **Regular Retraining**: Update models with new data
        5. **Human Oversight**: Don't automate critical decisions

        ### Dataset

        **S&P 500 Stocks:**
        - Real-time data via Yahoo Finance API
        - Historical prices and volume
        - Automatically updated

        ### Future Enhancements

        - Deep Q-Network (DQN) with neural networks
        - Multi-asset portfolio optimization
        - News sentiment integration
        - Real-time trading API connection
        - Advanced risk metrics (VaR, CVaR)

        ---

        **Disclaimer:** This is for educational purposes only. Not financial advice.
        Always consult professionals before making investment decisions.
        """)

if __name__ == "__main__":
    main()
