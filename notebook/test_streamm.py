import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import os
import time

st.set_page_config(page_title="Stock Market Analysis and Prediction App", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>📈 Stock Market Analysis & Prediction Dashboard</h1>",
    unsafe_allow_html=True
)

st.sidebar.header("⚙️ Controls")

# Load model
current_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(current_dir, 'models')

with open(os.path.join(models_dir, "xgb_model.pkl"), "rb") as f:
    model = pickle.load(f)

# Detect close column
def find_close_column(columns):
    for col in columns:
        if "close" in col.strip().lower():
            return col
    return None

# XGBoost prediction function
def predict_future_xgb(model, input_data, steps=60):
    temp_input = list(input_data)
    output = []

    for _ in range(steps):
        x_input = np.array(temp_input[-100:]).reshape(1, -1)
        yhat = model.predict(x_input)[0]

        output.append(yhat)
        temp_input.append(yhat)

    return output

st.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload your stock CSV file", type=["csv"])
future_days = st.sidebar.number_input("Enter number of future days to predict:", min_value=1, max_value=100, value=60)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    close_col = find_close_column(data.columns)

    if close_col is None:
        st.error("Could not find a 'Close' column.")
    else:
        st.success(f"Detected Close column: {close_col}")

        close_data = data[[close_col]].values

        # Select display range
        st.subheader("Historical Data Range for Plot")
        start_idx = st.number_input("Start index", 0, len(close_data)-1, max(0, len(close_data)-500))
        end_idx = st.number_input("End index", start_idx+1, len(close_data), len(close_data))

        # Prepare last 100 values
        n_steps = 100
        last_values = close_data[-n_steps:].flatten().tolist()

        # Predict future
        predicted_future = predict_future_xgb(model, last_values, future_days)
        predicted_future = np.array(predicted_future).reshape(-1, 1)

        # Create timeline
        day_new = np.arange(len(close_data))
        day_pred = np.arange(len(close_data), len(close_data) + future_days)

        # Slice data
        if end_idx > start_idx:
            day_new_slice = day_new[start_idx:end_idx]
            close_slice = close_data[start_idx:end_idx]
        else:
            day_new_slice = day_new
            close_slice = close_data

        # ----------------------------
        # 📊 Animation Plot
        # ----------------------------
        st.markdown("---")
        st.subheader(f"Future Forecast Animation (Next {future_days} Days)")

        plot_placeholder = st.empty()

        fig, ax = plt.subplots(figsize=(14, 7))
        fig.patch.set_facecolor('#121212')
        ax.set_facecolor('#121212')

        ax.tick_params(colors='white')
        ax.set_title("📈 Stock Price Forecast", color='white')

        line1, = ax.plot(day_new_slice, close_slice, color='#00bcd4', label='Actual Price')
        line2, = ax.plot([], [], color='#FFD700', linestyle='--', label='Prediction')

        ax.legend()
        ax.grid(alpha=0.3)

        ax.set_xlim(day_new_slice[0], day_pred[-1])
        ax.set_ylim(min(close_slice.min(), predicted_future.min()) * 0.95,
                    max(close_slice.max(), predicted_future.max()) * 1.05)

        plot_placeholder.pyplot(fig)

        for i in range(1, len(day_pred) + 1):
            line2.set_data(day_pred[:i], predicted_future[:i])
            plot_placeholder.pyplot(fig)
            time.sleep(0.01)

        # ----------------------------
        # 📥 Download CSV
        # ----------------------------
        forecast_df = pd.DataFrame({
            "Day": day_pred,
            "Predicted_Close": predicted_future.flatten()
        })

        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions", csv, "future_predictions.csv")

        # ----------------------------
        # 📊 KPI + Analysis
        # ----------------------------
        st.markdown("---")

        date_col = next((c for c in data.columns if 'date' in c.lower()), None)

        if date_col:
            data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
            data = data.dropna(subset=[date_col])
            data['Year'] = data[date_col].dt.year

            year_range = st.slider(
                "Select years",
                int(data['Year'].min()),
                int(data['Year'].max()),
                (int(data['Year'].min()), int(data['Year'].max()))
            )

            analysis_data = data[(data['Year'] >= year_range[0]) & (data['Year'] <= year_range[1])]
        else:
            analysis_data = data.copy()

        analysis_data[close_col] = pd.to_numeric(analysis_data[close_col], errors='coerce')
        analysis_data = analysis_data.dropna()

        latest = analysis_data[close_col].iloc[-1]
        prev = analysis_data[close_col].iloc[-2]

        pct_change = ((latest - prev) / prev) * 100

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Latest Price", f"${latest:.2f}")
        col2.metric("Change %", f"{pct_change:.2f}%")
        col3.metric("High", f"${analysis_data[close_col].max():.2f}")
        col4.metric("Low", f"${analysis_data[close_col].min():.2f}")

        # ----------------------------
        # 📉 Volatility
        # ----------------------------
        st.markdown("---")

        analysis_data['Return'] = analysis_data[close_col].pct_change()
        analysis_data['Volatility'] = analysis_data['Return'].rolling(20).std()

        fig_vol = px.line(analysis_data, y='Volatility', title="Rolling Volatility")
        st.plotly_chart(fig_vol, use_container_width=True)

        # ----------------------------
        # 📈 Moving Average
        # ----------------------------
        st.markdown("---")

        analysis_data['MA20'] = analysis_data[close_col].rolling(20).mean()
        analysis_data['MA50'] = analysis_data[close_col].rolling(50).mean()

        fig_ma = px.line(
            analysis_data,
            y=[close_col, 'MA20', 'MA50'],
            title="Moving Averages"
        )

        st.plotly_chart(fig_ma, use_container_width=True)