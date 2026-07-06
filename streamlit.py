
import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import os
import time

# Load scaler and model
from keras.models import load_model
import pickle

st.markdown(
    "<h1 style='text-align: center;'>📈 Stock Market Analysis & Prediction Dashboard</h1>",
    unsafe_allow_html=True
)
 

st.sidebar.header("⚙️ Controls")



# Get the absolute path to the models directory
current_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(current_dir, 'models')

# Load model
try:
    model = load_model(os.path.join(models_dir, "model.keras"))
except:
    model = load_model(os.path.join(models_dir, "model.h5"))

# Load scaler
with open(os.path.join(models_dir, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)



def find_close_column(columns):
    """Detect column containing 'close' (case-insensitive)."""
    for col in columns:
        if "close" in col.strip().lower():
            return col
    return None


st.set_page_config(page_title="Stock Market Analysis and Prediction App", layout="wide")

st.markdown("---")


 
# File uploader
uploaded_file = st.sidebar.file_uploader("Upload your stock CSV file", type=["csv"])

# Number of future days input
future_days = st.sidebar.number_input("Enter number of future days to predict:", min_value=1, max_value=100, value=60)

if uploaded_file is not None:   
    # Read uploaded CSV
    data = pd.read_csv(uploaded_file)

    # Detect Close column
    close_col = find_close_column(data.columns)

    if close_col is None:
        st.error("Could not find a 'Close' column in your dataset. Please check the file.")
    else:
        st.success(f"Detected Close column: **{close_col}**")



        # Extract Close prices
        close_data = data[[close_col]].values

        # Data range inputs for plotting
        st.subheader("Historical Data Range for Plot")
        start_idx = st.number_input("Start index for historical data:", min_value=0, max_value=len(close_data)-1, value=max(0, len(close_data)-500))
        end_idx = st.number_input("End index for historical data:", min_value=start_idx+1, max_value=len(close_data), value=len(close_data))

        # Scale
        scaled_close = scaler.transform(close_data)

        # Use last 100 points as input
        n_steps = 100
        x_input = scaled_close[-n_steps:].reshape(1, -1)
        temp_input = list(x_input[0])

        # Forecast for future_days
        lst_output = []
        n_steps = 100
        # Take the last n_steps from the data as the starting point
        temp_input = list(scaled_close[-n_steps:].flatten())
 
        i = 0
        while i < future_days:
            if len(temp_input) > n_steps:
                x_input = np.array(temp_input[1:])
                x_input = x_input.reshape((1, n_steps, 1))
                yhat = model.predict(x_input, verbose=0)
                temp_input.extend(yhat[0].tolist())
                temp_input = temp_input[1:]
                lst_output.extend(yhat.tolist())
                i += 1
            else:
                x_input = np.array(temp_input).reshape((1, n_steps, 1))
                yhat = model.predict(x_input, verbose=0)
                temp_input.extend(yhat[0].tolist())
                lst_output.extend(yhat.tolist())
                i += 1

        # Inverse transform predictions
        predicted_future = scaler.inverse_transform(lst_output)
        predicted_future = scaler.inverse_transform(np.array(lst_output).reshape(-1, 1))

        # Build day indices
        day_new = np.arange(len(close_data))
        day_pred = np.arange(len(close_data), len(close_data) + future_days)

        # Slice the data to show only the selected range for better visibility
        if end_idx > start_idx:
            day_new_slice = day_new[start_idx:end_idx]
            scaled_close_slice = scaled_close[start_idx:end_idx]
        else:
            # If invalid range, show all
            day_new_slice = day_new
            scaled_close_slice = scaled_close


        # Animate only the prediction data with dark theme
        st.markdown("---")
        st.subheader("Future Forecast Animation (Next {} Days)".format(future_days))
 
        # Create a placeholder for the plot
        plot_placeholder = st.empty()

        # Prepare data
        true_data = scaler.inverse_transform(scaled_close_slice)
        pred_data = predicted_future

        # Setup dark theme
        fig, ax = plt.subplots(figsize=(14, 7))
        fig.patch.set_facecolor('#121212')
        ax.set_facecolor('#121212')
        ax.tick_params(colors='white')
        ax.spines['bottom'].set_color('#888')
        ax.spines['top'].set_color('#888')
        ax.spines['right'].set_color('#888')
        ax.spines['left'].set_color('#888')
        ax.title.set_color('#fff')
        ax.yaxis.label.set_color('#ccc')
        ax.xaxis.label.set_color('#ccc')

        # Plot actual historical data fully upfront
        line1, = ax.plot(day_new_slice, true_data, color='#00bcd4', label='Actual Close Price', linewidth=2)
        line2_glow, = ax.plot([], [], color='#FFD700', alpha=0.5, linewidth=4, linestyle='--')
        line2, = ax.plot([], [], color='#FFD700', linewidth=2, label='Predicted Future Close Price')
        ax.set_xlim(day_new_slice[0], day_pred[-1])
        ax.set_ylim(min(true_data.min(), pred_data.min()) * 0.95, max(true_data.max(), pred_data.max()) * 1.05)
        ax.set_title("📈 Stock Price Forecast", fontsize=16)
        ax.legend(facecolor='#1f1f2e', edgecolor='#888', labelcolor='white')
        ax.grid(True, alpha=0.3, color='#888')

        # Animate prediction data only
        plot_placeholder.pyplot(fig)
        total_frames = len(day_pred)
        delay = 0.001 / max(total_frames, 1)

        for frame in range(1, total_frames + 1):
            line2_glow.set_data(day_pred[:frame], pred_data[:frame])
            line2.set_data(day_pred[:frame], pred_data[:frame])
            plot_placeholder.pyplot(fig)
            time.sleep(delay)

        # Show table of predictions
        forecast_df = pd.DataFrame({
            "Day": day_pred,
            "Predicted_Close": predicted_future.flatten()
        })
        # st.subheader("Future Predictions")
        # st.dataframe(forecast_df)













        # Download option
        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Future Predictions CSV", csv, "future_predictions.csv", "text/csv")

        # Determine a date-like column for the chart and filtering
        st.markdown("---")
        date_col = next((c for c in data.columns if 'date' in c.lower()), None)
        if date_col is not None:
            data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
            data = data.dropna(subset=[date_col])
            data['Year'] = data[date_col].dt.year
            year_min = int(data['Year'].min())
            year_max = int(data['Year'].max())
            year_range = st.slider(
                "Select years for analysis:",
                min_value=year_min,
                max_value=year_max,
                value=(year_min, year_max),
                step=1
            )
            analysis_data = data[(data['Year'] >= year_range[0]) & (data['Year'] <= year_range[1])].copy()
        else:
            st.info("No date column found in the uploaded data; analysis will use all rows.")
            analysis_data = data.copy()

        # ==============================
        # 📊 KPI CALCULATIONS
        # ==============================
        st.markdown("---")
        analysis_data[close_col] = pd.to_numeric(analysis_data[close_col], errors='coerce')
        analysis_data = analysis_data.dropna(subset=[close_col])

        latest_close = analysis_data[close_col].iloc[-1]
        prev_close = analysis_data[close_col].iloc[-2]
        pct_change = ((latest_close - prev_close) / prev_close) * 100
        highest_price = analysis_data[close_col].max()
        lowest_price = analysis_data[close_col].min()

        
        st.markdown(
            "<h3 style='text-align: center;'>📊 Uploaded Data Analysis </h3>",
            unsafe_allow_html=True
)
        st.markdown(f"**Year range:** {year_range[0]} - {year_range[1] if date_col is not None else 'all available years'}")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Latest Close Price", f"${latest_close:.2f}")
        col2.metric("Daily Change (%)", f"{pct_change:.2f}%")
        col3.metric("Highest Price", f"${highest_price:.2f}")
        col4.metric("Lowest Price", f"${lowest_price:.2f}")

        # ==============================
        # 📉 VOLATILITY CALCULATION
        # ==============================
        st.markdown("---")

        analysis_data['Daily Return'] = analysis_data[close_col].pct_change()
        analysis_data['Volatility'] = analysis_data['Daily Return'].rolling(20).std()

        if date_col is None:
            data_plot = analysis_data.reset_index().rename(columns={'index': 'DateIndex'})
            x_col = 'DateIndex'
        else:
            data_plot = analysis_data.copy()
            x_col = date_col
 
        st.markdown(
            "<h3 style='text-align: center;'>📉 Rolling Volatility</h3>",
            unsafe_allow_html=True
)
        fig_vol = px.line(
            data_plot,
            x=x_col,
            y='Volatility',
            title=" Rolling Volatility"
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        # ==============================
        # 📈 MOVING AVERAGES
        # ==============================
        st.markdown("---")

        analysis_data['MA20'] = analysis_data[close_col].rolling(20).mean()
        analysis_data['MA50'] = analysis_data[close_col].rolling(50).mean()

        if date_col is None:
            ma_plot = analysis_data.reset_index().rename(columns={'index': 'DateIndex'})
            x_col_ma = 'DateIndex'
        else:
            ma_plot = analysis_data.copy()
            x_col_ma = date_col

        st.markdown(
            "<h3 style='text-align: center;'>📈 Close Price with MA20 and MA50</h3>",
            unsafe_allow_html=True
)
        fig_ma = px.line(
            ma_plot,
            x=x_col_ma,
            y=[close_col, 'MA20', 'MA50'],
            title="Close Price, MA20 and MA50",
            labels={
                close_col: 'Close Price',
                'MA20': '20-Day MA',
                'MA50': '50-Day MA',
                x_col_ma: 'Date'
            }
        )
        st.plotly_chart(fig_ma, use_container_width=True)

