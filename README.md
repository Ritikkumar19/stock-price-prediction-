# 📈 Stock Market Analysis & Price Prediction

A comprehensive Streamlit-based web application for analyzing historical stock market data and predicting future stock prices using deep learning models.

## 🎯 Features

- **Real-time Stock Data Analysis**: Load and analyze historical stock price data
- **Data Visualization**: Interactive charts and graphs using Plotly and Matplotlib
- **Machine Learning Predictions**: Trained LSTM/neural network models for price prediction
- **User-Friendly Dashboard**: Intuitive Streamlit interface with easy controls
- **Multiple Model Support**: Supports both `.h5` and `.keras` model formats
- **Data Scaling**: Automatic feature scaling using pickle-saved scalers

## 📁 Project Structure

```
stock-market-analysis/
│
├── streamlit.py                    # Main Streamlit application
├── requirements.txt                # Python dependencies
│
├── models/                         # Pre-trained ML models
│   ├── model.keras                # Trained neural network (Keras format)
│   ├── model.h5                   # Trained neural network (HDF5 format)
│   └── scaler.pkl                 # Feature scaler for data normalization
│
├── notebook/                       # Jupyter notebooks and additional apps
│   ├── notebook_1.ipynb           # Data analysis and model training notebook
│   ├── app.py                     # Alternative Python application
│   └── TK_GUI.py                  # Tkinter GUI version
│
├── templates/                      # HTML templates
│   └── index.html                 # HTML template files
│
├── SAMPLE data_set/               # Sample datasets
│   ├── GOOG.csv                   # Sample Google (GOOG) stock data
│   ├── MSFT_data.csv              # Sample Microsoft (MSFT) stock data
│   ├── SIR=F_data.csv             # Sample Sirius XM (SIR=F) stock data
│   └── USD_data.csv               # Sample USD/Currency data
│
└── .venv/                         # Virtual environment

```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd stock-market-analysis
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   
   On **Windows**:
   ```bash
   .venv\Scripts\activate
   ```
   
   On **macOS/Linux**:
   ```bash
   source .venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Usage

### Running the Streamlit App

```bash
streamlit run streamlit.py
```

The app will open in your default web browser at `http://localhost:8501`

### Features in the Dashboard

- **Upload CSV**: Upload your own stock market CSV files
- **Data Preview**: View data statistics and visualizations
- **Price Prediction**: Get predictions for future stock prices
- **Interactive Charts**: Explore data with interactive Plotly charts
- **Model Performance**: Analyze model accuracy and predictions

### Using the Jupyter Notebook

```bash
jupyter notebook notebook/notebook_1.ipynb
```

### Alternative GUI (Tkinter)

```bash
python notebook/TK_GUI.py
```

## 🤖 Machine Learning Model

- **Architecture**: Deep Neural Network (LSTM/Dense layers)
- **Framework**: TensorFlow/Keras
- **Input Features**: Historical stock price data (Open, High, Low, Close, Volume)
- **Output**: Predicted closing price
- **Preprocessing**: MinMaxScaler normalization

### Model Files

- `model.keras` - Primary model (Keras format, newer format)
- `model.h5` - Fallback model (HDF5 format)
- `scaler.pkl` - Fitted scaler for feature normalization

## 📋 Sample Data

The project includes multiple sample datasets in the `SAMPLE data_set/` folder for testing and demonstration:

- **GOOG.csv** - Google stock data
- **MSFT_data.csv** - Microsoft stock data
- **SIR=F_data.csv** - Sirius XM stock data
- **USD_data.csv** - USD/Currency data

**Expected CSV Format:**
```
Date,Open,High,Low,Close,Volume
2024-01-01,150.5,151.2,150.1,150.8,1000000
...
```

## 🔧 Configuration

The application automatically:
- Detects the "Close" column (case-insensitive)
- Loads the appropriate model format
- Scales input data using the saved scaler
- Generates predictions and visualizations

## 📦 Dependencies

Main packages (see `requirements.txt` for full list):
- `streamlit` - Web framework
- `tensorflow/keras` - Deep learning
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `matplotlib` - Static visualizations
- `plotly` - Interactive visualizations
- `scikit-learn` - Data preprocessing

## 💡 Tips for Best Results

1. **Data Quality**: Ensure your CSV has consistent date formatting and price columns
2. **Data Volume**: Use at least 1-2 years of historical data for better predictions
3. **Retraining**: Consider retraining the model with newer data periodically
4. **Disclaimer**: Stock predictions are estimates and not investment advice

## ⚠️ Disclaimer

This application is for educational and research purposes only. Stock market predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always conduct thorough research and consult with financial advisors before making investment decisions.

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📧 Contact

For questions or feedback, please open an issue on the GitHub repository.

🔗 LinkedIn: [https://www.linkedin.com/in/rahul-sahani-900aa1248](https://www.linkedin.com/in/rahul-sahani-900aa1248/)


## 🔮 Future Enhancements

- [ ] Add more technical indicators
- [ ] Implement ensemble models
- [ ] Add real-time data fetching
- [ ] Deploy to cloud platform (Streamlit Cloud, Heroku, etc.)
- [ ] Add model retraining pipeline
- [ ] Implement backtesting features
- [ ] Add sentiment analysis integration

---

**Happy analyzing and predicting!** 📈✨
