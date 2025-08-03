# LSTM-GRU Hybrid Model for Stock Price Prediction

This repository implements a hybrid LSTM-GRU model for stock price prediction as described in the research paper. The model combines the strengths of both GRU (Gated Recurrent Unit) and LSTM (Long Short-Term Memory) networks to capture both short-term and long-term dependencies in financial time series data.

## 🎯 Overview

The hybrid model follows a sequential four-layer architecture:
1. **Input Layer**: Receives preprocessed features with 42 technical indicators
2. **GRU Layer**: Captures short and medium-term dependencies (128 units)
3. **LSTM Layer**: Captures long-term dependencies (128 units)
4. **Output Layer**: Dense layers for final stock price prediction

## 📊 Features

### Data Processing
- **42 Technical Indicators**: Comprehensive set of momentum, volatility, and trend indicators
- **Data Normalization**: Min-Max scaling for optimal model performance
- **Missing Data Handling**: Null data removal method
- **Dataset Splitting**: 70% training, 20% testing, 10% validation

### Model Architecture
- **Sequence Length**: 30 days (as per paper specifications)
- **Units**: 128 units in each recurrent layer
- **Dropout Rate**: 0.2 for regularization
- **Optimizer**: Adam with learning rate 0.001
- **Batch Size**: 64

### Evaluation Metrics
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)
- Root Mean Squared Error (RMSE)
- R-squared coefficient

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd lstm-gru-impl
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

**PyTorch Implementation (Recommended):**
```bash
# Test PyTorch implementation
python test_pytorch.py

# Run complete PyTorch pipeline
python main_pytorch.py
```

**TensorFlow Implementation:**
```bash
# Test TensorFlow implementation
python test_implementation.py

# Run complete TensorFlow pipeline
python main.py
```

This will:
1. Fetch historical stock data for AAPL
2. Calculate 42 technical indicators
3. Preprocess and normalize the data
4. Train the hybrid LSTM-GRU model
5. Evaluate the model performance
6. Generate visualizations
7. Save the trained model

## 📁 Project Structure

```
lstm-gru-impl/
├── data_collection.py           # Data fetching and preprocessing
├── lstm_gru_model.py            # TensorFlow model architecture
├── lstm_gru_model_pytorch.py    # PyTorch model architecture
├── main.py                      # TensorFlow main execution script
├── main_pytorch.py              # PyTorch main execution script
├── utils.py                     # Advanced analysis utilities
├── test_implementation.py       # TensorFlow test suite
├── test_pytorch.py              # PyTorch test suite
├── lstm_gru_analysis.ipynb      # Interactive Jupyter notebook
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## 🔧 Configuration

You can modify the following parameters in `main.py`:

```python
# Stock and data configuration
STOCK_SYMBOL = 'AAPL'           # Stock symbol to predict
START_DATE = '2020-01-01'       # Start date for data collection

# Model hyperparameters (as per paper)
SEQUENCE_LENGTH = 30            # Number of time steps
UNITS = 128                     # Units in each layer
DROPOUT_RATE = 0.2             # Dropout rate
LEARNING_RATE = 0.001          # Learning rate
BATCH_SIZE = 64                # Batch size
EPOCHS = 100                   # Maximum training epochs
PATIENCE = 15                  # Early stopping patience
```

## 📈 Model Architecture Details

### Layer Structure
```
Input Layer (42 features) 
    ↓
GRU Layer (128 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
LSTM Layer (128 units, return_sequences=False)
    ↓
Dropout (0.2)
    ↓
Flatten Layer
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dropout (0.2)
    ↓
Dense Layer (32 units, ReLU)
    ↓
Dropout (0.2)
    ↓
Output Layer (1 unit, Linear)
```

### Technical Indicators Included
- **Price-based**: SMA, EMA (5, 10, 20, 50 periods)
- **Momentum**: RSI, Stochastic, Williams %R, CCI
- **Volatility**: Bollinger Bands, ATR
- **Volume**: OBV, VWAP
- **Trend**: MACD, ADX, DI+/DI-
- **Custom**: Price patterns, moving average crossovers, support/resistance levels

## 🎯 Results

The model is evaluated using multiple metrics:
- **MSE**: Mean Squared Error for overall accuracy
- **MAE**: Mean Absolute Error for absolute deviation
- **MAPE**: Mean Absolute Percentage Error for relative accuracy
- **RMSE**: Root Mean Squared Error
- **R-squared**: Coefficient of determination

## 🔍 Feature Selection (Optional)

The implementation includes a `FeatureSelector` class that uses Random Forest for feature importance analysis. You can enable feature selection by uncommenting the relevant code in `main.py`:

```python
# Uncomment to use feature selection
feature_selector = FeatureSelector()
X_train_selected, selected_feature_names, feature_importance = feature_selector.select_features(
    dataset['X_train'], dataset['y_train'], dataset['feature_names']
)
```

## 📊 Visualization

The model generates several visualizations:
1. **Training History**: Loss and MAE curves over epochs
2. **Predictions**: Actual vs predicted stock prices
3. **Scatter Plot**: Correlation between actual and predicted values
4. **Feature Importance**: Top features by importance (if feature selection is used)

## 💾 Model Persistence

Trained models are automatically saved with timestamps:
```
lstm_gru_hybrid_AAPL_20231201_143022.h5
```

You can load a saved model:
```python
model = LSTMGRUHybridModel()
model.load_model('path_to_saved_model.h5')
```

## 🔬 Research Implementation

This implementation follows the paper specifications:

### Data Collection
- Uses historical stock data with OHLCV information
- Implements 42 technical indicators for feature engineering
- Applies Min-Max normalization as specified

### Model Architecture
- Sequential four-layer structure
- GRU layer for short/medium-term dependencies
- LSTM layer for long-term dependencies
- Dense layers for final prediction

### Training Configuration
- 30-day sequence length
- 128 units per layer
- 0.2 dropout rate
- Adam optimizer with 0.001 learning rate
- 64 batch size

### Evaluation
- MSE, MAE, MAPE metrics as mentioned in the paper
- 70/20/10 dataset split
- Comprehensive visualization and analysis

## 🤝 Contributing

Feel free to contribute to this project by:
1. Forking the repository
2. Creating a feature branch
3. Making your changes
4. Submitting a pull request

## 📄 License

This project is open source and available under the MIT License.

## 📚 References

This implementation is based on the research paper that describes the hybrid LSTM-GRU approach for stock price prediction. The model architecture and hyperparameters are implemented according to the paper specifications.

## ⚠️ Disclaimer

This implementation is for educational and research purposes. Stock price prediction is inherently difficult and past performance does not guarantee future results. Always do your own research and consider consulting with financial professionals before making investment decisions. 