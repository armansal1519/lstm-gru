# 🚀 DRL-LSTM Hybrid Trading System

## Overview

This project implements a sophisticated hybrid trading system that combines **Deep Reinforcement Learning (DRL)** agents with **LSTM-GRU** neural networks, orchestrated by a **Reptile-based meta-controller** for optimal agent selection. The system is designed for multi-stock portfolio management on the DOW30 index with advanced risk management using **Conditional Value at Risk (CVaR)**.

## 🏗️ Architecture

### System Components

```mermaid
graph TB
    A[DOW30 Data Collection] --> B[Technical Indicators]
    B --> C[Multi-Stock LSTM-GRU]
    B --> D[DRL Agents]
    D --> E[SAC Agent]
    D --> F[TD3 Agent]
    D --> G[PPO Agent]
    C --> H[Reptile Meta-Controller]
    E --> H
    F --> H
    G --> H
    H --> I[Portfolio Actions]
    I --> J[Performance Evaluation]
```

### 1. **Data Preparation**
- **DOW30 Historical Data**: 5-year period (2020-2025)
- **Features**: OHLCV + 42 technical indicators
- **3D Tensor**: `(trading_days × stocks × features)`
- **Technical Indicators**: Same as LSTM-GRU model (SMA, EMA, RSI, MACD, etc.)

### 2. **LSTM-GRU Multi-Stock Predictor**
- **Architecture**: Input → GRU → LSTM → Attention → Dense → Output
- **Multi-Stock Processing**: Simultaneous prediction for all DOW30 stocks
- **Stock Embeddings**: Learnable representations for each stock
- **Attention Mechanism**: Captures inter-stock relationships

### 3. **DRL Agents**
- **SAC (Soft Actor-Critic)**: Entropy regularization for exploration
- **TD3 (Twin Delayed DDPG)**: Reduces overestimation bias
- **PPO (Proximal Policy Optimization)**: Stable policy updates
- **Environment**: Custom trading environment with transaction costs

### 4. **Reptile Meta-Controller**
- **Agent Selection**: Dynamically chooses best DRL agent
- **CVaR Optimization**: Risk-adjusted decision making
- **Meta-Learning**: Adapts to different market regimes
- **Input**: LSTM predictions + market state + agent actions

### 5. **Evaluation Metrics**
- **Return Metrics**: Cumulative return, annualized return
- **Risk Metrics**: Sharpe ratio, Sortino ratio, Maximum drawdown
- **Advanced Risk**: CVaR (5%), VaR, Expected shortfall
- **Benchmark Comparison**: Alpha, beta, information ratio

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd drl-lstm-hybrid
```

2. **Create virtual environment:**
```bash
python -m venv drl_lstm_env
source drl_lstm_env/bin/activate  # Linux/Mac
# or
.\drl_lstm_env\Scripts\activate  # Windows
```

3. **Install dependencies:**
```bash
pip install -r requirements_drl_lstm.txt
```

### Usage

**Complete System Training:**
```bash
python drl_lstm_hybrid_system.py
```

**Individual Components:**
```bash
# Test data collection
python drl_data_collection.py

# Test DRL agents
python drl_agents.py

# Test LSTM model
python multi_stock_lstm_gru.py

# Test meta-controller
python reptile_meta_controller.py

# Test evaluation metrics
python evaluation_metrics.py
```

## 📁 Project Structure

```
drl-lstm-hybrid/
├── drl_data_collection.py          # DOW30 data collection with indicators
├── drl_agents.py                    # SAC, TD3, PPO agents
├── multi_stock_lstm_gru.py          # Multi-stock LSTM-GRU model
├── reptile_meta_controller.py       # Reptile-based meta-controller
├── evaluation_metrics.py            # Comprehensive evaluation metrics
├── drl_lstm_hybrid_system.py        # Main integrated system
├── requirements_drl_lstm.txt        # Dependencies
├── requirements.txt                 # Original LSTM-GRU requirements
├── lstm_gru_model_pytorch.py        # Single-stock LSTM-GRU
├── main_pytorch.py                  # Single-stock main script
├── data_collection.py               # Single-stock data collection
├── utils.py                         # Utility functions
├── test_pytorch.py                  # PyTorch tests
└── README_DRL_LSTM.md              # This file
```

## 🔧 Configuration

### System Configuration
```python
config = {
    'data': {
        'start_date': '2020-01-01',
        'end_date': '2024-12-31',
        'sequence_length': 30,
        'train_ratio': 0.7,
        'val_ratio': 0.2
    },
    'lstm': {
        'gru_units': 128,
        'lstm_units': 128,
        'dropout_rate': 0.2,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 64,
        'patience': 15
    },
    'drl': {
        'initial_balance': 100000,
        'transaction_cost': 0.001,
        'timesteps_per_agent': 50000
    },
    'meta_controller': {
        'learning_rate': 0.001,
        'meta_lr': 0.01,
        'exploration_rate': 0.1,
        'use_cvar': True
    }
}
```

## 🎯 Key Features

### ✅ **Advanced Multi-Agent DRL**
- Three state-of-the-art DRL algorithms
- Independent training for each agent
- Custom trading environment with realistic constraints

### ✅ **Multi-Stock LSTM-GRU**
- Simultaneous processing of 30 stocks
- Stock-specific embeddings
- Inter-stock attention mechanism
- Superior to individual stock models

### ✅ **Reptile Meta-Learning**
- Dynamic agent selection
- Adaptation to market regimes
- CVaR-optimized decision making
- Fast adaptation to new tasks

### ✅ **Comprehensive Risk Management**
- CVaR (Conditional Value at Risk)
- Maximum drawdown control
- Sharpe ratio optimization
- Transaction cost consideration

### ✅ **Professional Evaluation**
- 15+ performance metrics
- Statistical significance testing
- Benchmark comparison
- Visualization and reporting



## 🔬 Technical Innovation

### **1. Hybrid Architecture**
- First system to combine multi-stock LSTM with multiple DRL agents
- Meta-learning for dynamic strategy selection

### **2. Risk-Adjusted Optimization**
- CVaR-based agent selection
- Real-time risk assessment
- Downside protection mechanisms

### **3. Multi-Stock Processing**
- Captures market-wide patterns
- Inter-stock correlation modeling
- Portfolio-level optimization

### **4. Reptile Meta-Learning**
- Fast adaptation to regime changes
- Transfer learning across market conditions
- Efficient few-shot learning

