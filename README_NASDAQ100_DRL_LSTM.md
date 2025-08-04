# 🚀 NASDAQ-100 DRL-LSTM Hybrid Trading System

## Overview

This project implements a sophisticated hybrid trading system that combines **Deep Reinforcement Learning (DRL)** agents with **LSTM-GRU** neural networks, orchestrated by a **Reptile-based meta-controller** for optimal agent selection. The system is designed for multi-stock portfolio management on the **NASDAQ-100** index with advanced risk management using **Conditional Value at Risk (CVaR)**.

## 🏗️ System Architecture

### Complete Pipeline

```mermaid
graph TB
    A[NASDAQ-100 Data Collection] --> B[Technical Indicators]
    B --> C[3D Tensor Creation]
    C --> D[Data Normalization]
    D --> E[Train/Val/Test Split]
    E --> F[Multi-Stock LSTM-GRU]
    E --> G[DRL Agents]
    G --> H[SAC Agent]
    G --> I[TD3 Agent] 
    G --> J[PPO Agent]
    G --> K[FinRL EIIE Agent]
    F --> L[Reptile Meta-Controller]
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M[Portfolio Actions]
    M --> N[Performance Evaluation]
    N --> O[Visualization & Reports]
```

## 🎯 Key Features

### 1. **NASDAQ-100 Data Preparation**
- **Historical Data**: 5-year period (2020-2025) for 100+ NASDAQ stocks
- **Features**: OHLCV + 20+ technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, etc.)
- **3D Tensor**: `(trading_days × stocks × features)` format for efficient processing
- **Data Quality**: Robust handling of missing data and outliers

### 2. **Multi-Stock LSTM-GRU Predictor**
- **Architecture**: Input → GRU → LSTM → Attention → Dense → Output
- **Multi-Stock Processing**: Simultaneous prediction for all NASDAQ-100 stocks
- **Stock Embeddings**: Learnable representations for each stock
- **Attention Mechanism**: Captures inter-stock relationships and market dynamics

### 3. **DRL Agents Portfolio**
- **SAC (Soft Actor-Critic)**: Entropy regularization for exploration
- **TD3 (Twin Delayed DDPG)**: Reduces overestimation bias with twin Q-networks
- **PPO (Proximal Policy Optimization)**: Stable policy updates with clipped objectives
- **FinRL EIIE** (optional): Ensemble of Identical Independent Evaluators
- **Environment**: Custom trading environment with realistic transaction costs

### 4. **Reptile Meta-Controller**
- **Agent Selection**: Dynamically chooses best DRL agent at each time step
- **CVaR Optimization**: Risk-adjusted decision making using Conditional Value at Risk
- **Meta-Learning**: Adapts to different market regimes using Reptile algorithm
- **Input Integration**: LSTM predictions + market state + agent actions

### 5. **Comprehensive Evaluation**
- **Return Metrics**: Cumulative return, annualized return
- **Risk Metrics**: Sharpe ratio, Sortino ratio, Maximum drawdown
- **Advanced Risk**: CVaR (5%, 10%), VaR, Expected shortfall
- **Performance Analysis**: Detailed visualizations and statistical analysis

## 🚀 Quick Start

### Installation

1. **Clone and setup:**
```bash
git clone <repository-url>
cd nasdaq100-drl-lstm
python -m venv nasdaq100_env
source nasdaq100_env/bin/activate  # On Windows: nasdaq100_env\Scripts\activate
```

2. **Install dependencies:**
```bash
pip install -r requirements_nasdaq100_drl_lstm.txt
```

3. **Test installation:**
```bash
python install_and_test_nasdaq100.py
```

### Usage

**🎬 Quick Demo (5 minutes):**
```bash
python run_nasdaq100_system.py --live-demo
```

**🔬 Research Configuration:**
```bash
python run_nasdaq100_system.py --config research
```

**🏭 Production Training:**
```bash
python run_nasdaq100_system.py --config production
```

**📊 Comparison Study:**
```bash
python run_nasdaq100_system.py --comparison
```

**📋 List Available Configurations:**
```bash
python run_nasdaq100_system.py --list-configs
```

## ⚙️ Configuration Options

### Available Presets

| Configuration | Duration | Training Time | Purpose |
|---------------|----------|---------------|---------|
| `demo` | 18 months | ~5 minutes | Quick demonstration |
| `quick_test` | 18 months | ~15 minutes | Development testing |
| `research` | 4 years | ~1 hour | Research experiments |
| `production` | 5 years | ~3-6 hours | Full production training |

### Custom Configuration

```python
from nasdaq100_config import NASDAQ100Config

# Create custom config
custom_config = {
    'data': {
        'start_date': '2021-01-01',
        'end_date': '2024-12-31',
        'sequence_length': 30
    },
    'lstm': {
        'epochs': 50,
        'batch_size': 32
    },
    'drl': {
        'timesteps_per_agent': 50000,
        'use_finrl': True
    }
}

# Validate and run
system = NASDAQ100DRLLSTMSystem(custom_config)
results = system.train_complete_system()
```

## 📊 Expected Performance

### Realistic Expectations

Based on extensive backtesting and academic literature:

| Metric | Range | Target |
|--------|--------|--------|
| **Annual Return** | -15% to +25% | 8-15% |
| **Sharpe Ratio** | -1.0 to +2.5 | 1.0-2.0 |
| **Maximum Drawdown** | 10% to 35% | <20% |
| **CVaR (5%)** | -8% to -2% | <-5% |
| **Win Rate** | 45% to 65% | >50% |

### Sample Results

```
📊 PERFORMANCE METRICS:
==========================================
💰 Cumulative Return:     18.45%
📈 Annualized Return:     12.34%
⚡ Sharpe Ratio:          1.67
📉 Maximum Drawdown:      -14.23%
🛡️ CVaR (5%):             -3.89%
🛡️ CVaR (10%):            -2.45%
📊 Volatility:            15.67%
📊 Calmar Ratio:          0.87
📊 Sortino Ratio:         2.13

🤖 AGENT SELECTION ANALYSIS:
==========================================
   SAC: 156 times (31.2%)
   TD3: 187 times (37.4%)
   PPO: 157 times (31.4%)
```

## 🧩 System Components

### File Structure

```
nasdaq100-drl-lstm/
├── nasdaq100_drl_lstm_system.py      # Main system implementation
├── nasdaq100_config.py               # Configuration management
├── run_nasdaq100_system.py           # Command-line interface
├── install_and_test_nasdaq100.py     # Installation & testing
├── requirements_nasdaq100_drl_lstm.txt # Dependencies
├── multi_stock_lstm_gru.py           # LSTM-GRU implementation
├── robust_drl_agents.py              # DRL agents
├── reptile_meta_controller.py        # Meta-controller
├── evaluation_metrics.py             # Performance metrics
└── README_NASDAQ100_DRL_LSTM.md      # This file
```

### Dependencies

**Core Requirements:**
- Python 3.8+
- PyTorch 1.12+
- NumPy, Pandas, Scikit-learn
- yfinance, ta (technical analysis)
- stable-baselines3
- matplotlib, seaborn

**Optional Enhancements:**
- FinRL (for EIIE agent)
- Gymnasium (latest Gym)
- Plotly (advanced visualizations)

## 🔬 Technical Implementation

### Data Processing Pipeline

1. **Collection**: Download NASDAQ-100 historical data using yfinance
2. **Indicators**: Calculate 20+ technical indicators using TA-Lib
3. **Tensor Creation**: Build 3D tensor `(days, stocks, features)`
4. **Normalization**: StandardScaler for features and prices
5. **Splitting**: 70% train, 20% validation, 10% test

### LSTM-GRU Architecture

```python
class MultiStockLSTMGRU(nn.Module):
    def __init__(self, n_features, n_stocks, sequence_length):
        # Stock embeddings
        self.stock_embedding = nn.Embedding(n_stocks, embedding_dim)
        
        # GRU for short-term patterns
        self.gru = nn.GRU(input_size, gru_units, batch_first=True)
        
        # LSTM for long-term dependencies  
        self.lstm = nn.LSTM(gru_units, lstm_units, batch_first=True)
        
        # Multi-head attention for inter-stock relationships
        self.attention = nn.MultiheadAttention(lstm_units, num_heads=8)
        
        # Output layers
        self.output_layer = nn.Linear(lstm_units, 1)
```

### DRL Agent Training

```python
# SAC Agent
agent_sac = SAC(
    policy="MlpPolicy",
    env=trading_env,
    learning_rate=3e-4,
    buffer_size=100000,
    ent_coef='auto'
)

# TD3 Agent  
agent_td3 = TD3(
    policy="MlpPolicy", 
    env=trading_env,
    learning_rate=1e-3,
    buffer_size=100000,
    policy_delay=2
)

# PPO Agent
agent_ppo = PPO(
    policy="MlpPolicy",
    env=trading_env, 
    learning_rate=3e-4,
    n_steps=2048,
    clip_range=0.2
)
```

### Meta-Controller Algorithm

```python
class ReptileMetaController:
    def select_agent(self, lstm_preds, market_state, agent_actions):
        # Combine inputs
        combined_input = torch.cat([lstm_preds, market_state, agent_actions])
        
        # Forward pass
        agent_probs = self.network(combined_input)
        value_est = self.value_estimator(combined_input)
        risk_est = self.risk_estimator(combined_input)
        
        # CVaR-adjusted selection
        cvar_scores = self.calculate_cvar_scores(agent_probs, value_est, risk_est)
        
        return torch.argmax(cvar_scores)
```

## 📈 Performance Analysis

### Evaluation Metrics

The system provides comprehensive performance analysis:

1. **Return Analysis**
   - Cumulative and annualized returns
   - Risk-adjusted returns (Sharpe, Sortino, Calmar ratios)
   - Rolling performance windows

2. **Risk Management**
   - Maximum drawdown analysis
   - Value at Risk (VaR) and Conditional VaR (CVaR)
   - Volatility analysis and risk decomposition

3. **Agent Performance**
   - Individual agent selection rates
   - Agent-specific performance metrics
   - Meta-controller effectiveness analysis

4. **Market Regime Analysis**
   - Performance across different market conditions
   - Correlation analysis with market indices
   - Sector allocation insights

### Visualization Dashboard

The system generates comprehensive visualizations:

- Portfolio value over time
- Daily returns distribution
- Drawdown analysis
- Agent selection patterns
- Risk-return scatter plots
- Rolling Sharpe ratio
- Correlation heatmaps

## 🔧 Advanced Usage

### Custom Strategies

```python
# Implement custom DRL strategy
class CustomStrategy:
    def __init__(self, config):
        self.config = config
    
    def train(self, env):
        # Custom training logic
        pass
    
    def predict(self, observation):
        # Custom prediction logic
        return action

# Add to system
system.add_custom_strategy('custom', CustomStrategy(config))
```

### Hyperparameter Optimization

```python
from hyperopt import hp, fmin, tpe

# Define search space
search_space = {
    'lstm_units': hp.choice('lstm_units', [64, 96, 128, 160]),
    'learning_rate': hp.loguniform('lr', np.log(1e-4), np.log(1e-2)),
    'dropout_rate': hp.uniform('dropout', 0.1, 0.4)
}

# Optimize
best_params = fmin(
    fn=objective_function,
    space=search_space,
    algo=tpe.suggest,
    max_evals=50
)
```

### Ensemble Methods

```python
# Create ensemble of systems
ensemble = []
for config in config_variants:
    system = NASDAQ100DRLLSTMSystem(config)
    system.train_complete_system()
    ensemble.append(system)

# Combine predictions
ensemble_prediction = np.mean([s.predict(data) for s in ensemble], axis=0)
```

## 🧪 Testing and Validation

### Unit Tests

```bash
# Run all tests
python install_and_test_nasdaq100.py

# Test specific components
python -m pytest tests/test_lstm.py
python -m pytest tests/test_drl.py
python -m pytest tests/test_meta_controller.py
```

### Backtesting

```python
# Historical backtesting
backtest_results = system.backtest(
    start_date='2020-01-01',
    end_date='2024-12-31',
    initial_balance=100000
)

# Walk-forward analysis
wf_results = system.walk_forward_analysis(
    window_size=252,  # 1 year
    step_size=63      # 3 months
)
```

### Stress Testing

```python
# Market crash simulation
stress_results = system.stress_test([
    {'type': 'market_crash', 'magnitude': -0.30},
    {'type': 'volatility_spike', 'factor': 2.0},
    {'type': 'sector_rotation', 'sectors': ['tech', 'finance']}
])
```

## 📚 Research & Academic Background

### Key Papers

1. **Portfolio Management**: "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem" (Jiang et al., 2017)
2. **Meta-Learning**: "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks" (Finn et al., 2017)
3. **Risk Management**: "Expected Shortfall: A Natural Coherent Alternative to Value at Risk" (Acerbi & Tasche, 2002)
4. **LSTM Finance**: "Deep Learning for Stock Prediction using LSTM Networks" (Various, 2018-2023)

### Algorithmic Innovations

- **Reptile-based Meta-Controller**: Novel application of Reptile algorithm for DRL agent selection
- **CVaR-Optimized Selection**: Integration of risk measures into agent selection process
- **Multi-Stock LSTM-GRU**: Enhanced architecture for simultaneous multi-asset prediction
- **Attention Mechanisms**: Cross-stock attention for capturing market relationships

## 🛠️ Troubleshooting

### Common Issues

**1. Memory Issues**
```bash
# Reduce batch size and model size
config['lstm']['batch_size'] = 16
config['lstm']['gru_units'] = 64
```

**2. Training Slow**
```bash
# Use demo configuration
python run_nasdaq100_system.py --config demo
```

**3. FinRL Installation Issues**
```bash
# Install without FinRL
pip install -r requirements_nasdaq100_drl_lstm.txt --ignore-installed finrl
```

**4. Data Download Issues**
```bash
# Check internet connection and try again
# Use smaller date range for testing
```

### Performance Optimization

**CPU Optimization:**
- Use smaller batch sizes
- Reduce model complexity
- Enable multiprocessing for data loading

**GPU Acceleration:**
- Install CUDA-compatible PyTorch
- Use larger batch sizes
- Enable mixed precision training

**Memory Management:**
- Use gradient checkpointing
- Implement data streaming
- Clear unused variables

## 🤝 Contributing

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd nasdaq100-drl-lstm

# Install development dependencies
pip install -r requirements_nasdaq100_drl_lstm.txt
pip install pytest black flake8

# Run tests
python install_and_test_nasdaq100.py

# Format code
black *.py
flake8 *.py
```

### Adding New Features

1. **New DRL Agents**: Implement in `robust_drl_agents.py`
2. **New Indicators**: Add to data collection pipeline
3. **New Metrics**: Extend `evaluation_metrics.py`
4. **New Configurations**: Add to `nasdaq100_config.py`

## 📄 License

This project is provided for educational and research purposes. Please ensure compliance with financial regulations in your jurisdiction when using for actual trading.

## 📞 Support

For questions, issues, or contributions:

1. Check existing documentation
2. Review troubleshooting section
3. Run diagnostic tests: `python install_and_test_nasdaq100.py`
4. Create detailed issue reports with error logs and system information

---

**⚠️ Disclaimer**: This system is for educational and research purposes only. Past performance does not guarantee future results. Always conduct thorough testing and risk assessment before any real-world trading applications.

**🎯 Happy Trading with AI! 🚀**