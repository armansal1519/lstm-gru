"""
Utility functions for the LSTM-GRU hybrid model implementation.
Includes helper functions for data analysis, visualization, and model comparison.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

def calculate_advanced_metrics(y_true, y_pred):
    """
    Calculate advanced evaluation metrics for time series prediction.
    
    Args:
        y_true (np.array): Actual values
        y_pred (np.array): Predicted values
        
    Returns:
        dict: Dictionary containing all metrics
    """
    # Basic metrics
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    
    # Directional accuracy
    direction_actual = np.diff(y_true) > 0
    direction_pred = np.diff(y_pred) > 0
    directional_accuracy = np.mean(direction_actual == direction_pred) * 100
    
    # Hit ratio (predictions within 1% of actual)
    hit_ratio = np.mean(np.abs((y_true - y_pred) / y_true) <= 0.01) * 100
    
    # Maximum drawdown
    cumulative_returns = (y_true - y_pred) / y_true
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = cumulative_returns - running_max
    max_drawdown = np.min(drawdown) * 100
    
    metrics = {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R_squared': r_squared,
        'Directional_Accuracy': directional_accuracy,
        'Hit_Ratio': hit_ratio,
        'Max_Drawdown': max_drawdown
    }
    
    return metrics

def plot_comprehensive_analysis(y_true, y_pred, dates=None, title="Stock Price Analysis"):
    """
    Create comprehensive visualization of predictions vs actual values.
    
    Args:
        y_true (np.array): Actual values
        y_pred (np.array): Predicted values
        dates (np.array): Date array for x-axis
        title (str): Plot title
    """
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=('Actual vs Predicted', 'Residuals', 'Scatter Plot', 
                       'Cumulative Returns', 'Directional Analysis', 'Error Distribution'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Actual vs Predicted
    x_axis = dates if dates is not None else np.arange(len(y_true))
    fig.add_trace(
        go.Scatter(x=x_axis, y=y_true, name='Actual', line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=x_axis, y=y_pred, name='Predicted', line=dict(color='red')),
        row=1, col=1
    )
    
    # Residuals
    residuals = y_true - y_pred
    fig.add_trace(
        go.Scatter(x=x_axis, y=residuals, name='Residuals', line=dict(color='green')),
        row=1, col=2
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=2)
    
    # Scatter plot
    fig.add_trace(
        go.Scatter(x=y_true, y=y_pred, mode='markers', name='Predictions',
                   marker=dict(color='purple', size=8)),
        row=2, col=1
    )
    # Perfect prediction line
    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    fig.add_trace(
        go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                   mode='lines', name='Perfect Prediction',
                   line=dict(color='red', dash='dash')),
        row=2, col=1
    )
    
    # Cumulative returns
    cumulative_returns = np.cumsum((y_true - y_pred) / y_true) * 100
    fig.add_trace(
        go.Scatter(x=x_axis, y=cumulative_returns, name='Cumulative Returns',
                   line=dict(color='orange')),
        row=2, col=2
    )
    
    # Directional analysis
    direction_actual = np.diff(y_true) > 0
    direction_pred = np.diff(y_pred) > 0
    correct_directions = (direction_actual == direction_pred).astype(int)
    cumulative_accuracy = np.cumsum(correct_directions) / np.arange(1, len(correct_directions) + 1) * 100
    fig.add_trace(
        go.Scatter(x=x_axis[1:], y=cumulative_accuracy, name='Directional Accuracy',
                   line=dict(color='brown')),
        row=3, col=1
    )
    
    # Error distribution
    fig.add_trace(
        go.Histogram(x=residuals, name='Error Distribution', nbinsx=20),
        row=3, col=2
    )
    
    fig.update_layout(height=900, title_text=title, showlegend=True)
    fig.show()

def compare_models(model_results, model_names, metrics=['MSE', 'MAE', 'MAPE']):
    """
    Compare multiple models using specified metrics.
    
    Args:
        model_results (list): List of metric dictionaries for each model
        model_names (list): List of model names
        metrics (list): List of metrics to compare
    """
    comparison_df = pd.DataFrame(model_results, index=model_names)
    
    # Create comparison plots
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        if metric in comparison_df.columns:
            comparison_df[metric].plot(kind='bar', ax=axes[i], color='skyblue')
            axes[i].set_title(f'{metric} Comparison')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Print comparison table
    print("Model Comparison:")
    print(comparison_df[metrics].round(4))
    
    return comparison_df

def analyze_feature_importance(feature_importance, feature_names, top_n=20):
    """
    Analyze and visualize feature importance.
    
    Args:
        feature_importance (np.array): Feature importance scores
        feature_names (list): List of feature names
        top_n (int): Number of top features to display
    """
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=False)
    
    # Plot top features
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(top_n)
    
    sns.barplot(data=top_features, x='Importance', y='Feature')
    plt.title(f'Top {top_n} Feature Importance')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()
    
    # Print feature importance summary
    print(f"Top {top_n} Most Important Features:")
    for i, row in top_features.iterrows():
        print(f"{row['Feature']}: {row['Importance']:.4f}")
    
    return importance_df

def calculate_rolling_metrics(y_true, y_pred, window=30):
    """
    Calculate rolling metrics for time series analysis.
    
    Args:
        y_true (np.array): Actual values
        y_pred (np.array): Predicted values
        window (int): Rolling window size
        
    Returns:
        dict: Rolling metrics
    """
    residuals = y_true - y_pred
    
    # Rolling MSE
    rolling_mse = pd.Series(residuals**2).rolling(window=window).mean()
    
    # Rolling MAE
    rolling_mae = pd.Series(np.abs(residuals)).rolling(window=window).mean()
    
    # Rolling MAPE
    rolling_mape = pd.Series(np.abs(residuals/y_true)*100).rolling(window=window).mean()
    
    # Rolling directional accuracy
    direction_actual = np.diff(y_true) > 0
    direction_pred = np.diff(y_pred) > 0
    directional_accuracy = (direction_actual == direction_pred).astype(int)
    rolling_directional = pd.Series(directional_accuracy).rolling(window=window).mean() * 100
    
    rolling_metrics = {
        'Rolling_MSE': rolling_mse,
        'Rolling_MAE': rolling_mae,
        'Rolling_MAPE': rolling_mape,
        'Rolling_Directional_Accuracy': rolling_directional
    }
    
    return rolling_metrics

def plot_rolling_metrics(rolling_metrics, dates=None):
    """
    Plot rolling metrics over time.
    
    Args:
        rolling_metrics (dict): Dictionary of rolling metrics
        dates (np.array): Date array for x-axis
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    x_axis = dates if dates is not None else np.arange(len(rolling_metrics['Rolling_MSE']))
    
    # Rolling MSE
    axes[0, 0].plot(x_axis, rolling_metrics['Rolling_MSE'])
    axes[0, 0].set_title('Rolling MSE')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Rolling MAE
    axes[0, 1].plot(x_axis, rolling_metrics['Rolling_MAE'])
    axes[0, 1].set_title('Rolling MAE')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Rolling MAPE
    axes[1, 0].plot(x_axis, rolling_metrics['Rolling_MAPE'])
    axes[1, 0].set_title('Rolling MAPE')
    axes[1, 0].set_ylabel('MAPE (%)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Rolling Directional Accuracy
    axes[1, 1].plot(x_axis, rolling_metrics['Rolling_Directional_Accuracy'])
    axes[1, 1].set_title('Rolling Directional Accuracy')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def generate_prediction_report(y_true, y_pred, model_name="LSTM-GRU Hybrid"):
    """
    Generate a comprehensive prediction report.
    
    Args:
        y_true (np.array): Actual values
        y_pred (np.array): Predicted values
        model_name (str): Name of the model
        
    Returns:
        dict: Comprehensive report
    """
    # Calculate all metrics
    metrics = calculate_advanced_metrics(y_true, y_pred)
    
    # Calculate rolling metrics
    rolling_metrics = calculate_rolling_metrics(y_true, y_pred)
    
    # Generate report
    report = {
        'model_name': model_name,
        'metrics': metrics,
        'rolling_metrics': rolling_metrics,
        'data_points': len(y_true),
        'prediction_period': f"{len(y_true)} days",
        'summary': {
            'best_performance': min(metrics['MSE'], metrics['MAE']),
            'worst_performance': max(metrics['MSE'], metrics['MAE']),
            'overall_accuracy': 100 - metrics['MAPE'],
            'directional_accuracy': metrics['Directional_Accuracy']
        }
    }
    
    # Print report
    print(f"\n{'='*60}")
    print(f"PREDICTION REPORT: {model_name}")
    print(f"{'='*60}")
    print(f"Data Points: {report['data_points']}")
    print(f"Prediction Period: {report['prediction_period']}")
    print(f"\nPerformance Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    print(f"\nSummary:")
    print(f"  Overall Accuracy: {report['summary']['overall_accuracy']:.2f}%")
    print(f"  Directional Accuracy: {report['summary']['directional_accuracy']:.2f}%")
    print(f"  Hit Ratio: {metrics['Hit_Ratio']:.2f}%")
    print(f"  Maximum Drawdown: {metrics['Max_Drawdown']:.2f}%")
    print(f"{'='*60}")
    
    return report

def save_results_to_file(results, filename="prediction_results.txt"):
    """
    Save prediction results to a text file.
    
    Args:
        results (dict): Results dictionary
        filename (str): Output filename
    """
    with open(filename, 'w') as f:
        f.write("LSTM-GRU Hybrid Model Prediction Results\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Model: {results['model_name']}\n")
        f.write(f"Data Points: {results['data_points']}\n")
        f.write(f"Prediction Period: {results['prediction_period']}\n\n")
        
        f.write("Performance Metrics:\n")
        f.write("-"*20 + "\n")
        for metric, value in results['metrics'].items():
            f.write(f"{metric}: {value:.4f}\n")
        
        f.write("\nSummary:\n")
        f.write("-"*10 + "\n")
        for key, value in results['summary'].items():
            f.write(f"{key}: {value:.2f}\n")
    
    print(f"Results saved to {filename}")

if __name__ == "__main__":
    print("Utility functions for LSTM-GRU hybrid model")
    print("This module contains helper functions for:")
    print("- Advanced metrics calculation")
    print("- Comprehensive visualization")
    print("- Model comparison")
    print("- Feature importance analysis")
    print("- Rolling metrics analysis")
    print("- Report generation") 