"""
Comprehensive Evaluation and Metrics for Edge AI Models

This module implements evaluation metrics for both model accuracy and edge
performance, including latency, throughput, memory usage, and energy consumption.

Author: Edge AI & IoT Project
License: MIT
"""

import logging
import time
import psutil
import threading
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)

logger = logging.getLogger(__name__)


@dataclass
class ModelMetrics:
    """Container for model accuracy metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc: float
    specificity: float
    sensitivity: float
    false_positive_rate: float
    false_negative_rate: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EdgePerformanceMetrics:
    """Container for edge performance metrics."""
    inference_time_ms: float
    throughput_fps: float
    memory_usage_mb: float
    cpu_usage_percent: float
    model_size_mb: float
    energy_consumption_j: Optional[float] = None
    thermal_temp_c: Optional[float] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class RobustnessMetrics:
    """Container for model robustness metrics."""
    noise_tolerance: float
    quantization_error: float
    compression_ratio: float
    accuracy_drop: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


class ModelEvaluator:
    """Comprehensive model evaluation for accuracy and edge performance."""
    
    def __init__(self, model_name: str = "inventory_predictor"):
        """
        Initialize the model evaluator.
        
        Args:
            model_name: Name of the model being evaluated
        """
        self.model_name = model_name
        self.results: Dict[str, Any] = {}
        
    def evaluate_accuracy(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> ModelMetrics:
        """
        Evaluate model accuracy metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities (optional)
            
        Returns:
            Model accuracy metrics
        """
        logger.info("Evaluating model accuracy metrics")
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # AUC if probabilities available
        auc = 0.0
        if y_pred_proba is not None:
            try:
                auc = roc_auc_score(y_true, y_pred_proba)
            except ValueError:
                logger.warning("Could not calculate AUC - only one class present")
        
        metrics = ModelMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            auc=auc,
            specificity=specificity,
            sensitivity=sensitivity,
            false_positive_rate=fpr,
            false_negative_rate=fnr
        )
        
        self.results['accuracy_metrics'] = metrics.to_dict()
        return metrics
    
    def evaluate_edge_performance(
        self, 
        model, 
        test_data: np.ndarray,
        num_iterations: int = 100,
        warmup_iterations: int = 10
    ) -> EdgePerformanceMetrics:
        """
        Evaluate edge performance metrics.
        
        Args:
            model: Model to evaluate
            test_data: Test data for inference
            num_iterations: Number of inference iterations
            warmup_iterations: Number of warmup iterations
            
        Returns:
            Edge performance metrics
        """
        logger.info("Evaluating edge performance metrics")
        
        # Get initial system state
        initial_memory = psutil.virtual_memory().used / (1024 * 1024)  # MB
        initial_cpu = psutil.cpu_percent()
        
        # Warmup
        for _ in range(warmup_iterations):
            _ = model.predict(test_data[:1], verbose=0)
        
        # Measure inference times
        inference_times = []
        memory_usage = []
        cpu_usage = []
        
        for i in range(num_iterations):
            # Measure inference time
            start_time = time.time()
            _ = model.predict(test_data[i:i+1], verbose=0)
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            inference_times.append(inference_time)
            
            # Measure resource usage
            memory_usage.append(psutil.virtual_memory().used / (1024 * 1024))
            cpu_usage.append(psutil.cpu_percent())
        
        # Calculate metrics
        mean_inference_time = np.mean(inference_times)
        throughput = 1000 / mean_inference_time  # FPS
        peak_memory = max(memory_usage) - initial_memory
        avg_cpu = np.mean(cpu_usage)
        
        # Model size (approximate)
        model_size = 0
        if hasattr(model, 'count_params'):
            model_size = model.count_params() * 4 / (1024 * 1024)  # 4 bytes per float32
        
        metrics = EdgePerformanceMetrics(
            inference_time_ms=mean_inference_time,
            throughput_fps=throughput,
            memory_usage_mb=peak_memory,
            cpu_usage_percent=avg_cpu,
            model_size_mb=model_size
        )
        
        self.results['edge_performance'] = metrics.to_dict()
        return metrics
    
    def evaluate_robustness(
        self, 
        model, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        noise_levels: List[float] = [0.01, 0.05, 0.1, 0.2]
    ) -> RobustnessMetrics:
        """
        Evaluate model robustness to noise and quantization.
        
        Args:
            model: Model to evaluate
            X_test: Test features
            y_test: Test labels
            noise_levels: List of noise levels to test
            
        Returns:
            Robustness metrics
        """
        logger.info("Evaluating model robustness")
        
        # Baseline accuracy
        baseline_pred = model.predict(X_test, verbose=0)
        baseline_acc = accuracy_score(y_test, (baseline_pred > 0.5).astype(int))
        
        # Test noise tolerance
        noise_accuracies = []
        for noise_level in noise_levels:
            X_noisy = X_test + np.random.normal(0, noise_level, X_test.shape)
            noisy_pred = model.predict(X_noisy, verbose=0)
            noisy_acc = accuracy_score(y_test, (noisy_pred > 0.5).astype(int))
            noise_accuracies.append(noisy_acc)
        
        # Calculate noise tolerance (accuracy retention at highest noise)
        noise_tolerance = noise_accuracies[-1] / baseline_acc if baseline_acc > 0 else 0
        
        # Quantization error (simulate with reduced precision)
        X_quantized = np.round(X_test * 100) / 100  # Simulate 2 decimal places
        quant_pred = model.predict(X_quantized, verbose=0)
        quant_acc = accuracy_score(y_test, (quant_pred > 0.5).astype(int))
        quantization_error = abs(baseline_acc - quant_acc)
        
        # Compression ratio (placeholder - would be calculated with actual compression)
        compression_ratio = 0.5  # Assume 50% compression
        
        # Overall accuracy drop
        accuracy_drop = baseline_acc - min(noise_accuracies)
        
        metrics = RobustnessMetrics(
            noise_tolerance=noise_tolerance,
            quantization_error=quantization_error,
            compression_ratio=compression_ratio,
            accuracy_drop=accuracy_drop
        )
        
        self.results['robustness'] = metrics.to_dict()
        return metrics
    
    def create_confusion_matrix_plot(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Create and save confusion matrix plot.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Stock OK', 'Out of Stock Soon'],
                   yticklabels=['Stock OK', 'Out of Stock Soon'])
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def create_roc_curve_plot(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Create and save ROC curve plot.
        
        Args:
            y_true: True labels
            y_pred_proba: Prediction probabilities
            save_path: Path to save the plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def create_performance_comparison_plot(
        self, 
        models_data: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None
    ) -> None:
        """
        Create performance comparison plot for multiple models.
        
        Args:
            models_data: Dictionary with model names and their metrics
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Extract data
        model_names = list(models_data.keys())
        accuracies = [models_data[name]['accuracy'] for name in model_names]
        inference_times = [models_data[name]['inference_time_ms'] for name in model_names]
        model_sizes = [models_data[name]['model_size_mb'] for name in model_names]
        throughputs = [models_data[name]['throughput_fps'] for name in model_names]
        
        # Accuracy vs Model Size
        axes[0, 0].scatter(model_sizes, accuracies, s=100, alpha=0.7)
        axes[0, 0].set_xlabel('Model Size (MB)')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Accuracy vs Model Size')
        for i, name in enumerate(model_names):
            axes[0, 0].annotate(name, (model_sizes[i], accuracies[i]))
        
        # Inference Time vs Throughput
        axes[0, 1].scatter(inference_times, throughputs, s=100, alpha=0.7)
        axes[0, 1].set_xlabel('Inference Time (ms)')
        axes[0, 1].set_ylabel('Throughput (FPS)')
        axes[0, 1].set_title('Inference Time vs Throughput')
        for i, name in enumerate(model_names):
            axes[0, 1].annotate(name, (inference_times[i], throughputs[i]))
        
        # Accuracy vs Inference Time
        axes[1, 0].scatter(inference_times, accuracies, s=100, alpha=0.7)
        axes[1, 0].set_xlabel('Inference Time (ms)')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Accuracy vs Inference Time')
        for i, name in enumerate(model_names):
            axes[1, 0].annotate(name, (inference_times[i], accuracies[i]))
        
        # Model Size vs Throughput
        axes[1, 1].scatter(model_sizes, throughputs, s=100, alpha=0.7)
        axes[1, 1].set_xlabel('Model Size (MB)')
        axes[1, 1].set_ylabel('Throughput (FPS)')
        axes[1, 1].set_title('Model Size vs Throughput')
        for i, name in enumerate(model_names):
            axes[1, 1].annotate(name, (model_sizes[i], throughputs[i]))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance comparison plot saved to {save_path}")
        
        plt.show()
    
    def generate_evaluation_report(
        self, 
        output_path: str = "assets/evaluation_report.json"
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            output_path: Path to save the report
            
        Returns:
            Evaluation report dictionary
        """
        report = {
            'model_name': self.model_name,
            'timestamp': datetime.now().isoformat(),
            'results': self.results
        }
        
        # Save report
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved to {output_path}")
        return report


class EdgeBenchmarkSuite:
    """Comprehensive benchmark suite for edge AI models."""
    
    def __init__(self):
        """Initialize the benchmark suite."""
        self.benchmark_results: Dict[str, Dict[str, Any]] = {}
    
    def run_full_benchmark(
        self, 
        models: Dict[str, Any],
        test_data: Tuple[np.ndarray, np.ndarray],
        scalers: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run full benchmark suite on multiple models.
        
        Args:
            models: Dictionary of model names and models
            test_data: Tuple of (X_test, y_test)
            scalers: Optional dictionary of scalers for each model
            
        Returns:
            Benchmark results
        """
        X_test, y_test = test_data
        
        logger.info(f"Running full benchmark on {len(models)} models")
        
        for model_name, model in models.items():
            logger.info(f"Benchmarking {model_name}")
            
            evaluator = ModelEvaluator(model_name)
            
            # Prepare test data
            if scalers and model_name in scalers:
                X_test_scaled = scalers[model_name].transform(X_test)
            else:
                X_test_scaled = X_test
            
            # Get predictions
            y_pred_proba = model.predict(X_test_scaled, verbose=0)
            y_pred = (y_pred_proba > 0.5).astype(int).flatten()
            
            # Evaluate accuracy
            accuracy_metrics = evaluator.evaluate_accuracy(y_test, y_pred, y_pred_proba.flatten())
            
            # Evaluate edge performance
            edge_metrics = evaluator.evaluate_edge_performance(model, X_test_scaled)
            
            # Evaluate robustness
            robustness_metrics = evaluator.evaluate_robustness(model, X_test_scaled, y_test)
            
            # Store results
            self.benchmark_results[model_name] = {
                'accuracy': accuracy_metrics.to_dict(),
                'edge_performance': edge_metrics.to_dict(),
                'robustness': robustness_metrics.to_dict()
            }
        
        return self.benchmark_results
    
    def create_leaderboard(
        self, 
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create a leaderboard comparing all models.
        
        Args:
            save_path: Path to save the leaderboard CSV
            
        Returns:
            Leaderboard DataFrame
        """
        leaderboard_data = []
        
        for model_name, results in self.benchmark_results.items():
            row = {
                'Model': model_name,
                'Accuracy': results['accuracy']['accuracy'],
                'F1-Score': results['accuracy']['f1_score'],
                'AUC': results['accuracy']['auc'],
                'Inference Time (ms)': results['edge_performance']['inference_time_ms'],
                'Throughput (FPS)': results['edge_performance']['throughput_fps'],
                'Model Size (MB)': results['edge_performance']['model_size_mb'],
                'Memory Usage (MB)': results['edge_performance']['memory_usage_mb'],
                'Noise Tolerance': results['robustness']['noise_tolerance'],
                'Quantization Error': results['robustness']['quantization_error']
            }
            leaderboard_data.append(row)
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        leaderboard_df = leaderboard_df.sort_values('Accuracy', ascending=False)
        
        if save_path:
            leaderboard_df.to_csv(save_path, index=False)
            logger.info(f"Leaderboard saved to {save_path}")
        
        return leaderboard_df
    
    def print_leaderboard(self) -> None:
        """Print the leaderboard to console."""
        leaderboard_df = self.create_leaderboard()
        
        print("\n" + "="*100)
        print("EDGE AI MODEL LEADERBOARD")
        print("="*100)
        print(leaderboard_df.to_string(index=False, float_format='%.4f'))
        print("="*100)


def main():
    """Demonstrate the evaluation and metrics module."""
    logger.info("Model evaluation and metrics module loaded successfully")


if __name__ == "__main__":
    main()
