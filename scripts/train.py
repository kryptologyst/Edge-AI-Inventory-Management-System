#!/usr/bin/env python3
"""
Training Script for Edge AI Inventory Management System

This script trains the inventory prediction model with various compression
techniques and exports models for edge deployment.

Author: Edge AI & IoT Project
License: MIT
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.inventory_predictor import InventoryDataGenerator, InventoryPredictor
from models.compression import ModelCompressor, EdgeRuntimeManager
from utils.evaluation import ModelEvaluator, EdgeBenchmarkSuite

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_models(
    n_samples: int = 1000,
    test_size: float = 0.2,
    epochs: int = 50,
    batch_size: int = 32,
    output_dir: str = "assets"
) -> Dict[str, Any]:
    """
    Train multiple model variants for edge deployment.
    
    Args:
        n_samples: Number of training samples
        test_size: Test set proportion
        epochs: Number of training epochs
        batch_size: Training batch size
        output_dir: Output directory for models
        
    Returns:
        Dictionary with trained models and results
    """
    logger.info("Starting model training pipeline")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate data
    logger.info("Generating synthetic inventory data")
    data_gen = InventoryDataGenerator(seed=42)
    X, y = data_gen.generate_inventory_data(n_samples=n_samples)
    
    # Initialize models
    models = {}
    scalers = {}
    results = {}
    
    # Original model
    logger.info("Training original model")
    original_model = InventoryPredictor()
    X_train, X_test, y_train, y_test = original_model.prepare_data(X, y, test_size=test_size)
    
    # Train original model
    history = original_model.train(
        X_train, y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        verbose=1
    )
    
    # Evaluate original model
    metrics = original_model.evaluate(X_test, y_test)
    logger.info(f"Original model accuracy: {metrics['accuracy']:.4f}")
    
    # Save original model
    original_model.save_model(f"{output_dir}/original_model")
    models['original'] = original_model.model
    scalers['original'] = original_model.scaler
    results['original'] = metrics
    
    # Model compression
    logger.info("Starting model compression")
    compressor = ModelCompressor(original_model.model, "inventory_predictor")
    
    # Quantization-aware training
    logger.info("Training quantization-aware model")
    qat_model = compressor.quantize_aware_training(
        X_train, y_train, X_test, y_test, epochs=epochs//2
    )
    
    # Evaluate QAT model
    qat_predictor = InventoryPredictor()
    qat_predictor.model = qat_model
    qat_predictor.scaler = original_model.scaler
    qat_metrics = qat_predictor.evaluate(X_test, y_test)
    logger.info(f"QAT model accuracy: {qat_metrics['accuracy']:.4f}")
    
    models['qat'] = qat_model
    scalers['qat'] = original_model.scaler
    results['qat'] = qat_metrics
    
    # Pruning
    logger.info("Training pruned model")
    pruned_model = compressor.prune_model(
        X_train, y_train, X_test, y_test
    )
    
    # Evaluate pruned model
    pruned_predictor = InventoryPredictor()
    pruned_predictor.model = pruned_model
    pruned_predictor.scaler = original_model.scaler
    pruned_metrics = pruned_predictor.evaluate(X_test, y_test)
    logger.info(f"Pruned model accuracy: {pruned_metrics['accuracy']:.4f}")
    
    models['pruned'] = pruned_model
    scalers['pruned'] = original_model.scaler
    results['pruned'] = pruned_metrics
    
    # Knowledge distillation
    logger.info("Training distilled student model")
    student_model = compressor.distill_model(
        X_train, y_train, X_test, y_test
    )
    
    # Evaluate student model
    student_predictor = InventoryPredictor()
    student_predictor.model = student_model
    student_predictor.scaler = original_model.scaler
    student_metrics = student_predictor.evaluate(X_test, y_test)
    logger.info(f"Student model accuracy: {student_metrics['accuracy']:.4f}")
    
    models['student'] = student_model
    scalers['student'] = original_model.scaler
    results['student'] = student_metrics
    
    # Export compressed models
    logger.info("Exporting compressed models")
    
    # Post-training quantization
    representative_data = X_train[:100]
    tflite_model = compressor.quantize_post_training(
        representative_data, optimization="default"
    )
    
    # ONNX export
    try:
        onnx_path = compressor.export_to_onnx(f"{output_dir}/inventory_model.onnx")
        logger.info(f"ONNX model exported to {onnx_path}")
    except Exception as e:
        logger.warning(f"ONNX export failed: {e}")
    
    # Benchmark all models
    logger.info("Running comprehensive benchmark")
    benchmark_suite = EdgeBenchmarkSuite()
    benchmark_results = benchmark_suite.run_full_benchmark(
        models, (X_test, y_test), scalers
    )
    
    # Create leaderboard
    leaderboard = benchmark_suite.create_leaderboard(f"{output_dir}/leaderboard.csv")
    benchmark_suite.print_leaderboard()
    
    # Save results
    results_summary = {
        'models': {name: model.count_params() for name, model in models.items()},
        'accuracy_results': results,
        'benchmark_results': benchmark_results,
        'leaderboard': leaderboard.to_dict('records')
    }
    
    # Save to JSON
    import json
    with open(f"{output_dir}/training_results.json", 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    logger.info("Training pipeline completed successfully")
    return results_summary


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Edge AI Inventory Management Models")
    parser.add_argument("--samples", type=int, default=1000, help="Number of training samples")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--output-dir", type=str, default="assets", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set proportion")
    
    args = parser.parse_args()
    
    try:
        results = train_models(
            n_samples=args.samples,
            test_size=args.test_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            output_dir=args.output_dir
        )
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"Models saved to: {args.output_dir}")
        print(f"Leaderboard saved to: {args.output_dir}/leaderboard.csv")
        print(f"Results saved to: {args.output_dir}/training_results.json")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
