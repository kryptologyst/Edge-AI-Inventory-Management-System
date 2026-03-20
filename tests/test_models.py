"""
Unit Tests for Edge AI Inventory Management System

This module contains comprehensive unit tests for all components
of the inventory management system.

Author: Edge AI & IoT Project
License: MIT
"""

import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.inventory_predictor import InventoryDataGenerator, InventoryPredictor
from models.compression import ModelCompressor, EdgeRuntimeManager
from pipelines.streaming import InventoryEvent, InventoryDataBuffer, MQTTInventoryPublisher
from utils.evaluation import ModelEvaluator, EdgeBenchmarkSuite


class TestInventoryDataGenerator:
    """Test cases for inventory data generator."""
    
    def test_init(self):
        """Test data generator initialization."""
        gen = InventoryDataGenerator(seed=42)
        assert gen.seed == 42
    
    def test_generate_data(self):
        """Test data generation."""
        gen = InventoryDataGenerator(seed=42)
        X, y = gen.generate_inventory_data(n_samples=100)
        
        assert X.shape == (100, 4)
        assert y.shape == (100,)
        assert np.all(y >= 0) and np.all(y <= 1)
        assert np.all(X >= 0)  # All features should be non-negative
    
    def test_deterministic_generation(self):
        """Test that generation is deterministic with same seed."""
        gen1 = InventoryDataGenerator(seed=42)
        gen2 = InventoryDataGenerator(seed=42)
        
        X1, y1 = gen1.generate_inventory_data(n_samples=100)
        X2, y2 = gen2.generate_inventory_data(n_samples=100)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)


class TestInventoryPredictor:
    """Test cases for inventory predictor model."""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing."""
        gen = InventoryDataGenerator(seed=42)
        X, y = gen.generate_inventory_data(n_samples=100)
        return X, y
    
    def test_model_initialization(self):
        """Test model initialization."""
        predictor = InventoryPredictor()
        assert predictor.input_dim == 4
        assert predictor.model is None
        assert predictor.scaler is None
    
    def test_build_model(self):
        """Test model building."""
        predictor = InventoryPredictor()
        model = predictor.build_model()
        
        assert model is not None
        assert model.count_params() > 0
        assert predictor.model is not None
    
    def test_data_preparation(self, sample_data):
        """Test data preparation and splitting."""
        X, y = sample_data
        predictor = InventoryPredictor()
        
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        
        assert X_train.shape[0] + X_test.shape[0] == len(X)
        assert y_train.shape[0] + y_test.shape[0] == len(y)
        assert predictor.scaler is not None
    
    def test_model_training(self, sample_data):
        """Test model training."""
        X, y = sample_data
        predictor = InventoryPredictor()
        
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        history = predictor.train(X_train, y_train, epochs=5, verbose=0)
        
        assert predictor.model is not None
        assert predictor.training_history is not None
        assert len(history['loss']) == 5
    
    def test_model_evaluation(self, sample_data):
        """Test model evaluation."""
        X, y = sample_data
        predictor = InventoryPredictor()
        
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        predictor.train(X_train, y_train, epochs=5, verbose=0)
        
        metrics = predictor.evaluate(X_test, y_test)
        
        assert 'accuracy' in metrics
        assert 'f1_score' in metrics
        assert 'auc' in metrics
        assert 0 <= metrics['accuracy'] <= 1
    
    def test_model_prediction(self, sample_data):
        """Test model prediction."""
        X, y = sample_data
        predictor = InventoryPredictor()
        
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        predictor.train(X_train, y_train, epochs=5, verbose=0)
        
        predictions, probabilities = predictor.predict(X_test[:5])
        
        assert len(predictions) == 5
        assert len(probabilities) == 5
        assert np.all(predictions >= 0) and np.all(predictions <= 1)
        assert np.all(probabilities >= 0) and np.all(probabilities <= 1)


class TestModelCompressor:
    """Test cases for model compression."""
    
    @pytest.fixture
    def trained_model(self, sample_data):
        """Create a trained model for compression testing."""
        X, y = sample_data
        predictor = InventoryPredictor()
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        predictor.train(X_train, y_train, epochs=5, verbose=0)
        return predictor.model, predictor.scaler, X_test, y_test
    
    def test_compressor_initialization(self, trained_model):
        """Test compressor initialization."""
        model, _, _, _ = trained_model
        compressor = ModelCompressor(model, "test_model")
        
        assert compressor.model == model
        assert compressor.model_name == "test_model"
        assert compressor.compressed_models == {}
    
    def test_post_training_quantization(self, trained_model):
        """Test post-training quantization."""
        model, scaler, X_test, _ = trained_model
        compressor = ModelCompressor(model, "test_model")
        
        # Mock the TFLite conversion to avoid actual file operations
        with patch('tensorflow.lite.TFLiteConverter.from_keras_model') as mock_converter:
            mock_converter.return_value.convert.return_value = b"fake_tflite_model"
            
            tflite_model = compressor.quantize_post_training()
            
            assert tflite_model == b"fake_tflite_model"
            mock_converter.assert_called_once()
    
    def test_pruning(self, trained_model):
        """Test model pruning."""
        model, scaler, X_test, y_test = trained_model
        compressor = ModelCompressor(model, "test_model")
        
        X_train = X_test[:50]  # Use subset for testing
        y_train = y_test[:50]
        
        # Mock TensorFlow Model Optimization to avoid actual pruning
        with patch('tensorflow_model_optimization.sparsity.keras.prune_low_magnitude') as mock_prune:
            mock_pruned_model = Mock()
            mock_pruned_model.fit.return_value = Mock()
            mock_prune.return_value = mock_pruned_model
            
            pruned_model = compressor.prune_model(X_train, y_train)
            
            assert pruned_model == mock_pruned_model
            mock_prune.assert_called_once()
    
    def test_benchmark_models(self, trained_model):
        """Test model benchmarking."""
        model, scaler, X_test, _ = trained_model
        compressor = ModelCompressor(model, "test_model")
        
        # Add a compressed model
        compressor.compressed_models['test'] = model
        
        results = compressor.benchmark_models(X_test[:10])
        
        assert 'original' in results
        assert 'test' in results
        assert 'inference_time_ms' in results['original']
        assert 'model_size_mb' in results['original']


class TestInventoryEvent:
    """Test cases for inventory event data structure."""
    
    def test_event_creation(self):
        """Test inventory event creation."""
        from datetime import datetime, timezone
        
        event = InventoryEvent(
            timestamp=datetime.now(timezone.utc),
            product_id="PROD_001",
            location="Warehouse A",
            current_stock=100,
            daily_sales=25.5,
            days_since_restock=7,
            incoming_shipment=50
        )
        
        assert event.product_id == "PROD_001"
        assert event.location == "Warehouse A"
        assert event.current_stock == 100
        assert event.daily_sales == 25.5
    
    def test_event_serialization(self):
        """Test event serialization to/from dictionary."""
        from datetime import datetime, timezone
        
        event = InventoryEvent(
            timestamp=datetime.now(timezone.utc),
            product_id="PROD_001",
            location="Warehouse A",
            current_stock=100,
            daily_sales=25.5,
            days_since_restock=7,
            incoming_shipment=50
        )
        
        # Test to_dict
        event_dict = event.to_dict()
        assert isinstance(event_dict, dict)
        assert 'timestamp' in event_dict
        assert 'product_id' in event_dict
        
        # Test from_dict
        restored_event = InventoryEvent.from_dict(event_dict)
        assert restored_event.product_id == event.product_id
        assert restored_event.location == event.location


class TestInventoryDataBuffer:
    """Test cases for inventory data buffer."""
    
    def test_buffer_initialization(self):
        """Test buffer initialization."""
        buffer = InventoryDataBuffer(max_size=100)
        assert buffer.max_size == 100
        assert len(buffer.buffer) == 0
    
    def test_add_event(self):
        """Test adding events to buffer."""
        buffer = InventoryDataBuffer(max_size=5)
        
        from datetime import datetime, timezone
        event = InventoryEvent(
            timestamp=datetime.now(timezone.utc),
            product_id="PROD_001",
            location="Warehouse A",
            current_stock=100,
            daily_sales=25.5,
            days_since_restock=7,
            incoming_shipment=50
        )
        
        buffer.add_event(event)
        assert len(buffer.buffer) == 1
    
    def test_buffer_max_size(self):
        """Test buffer respects maximum size."""
        buffer = InventoryDataBuffer(max_size=3)
        
        from datetime import datetime, timezone
        for i in range(5):
            event = InventoryEvent(
                timestamp=datetime.now(timezone.utc),
                product_id=f"PROD_{i:03d}",
                location="Warehouse A",
                current_stock=100,
                daily_sales=25.5,
                days_since_restock=7,
                incoming_shipment=50
            )
            buffer.add_event(event)
        
        assert len(buffer.buffer) == 3  # Should not exceed max_size
    
    def test_get_recent_events(self):
        """Test getting recent events."""
        buffer = InventoryDataBuffer(max_size=10)
        
        from datetime import datetime, timezone
        events = []
        for i in range(5):
            event = InventoryEvent(
                timestamp=datetime.now(timezone.utc),
                product_id=f"PROD_{i:03d}",
                location="Warehouse A",
                current_stock=100,
                daily_sales=25.5,
                days_since_restock=7,
                incoming_shipment=50
            )
            buffer.add_event(event)
            events.append(event)
        
        recent = buffer.get_recent_events(3)
        assert len(recent) == 3
        assert recent[-1].product_id == "PROD_004"  # Most recent


class TestModelEvaluator:
    """Test cases for model evaluator."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = ModelEvaluator("test_model")
        assert evaluator.model_name == "test_model"
        assert evaluator.results == {}
    
    def test_accuracy_evaluation(self):
        """Test accuracy metrics evaluation."""
        evaluator = ModelEvaluator("test_model")
        
        # Create sample predictions
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0])
        y_pred_proba = np.array([0.1, 0.9, 0.7, 0.8, 0.3])
        
        metrics = evaluator.evaluate_accuracy(y_true, y_pred, y_pred_proba)
        
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'auc' in metrics
    
    def test_edge_performance_evaluation(self):
        """Test edge performance evaluation."""
        evaluator = ModelEvaluator("test_model")
        
        # Create a mock model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([[0.5], [0.7], [0.3]])
        mock_model.count_params.return_value = 1000
        
        test_data = np.random.randn(10, 4)
        
        # Mock psutil to avoid system calls
        with patch('psutil.virtual_memory') as mock_memory, \
             patch('psutil.cpu_percent') as mock_cpu:
            
            mock_memory.return_value.used = 1000000000  # 1GB
            mock_cpu.return_value = 50.0
            
            metrics = evaluator.evaluate_edge_performance(mock_model, test_data, num_iterations=5)
            
            assert 'inference_time_ms' in metrics
            assert 'throughput_fps' in metrics
            assert 'memory_usage_mb' in metrics
            assert 'cpu_usage_percent' in metrics
            assert 'model_size_mb' in metrics


class TestEdgeBenchmarkSuite:
    """Test cases for edge benchmark suite."""
    
    def test_benchmark_suite_initialization(self):
        """Test benchmark suite initialization."""
        suite = EdgeBenchmarkSuite()
        assert suite.benchmark_results == {}
    
    def test_full_benchmark(self):
        """Test full benchmark execution."""
        suite = EdgeBenchmarkSuite()
        
        # Create mock models
        mock_model1 = Mock()
        mock_model1.predict.return_value = np.array([[0.5], [0.7]])
        mock_model1.count_params.return_value = 1000
        
        mock_model2 = Mock()
        mock_model2.predict.return_value = np.array([[0.6], [0.8]])
        mock_model2.count_params.return_value = 500
        
        models = {
            'model1': mock_model1,
            'model2': mock_model2
        }
        
        # Create test data
        X_test = np.random.randn(10, 4)
        y_test = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
        
        # Mock scalers
        scalers = {
            'model1': Mock(),
            'model2': Mock()
        }
        scalers['model1'].transform.return_value = X_test
        scalers['model2'].transform.return_value = X_test
        
        results = suite.run_full_benchmark(models, (X_test, y_test), scalers)
        
        assert 'model1' in results
        assert 'model2' in results
        assert 'accuracy' in results['model1']
        assert 'edge_performance' in results['model1']
        assert 'robustness' in results['model1']
    
    def test_create_leaderboard(self):
        """Test leaderboard creation."""
        suite = EdgeBenchmarkSuite()
        
        # Add mock results
        suite.benchmark_results = {
            'model1': {
                'accuracy': {'accuracy': 0.9, 'f1_score': 0.85, 'auc': 0.88},
                'edge_performance': {
                    'inference_time_ms': 10.0,
                    'throughput_fps': 100.0,
                    'model_size_mb': 1.0,
                    'memory_usage_mb': 50.0
                },
                'robustness': {
                    'noise_tolerance': 0.8,
                    'quantization_error': 0.05
                }
            },
            'model2': {
                'accuracy': {'accuracy': 0.85, 'f1_score': 0.80, 'auc': 0.82},
                'edge_performance': {
                    'inference_time_ms': 5.0,
                    'throughput_fps': 200.0,
                    'model_size_mb': 0.5,
                    'memory_usage_mb': 25.0
                },
                'robustness': {
                    'noise_tolerance': 0.75,
                    'quantization_error': 0.08
                }
            }
        }
        
        leaderboard = suite.create_leaderboard()
        
        assert len(leaderboard) == 2
        assert 'Model' in leaderboard.columns
        assert 'Accuracy' in leaderboard.columns
        assert 'F1-Score' in leaderboard.columns
        assert leaderboard.iloc[0]['Accuracy'] >= leaderboard.iloc[1]['Accuracy']  # Sorted by accuracy


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_training(self):
        """Test complete training pipeline."""
        # Generate data
        gen = InventoryDataGenerator(seed=42)
        X, y = gen.generate_inventory_data(n_samples=100)
        
        # Train model
        predictor = InventoryPredictor()
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        predictor.train(X_train, y_train, epochs=5, verbose=0)
        
        # Evaluate model
        metrics = predictor.evaluate(X_test, y_test)
        
        # Make predictions
        predictions, probabilities = predictor.predict(X_test[:5])
        
        # Verify results
        assert metrics['accuracy'] > 0.5  # Should be better than random
        assert len(predictions) == 5
        assert len(probabilities) == 5
    
    def test_compression_pipeline(self):
        """Test complete compression pipeline."""
        # Generate data and train model
        gen = InventoryDataGenerator(seed=42)
        X, y = gen.generate_inventory_data(n_samples=100)
        
        predictor = InventoryPredictor()
        X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
        predictor.train(X_train, y_train, epochs=5, verbose=0)
        
        # Compress model
        compressor = ModelCompressor(predictor.model, "test_model")
        
        # Test compression techniques (mocked to avoid file operations)
        with patch('tensorflow.lite.TFLiteConverter.from_keras_model') as mock_converter:
            mock_converter.return_value.convert.return_value = b"fake_model"
            
            tflite_model = compressor.quantize_post_training()
            assert tflite_model == b"fake_model"
        
        # Benchmark
        results = compressor.benchmark_models(X_test[:10])
        assert 'original' in results


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
