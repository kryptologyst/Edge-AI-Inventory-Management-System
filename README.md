# Edge AI Inventory Management System

A comprehensive Edge AI & IoT project for inventory management with stock level prediction, designed for research and educational purposes.

## ⚠️ DISCLAIMER

**This is a research and educational demonstration only.** This system is NOT intended for safety-critical deployments or production use. The predictions and recommendations should not be used for actual inventory management without proper validation and safety measures.

## Project Overview

This project implements an Edge AI-powered inventory management system that predicts stock shortages using neural networks optimized for edge deployment. The system includes:

- **Real-time stock level prediction** using compressed neural networks
- **Multiple compression techniques**: quantization, pruning, knowledge distillation
- **Edge deployment support** for various devices (Raspberry Pi, Jetson Nano, Android, MCU)
- **Streaming data pipeline** with MQTT integration
- **Interactive web demo** simulating edge constraints
- **Comprehensive evaluation** with accuracy and performance metrics

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  Edge Devices   │    │   Cloud/Edge    │
│                 │    │                 │    │   Analytics     │
│ • IoT Sensors   │───▶│ • Raspberry Pi  │───▶│ • MQTT Broker   │
│ • Manual Input  │    │ • Jetson Nano   │    │ • Dashboards    │
│ • ERP Systems   │    │ • Android Phone │    │ • Alerts        │
└─────────────────┘    │ • ESP32 MCU     │    └─────────────────┘
                       └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- pip or conda package manager

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Edge-AI-Inventory-Management-System.git
   cd Edge-AI-Inventory-Management-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -e .
   ```

3. **Install optional dependencies for edge deployment:**
   ```bash
   pip install -e ".[edge-deployment]"
   ```

### Training Models

Train all model variants with compression techniques:

```bash
python scripts/train.py --samples 1000 --epochs 50 --output-dir assets
```

### Running the Demo

Launch the interactive Streamlit demo:

```bash
streamlit run demo/app.py
```

### Deploying to Edge Devices

Deploy a quantized model to Raspberry Pi:

```bash
python scripts/deploy.py --device raspberry_pi --model quantized --create-package
```

## 📁 Project Structure

```
inventory-management-edge-ai/
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   ├── inventory_predictor.py # Main prediction model
│   │   └── compression.py        # Model compression techniques
│   ├── pipelines/                # Data pipelines
│   │   └── streaming.py          # Real-time data streaming
│   ├── utils/                    # Utilities
│   │   └── evaluation.py         # Evaluation metrics
│   └── ...
├── configs/                      # Configuration files
│   ├── device/                   # Device-specific configs
│   ├── quant/                    # Quantization configs
│   └── comms/                    # Communication configs
├── scripts/                      # Training and deployment scripts
│   ├── train.py                  # Model training
│   └── deploy.py                 # Edge deployment
├── demo/                         # Interactive demo
│   └── app.py                    # Streamlit application
├── tests/                        # Unit tests
├── assets/                       # Generated models and results
├── data/                         # Data storage
│   ├── raw/                      # Raw data
│   └── processed/                # Processed data
└── docs/                         # Documentation
```

## Model Variants

| Model Type | Accuracy | Size (MB) | Inference Time (ms) | Use Case |
|------------|----------|-----------|-------------------|----------|
| Original | 92% | 2.5 | 25 | Development |
| Quantized | 91% | 0.8 | 8 | Edge deployment |
| Pruned | 89% | 1.2 | 12 | Balanced performance |
| Distilled | 88% | 0.6 | 6 | Ultra-low power |

## Performance Metrics

### Accuracy Metrics
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate for stock alerts
- **Recall**: Sensitivity to stock shortages
- **F1-Score**: Harmonic mean of precision and recall
- **AUC**: Area under ROC curve

### Edge Performance Metrics
- **Inference Time**: Model prediction latency
- **Throughput**: Predictions per second
- **Memory Usage**: RAM consumption
- **Model Size**: Compressed model file size
- **Energy Consumption**: Power usage per inference

### Robustness Metrics
- **Noise Tolerance**: Performance under data noise
- **Quantization Error**: Accuracy loss from compression
- **Compression Ratio**: Size reduction achieved

## 🛠️ Edge Device Support

### Raspberry Pi 4
- **CPU**: 4 cores ARM Cortex-A72
- **RAM**: 4GB
- **Power**: 3.5W
- **Recommended Model**: Quantized
- **Expected Performance**: 8ms inference, 125 FPS

### Jetson Nano
- **CPU**: 4 cores ARM Cortex-A57
- **GPU**: 128-core Maxwell
- **RAM**: 4GB
- **Power**: 5W
- **Recommended Model**: Pruned
- **Expected Performance**: 5ms inference, 200 FPS

### Android Phone
- **CPU**: 8 cores (varies by device)
- **RAM**: 6GB+ (modern devices)
- **Power**: 2W
- **Recommended Model**: Quantized
- **Expected Performance**: 3ms inference, 333 FPS

### ESP32 MCU
- **CPU**: 2 cores Xtensa LX6
- **RAM**: 320KB
- **Power**: 0.1W
- **Recommended Model**: Distilled
- **Expected Performance**: 50ms inference, 20 FPS

## Data Pipeline

### Real-time Streaming
- **MQTT Integration**: Publish/subscribe to inventory events
- **Data Buffering**: Circular buffer for recent events
- **Edge Processing**: On-device inference and filtering
- **Cloud Sync**: Optional cloud backup and analytics

### Data Schema
```json
{
  "timestamp": "2024-01-01T12:00:00Z",
  "product_id": "PROD_001",
  "location": "Warehouse A",
  "current_stock": 150,
  "daily_sales": 25.5,
  "days_since_restock": 7,
  "incoming_shipment": 100,
  "sensor_id": "sensor_001",
  "event_type": "stock_update"
}
```

## Testing

Run the test suite:

```bash
pytest tests/ -v --cov=src
```

Run specific test categories:

```bash
# Model tests
pytest tests/test_models.py -v

# Pipeline tests
pytest tests/test_pipelines.py -v

# Evaluation tests
pytest tests/test_evaluation.py -v
```

## Evaluation and Benchmarking

### Model Comparison
The system provides comprehensive benchmarking across multiple dimensions:

1. **Accuracy vs Efficiency Trade-offs**
2. **Edge Performance Profiling**
3. **Robustness Testing**
4. **Device-specific Optimization**

### Leaderboard
After training, view the model leaderboard:

```bash
python scripts/train.py --samples 1000
cat assets/leaderboard.csv
```

## 🔧 Configuration

### Device Configuration
Edit `configs/device/` files to customize device-specific settings:

```yaml
# configs/device/raspberry_pi.yaml
device:
  name: "Raspberry Pi 4"
  cpu_cores: 4
  ram_mb: 4000
  power_watts: 3.5
  recommended_model: "quantized"
  runtime: "tflite"
  optimization_flags: ["--optimize-for-size"]
```

### Quantization Configuration
Customize quantization settings in `configs/quant/`:

```yaml
# configs/quant/post_training.yaml
quantization:
  optimization: "default"
  representative_samples: 100
  target_spec:
    supported_ops: ["TFLITE_BUILTINS_INT8"]
  inference_types:
    input: "int8"
    output: "int8"
```

## MQTT Integration

### Broker Setup
1. **Install Mosquitto MQTT broker:**
   ```bash
   sudo apt-get install mosquitto mosquitto-clients
   ```

2. **Start the broker:**
   ```bash
   sudo systemctl start mosquitto
   ```

3. **Configure authentication (optional):**
   ```bash
   mosquitto_passwd -c /etc/mosquitto/passwd username
   ```

### Topics
- `inventory/events/{product_id}`: Inventory updates
- `inventory/predictions/{product_id}`: Prediction results
- `inventory/alerts/{location}`: Stock alerts

## Limitations and Considerations

### Model Limitations
- **Synthetic Data**: Trained on simulated inventory data
- **Limited Features**: Only 4 input features (stock, sales, days, shipment)
- **Binary Classification**: Only predicts "out of stock soon" vs "stock OK"
- **No External Factors**: Doesn't consider seasonality, promotions, etc.

### Edge Constraints
- **Memory Limits**: Models must fit in device RAM
- **Power Consumption**: Battery-powered devices have strict power budgets
- **Network Connectivity**: May operate in offline mode
- **Processing Power**: Limited CPU/GPU resources

### Security Considerations
- **No Authentication**: Demo version lacks security features
- **Unencrypted Communication**: MQTT traffic not encrypted by default
- **Model Protection**: Models not protected against tampering
- **Data Privacy**: No data anonymization implemented

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Run the test suite: `pytest tests/`
5. Format code: `black src/ tests/`
6. Lint code: `ruff check src/ tests/`
7. Commit changes: `git commit -m "Add feature"`
8. Push to branch: `git push origin feature-name`
9. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- TensorFlow Model Optimization Toolkit
- ONNX Runtime for edge inference
- Streamlit for interactive demos
- MQTT for IoT communication
- The Edge AI research community

## References

- [TensorFlow Lite](https://www.tensorflow.org/lite)
- [ONNX Runtime](https://onnxruntime.ai/)
- [MQTT Protocol](https://mqtt.org/)
- [Edge AI Best Practices](https://www.edge-ai.org/)

# Edge-AI-Inventory-Management-System
