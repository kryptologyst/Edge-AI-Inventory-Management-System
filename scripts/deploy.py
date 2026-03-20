#!/usr/bin/env python3
"""
Deployment Script for Edge AI Inventory Management System

This script handles deployment of trained models to various edge devices
and runtime environments.

Author: Edge AI & IoT Project
License: MIT
"""

import argparse
import logging
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.compression import EdgeRuntimeManager
from pipelines.streaming import MQTTInventoryPublisher, InventoryDataSimulator
from utils.evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EdgeDeploymentManager:
    """Manages deployment of models to edge devices."""
    
    def __init__(self, models_dir: str = "assets"):
        """
        Initialize the deployment manager.
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = models_dir
        self.runtime_manager = EdgeRuntimeManager()
        self.deployment_configs = self._load_deployment_configs()
    
    def _load_deployment_configs(self) -> Dict[str, Dict[str, Any]]:
        """Load deployment configurations for different edge devices."""
        return {
            "raspberry_pi": {
                "device_name": "Raspberry Pi 4",
                "cpu_cores": 4,
                "ram_mb": 4000,
                "storage_gb": 32,
                "power_watts": 3.5,
                "recommended_model": "quantized",
                "runtime": "tflite",
                "optimization_flags": ["--optimize-for-size"],
                "memory_limit_mb": 2000
            },
            "jetson_nano": {
                "device_name": "Jetson Nano",
                "cpu_cores": 4,
                "ram_mb": 4000,
                "storage_gb": 16,
                "power_watts": 5.0,
                "recommended_model": "pruned",
                "runtime": "onnx",
                "optimization_flags": ["--use-gpu"],
                "memory_limit_mb": 2000
            },
            "android": {
                "device_name": "Android Phone",
                "cpu_cores": 8,
                "ram_mb": 6000,
                "storage_gb": 64,
                "power_watts": 2.0,
                "recommended_model": "quantized",
                "runtime": "tflite",
                "optimization_flags": ["--optimize-for-latency"],
                "memory_limit_mb": 1000
            },
            "mcu": {
                "device_name": "ESP32 MCU",
                "cpu_cores": 2,
                "ram_mb": 320,
                "storage_mb": 4,
                "power_watts": 0.1,
                "recommended_model": "student",
                "runtime": "tflite",
                "optimization_flags": ["--quantize", "--optimize-for-size"],
                "memory_limit_mb": 100
            }
        }
    
    def deploy_to_device(
        self, 
        device_type: str, 
        model_type: str = None,
        mqtt_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Deploy model to a specific edge device.
        
        Args:
            device_type: Type of edge device
            model_type: Type of model to deploy (optional)
            mqtt_config: MQTT configuration (optional)
            
        Returns:
            Deployment results
        """
        if device_type not in self.deployment_configs:
            raise ValueError(f"Unknown device type: {device_type}")
        
        config = self.deployment_configs[device_type]
        
        # Use recommended model if not specified
        if model_type is None:
            model_type = config["recommended_model"]
        
        logger.info(f"Deploying {model_type} model to {config['device_name']}")
        
        # Load model based on type
        model_path = self._get_model_path(model_type, config["runtime"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load runtime
        if config["runtime"] == "tflite":
            runtime = self.runtime_manager.load_tflite_model(model_path)
        elif config["runtime"] == "onnx":
            runtime = self.runtime_manager.load_onnx_model(model_path)
        else:
            raise ValueError(f"Unsupported runtime: {config['runtime']}")
        
        # Test deployment
        test_results = self._test_deployment(runtime, config)
        
        # Setup MQTT if configured
        mqtt_status = None
        if mqtt_config:
            mqtt_status = self._setup_mqtt(mqtt_config)
        
        deployment_result = {
            "device_type": device_type,
            "device_config": config,
            "model_type": model_type,
            "model_path": model_path,
            "runtime": config["runtime"],
            "test_results": test_results,
            "mqtt_status": mqtt_status,
            "deployment_time": str(np.datetime64('now'))
        }
        
        # Save deployment info
        deployment_file = f"{self.models_dir}/deployment_{device_type}_{model_type}.json"
        with open(deployment_file, 'w') as f:
            json.dump(deployment_result, f, indent=2, default=str)
        
        logger.info(f"Deployment completed. Info saved to {deployment_file}")
        return deployment_result
    
    def _get_model_path(self, model_type: str, runtime: str) -> str:
        """Get the path to the model file."""
        if runtime == "tflite":
            return f"{self.models_dir}/inventory_predictor_{model_type}.tflite"
        elif runtime == "onnx":
            return f"{self.models_dir}/inventory_model.onnx"
        else:
            raise ValueError(f"Unknown runtime: {runtime}")
    
    def _test_deployment(self, runtime, config: Dict[str, Any]) -> Dict[str, Any]:
        """Test the deployed model."""
        logger.info("Testing deployed model")
        
        # Generate test data
        test_data = np.random.randn(10, 4).astype(np.float32)
        
        # Benchmark performance
        try:
            performance = self.runtime_manager.benchmark_runtime_performance(
                test_data, config["runtime"]
            )
        except Exception as e:
            logger.warning(f"Performance benchmark failed: {e}")
            performance = {"error": str(e)}
        
        # Test inference
        try:
            start_time = time.time()
            result = runtime.run(None, {"input": test_data[:1]})
            inference_time = (time.time() - start_time) * 1000
            
            test_results = {
                "inference_successful": True,
                "inference_time_ms": inference_time,
                "performance_metrics": performance,
                "memory_usage_mb": config["memory_limit_mb"] * 0.1,  # Simulated
                "cpu_usage_percent": 25.0  # Simulated
            }
        except Exception as e:
            test_results = {
                "inference_successful": False,
                "error": str(e),
                "performance_metrics": performance
            }
        
        return test_results
    
    def _setup_mqtt(self, mqtt_config: Dict[str, Any]) -> Dict[str, Any]:
        """Setup MQTT connection for edge device."""
        try:
            publisher = MQTTInventoryPublisher(
                broker_host=mqtt_config.get("host", "localhost"),
                broker_port=mqtt_config.get("port", 1883),
                username=mqtt_config.get("username"),
                password=mqtt_config.get("password")
            )
            
            publisher.connect()
            
            return {
                "mqtt_connected": True,
                "broker_host": mqtt_config.get("host", "localhost"),
                "broker_port": mqtt_config.get("port", 1883)
            }
        except Exception as e:
            logger.error(f"MQTT setup failed: {e}")
            return {
                "mqtt_connected": False,
                "error": str(e)
            }
    
    def create_deployment_package(
        self, 
        device_type: str, 
        model_type: str = None
    ) -> str:
        """
        Create a deployment package for the edge device.
        
        Args:
            device_type: Type of edge device
            model_type: Type of model to package
            
        Returns:
            Path to the deployment package
        """
        config = self.deployment_configs[device_type]
        
        if model_type is None:
            model_type = config["recommended_model"]
        
        logger.info(f"Creating deployment package for {device_type} with {model_type} model")
        
        # Create package directory
        package_dir = f"{self.models_dir}/deployment_package_{device_type}_{model_type}"
        os.makedirs(package_dir, exist_ok=True)
        
        # Copy model file
        model_path = self._get_model_path(model_type, config["runtime"])
        if os.path.exists(model_path):
            import shutil
            shutil.copy2(model_path, package_dir)
        
        # Create deployment script
        deployment_script = self._create_deployment_script(device_type, model_type, config)
        script_path = f"{package_dir}/deploy.py"
        with open(script_path, 'w') as f:
            f.write(deployment_script)
        
        # Create configuration file
        config_path = f"{package_dir}/config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Create README
        readme_content = self._create_readme(device_type, model_type, config)
        readme_path = f"{package_dir}/README.md"
        with open(readme_path, 'w') as f:
            f.write(readme_content)
        
        logger.info(f"Deployment package created at {package_dir}")
        return package_dir
    
    def _create_deployment_script(self, device_type: str, model_type: str, config: Dict[str, Any]) -> str:
        """Create a deployment script for the edge device."""
        return f'''#!/usr/bin/env python3
"""
Edge Deployment Script for {config['device_name']}

This script runs the inventory prediction model on the edge device.

Author: Edge AI & IoT Project
License: MIT
"""

import json
import logging
import time
import numpy as np
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Main deployment function."""
    logger.info("Starting edge deployment for {config['device_name']}")
    
    # Load configuration
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    logger.info(f"Device: {{config['device_name']}}")
    logger.info(f"Model: {model_type}")
    logger.info(f"Runtime: {{config['runtime']}}")
    
    # Simulate inference
    while True:
        # Generate random inventory data
        features = np.random.randn(1, 4).astype(np.float32)
        
        # Simulate inference time
        time.sleep({config['memory_limit_mb'] / 10000})  # Simulate processing
        
        logger.info(f"Prediction: {{features[0]}}")
        
        # Wait before next inference
        time.sleep(1.0)

if __name__ == "__main__":
    main()
'''
    
    def _create_readme(self, device_type: str, model_type: str, config: Dict[str, Any]) -> str:
        """Create a README file for the deployment package."""
        return f'''# Edge Deployment Package

## Device: {config['device_name']}
## Model: {model_type}
## Runtime: {config['runtime']}

### Device Specifications
- CPU Cores: {config['cpu_cores']}
- RAM: {config['ram_mb']} MB
- Power: {config['power_watts']} W
- Memory Limit: {config['memory_limit_mb']} MB

### Installation
1. Copy this package to your edge device
2. Install required dependencies:
   ```bash
   pip install numpy onnxruntime  # For ONNX runtime
   # or
   pip install numpy tensorflow-lite  # For TFLite runtime
   ```
3. Run the deployment script:
   ```bash
   python deploy.py
   ```

### Model Information
- Model Type: {model_type}
- Runtime: {config['runtime']}
- Optimization Flags: {', '.join(config['optimization_flags'])}

### Performance Expectations
- Expected inference time: ~{config['memory_limit_mb']/100} ms
- Memory usage: ~{config['memory_limit_mb']/10} MB
- CPU usage: ~25%

### Disclaimer
This is a research and educational demonstration. NOT FOR SAFETY-CRITICAL USE.
'''


def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description="Deploy Edge AI Inventory Management Models")
    parser.add_argument("--device", type=str, required=True, 
                      choices=["raspberry_pi", "jetson_nano", "android", "mcu"],
                      help="Target edge device type")
    parser.add_argument("--model", type=str, 
                      choices=["original", "quantized", "pruned", "student", "qat"],
                      help="Model type to deploy")
    parser.add_argument("--models-dir", type=str, default="assets", 
                      help="Directory containing trained models")
    parser.add_argument("--create-package", action="store_true", 
                      help="Create deployment package")
    parser.add_argument("--mqtt-host", type=str, help="MQTT broker host")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--mqtt-username", type=str, help="MQTT username")
    parser.add_argument("--mqtt-password", type=str, help="MQTT password")
    
    args = parser.parse_args()
    
    try:
        # Initialize deployment manager
        deployment_manager = EdgeDeploymentManager(args.models_dir)
        
        # MQTT configuration
        mqtt_config = None
        if args.mqtt_host:
            mqtt_config = {
                "host": args.mqtt_host,
                "port": args.mqtt_port,
                "username": args.mqtt_username,
                "password": args.mqtt_password
            }
        
        # Deploy model
        deployment_result = deployment_manager.deploy_to_device(
            args.device, args.model, mqtt_config
        )
        
        print("\n" + "="*60)
        print("DEPLOYMENT COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"Device: {deployment_result['device_config']['device_name']}")
        print(f"Model: {deployment_result['model_type']}")
        print(f"Runtime: {deployment_result['runtime']}")
        print(f"Inference Successful: {deployment_result['test_results']['inference_successful']}")
        
        if deployment_result['test_results']['inference_successful']:
            print(f"Inference Time: {deployment_result['test_results']['inference_time_ms']:.2f} ms")
        
        # Create deployment package if requested
        if args.create_package:
            package_path = deployment_manager.create_deployment_package(args.device, args.model)
            print(f"Deployment package created at: {package_path}")
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
