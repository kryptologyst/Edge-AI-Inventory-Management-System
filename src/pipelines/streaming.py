"""
Real-time Data Pipeline for Inventory Management

This module implements streaming data pipelines with MQTT integration for
real-time inventory updates and edge device communication.

Author: Edge AI & IoT Project
License: MIT
"""

import asyncio
import json
import logging
import time
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from collections import deque
import threading
from pathlib import Path

# IoT and messaging
import paho.mqtt.client as mqtt
from asyncio_mqtt import Client as AsyncMQTTClient
import websockets

logger = logging.getLogger(__name__)


@dataclass
class InventoryEvent:
    """Represents an inventory event from sensors or manual updates."""
    timestamp: datetime
    product_id: str
    location: str
    current_stock: int
    daily_sales: float
    days_since_restock: int
    incoming_shipment: int
    sensor_id: Optional[str] = None
    event_type: str = "stock_update"  # stock_update, restock, sale, alert
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InventoryEvent':
        """Create from dictionary."""
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


@dataclass
class PredictionResult:
    """Represents a prediction result from the edge model."""
    timestamp: datetime
    product_id: str
    location: str
    prediction: bool  # True if out of stock soon
    confidence: float
    features: List[float]
    model_version: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data


class InventoryDataBuffer:
    """Circular buffer for storing recent inventory data."""
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize the data buffer.
        
        Args:
            max_size: Maximum number of events to store
        """
        self.max_size = max_size
        self.buffer: deque = deque(maxlen=max_size)
        self.lock = threading.Lock()
    
    def add_event(self, event: InventoryEvent) -> None:
        """Add an event to the buffer."""
        with self.lock:
            self.buffer.append(event)
    
    def get_recent_events(self, n: int = 100) -> List[InventoryEvent]:
        """Get the most recent n events."""
        with self.lock:
            return list(self.buffer)[-n:]
    
    def get_events_by_product(self, product_id: str) -> List[InventoryEvent]:
        """Get all events for a specific product."""
        with self.lock:
            return [event for event in self.buffer if event.product_id == product_id]
    
    def get_latest_event_by_product(self, product_id: str) -> Optional[InventoryEvent]:
        """Get the latest event for a specific product."""
        with self.lock:
            for event in reversed(self.buffer):
                if event.product_id == product_id:
                    return event
        return None


class MQTTInventoryPublisher:
    """Publishes inventory events to MQTT broker."""
    
    def __init__(
        self, 
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "inventory_publisher",
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        """
        Initialize MQTT publisher.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            client_id: MQTT client ID
            username: MQTT username (optional)
            password: MQTT password (optional)
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id
        self.username = username
        self.password = password
        
        self.client = mqtt.Client(client_id=client_id)
        if username and password:
            self.client.username_pw_set(username, password)
        
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_publish = self._on_publish
        
        self.connected = False
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback for MQTT connection."""
        if rc == 0:
            self.connected = True
            logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
        else:
            logger.error(f"Failed to connect to MQTT broker. Return code: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Callback for MQTT disconnection."""
        self.connected = False
        logger.info("Disconnected from MQTT broker")
    
    def _on_publish(self, client, userdata, mid):
        """Callback for MQTT publish."""
        logger.debug(f"Message published with mid: {mid}")
    
    def connect(self) -> None:
        """Connect to MQTT broker."""
        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            raise
    
    def disconnect(self) -> None:
        """Disconnect from MQTT broker."""
        self.client.loop_stop()
        self.client.disconnect()
    
    def publish_inventory_event(
        self, 
        event: InventoryEvent, 
        topic_prefix: str = "inventory"
    ) -> None:
        """
        Publish an inventory event to MQTT.
        
        Args:
            event: Inventory event to publish
            topic_prefix: MQTT topic prefix
        """
        if not self.connected:
            logger.warning("Not connected to MQTT broker")
            return
        
        topic = f"{topic_prefix}/events/{event.product_id}"
        payload = json.dumps(event.to_dict())
        
        try:
            result = self.client.publish(topic, payload, qos=1)
            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                logger.debug(f"Published event for product {event.product_id} to {topic}")
            else:
                logger.error(f"Failed to publish event: {result.rc}")
        except Exception as e:
            logger.error(f"Error publishing event: {e}")
    
    def publish_prediction_result(
        self, 
        result: PredictionResult, 
        topic_prefix: str = "inventory"
    ) -> None:
        """
        Publish a prediction result to MQTT.
        
        Args:
            result: Prediction result to publish
            topic_prefix: MQTT topic prefix
        """
        if not self.connected:
            logger.warning("Not connected to MQTT broker")
            return
        
        topic = f"{topic_prefix}/predictions/{result.product_id}"
        payload = json.dumps(result.to_dict())
        
        try:
            result_msg = self.client.publish(topic, payload, qos=1)
            if result_msg.rc == mqtt.MQTT_ERR_SUCCESS:
                logger.debug(f"Published prediction for product {result.product_id} to {topic}")
            else:
                logger.error(f"Failed to publish prediction: {result_msg.rc}")
        except Exception as e:
            logger.error(f"Error publishing prediction: {e}")


class MQTTInventorySubscriber:
    """Subscribes to inventory events from MQTT broker."""
    
    def __init__(
        self, 
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "inventory_subscriber",
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        """
        Initialize MQTT subscriber.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            client_id: MQTT client ID
            username: MQTT username (optional)
            password: MQTT password (optional)
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id
        self.username = username
        self.password = password
        
        self.client = mqtt.Client(client_id=client_id)
        if username and password:
            self.client.username_pw_set(username, password)
        
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        
        self.connected = False
        self.message_callbacks: List[Callable[[InventoryEvent], None]] = []
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback for MQTT connection."""
        if rc == 0:
            self.connected = True
            logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
        else:
            logger.error(f"Failed to connect to MQTT broker. Return code: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Callback for MQTT disconnection."""
        self.connected = False
        logger.info("Disconnected from MQTT broker")
    
    def _on_message(self, client, userdata, msg):
        """Callback for MQTT message."""
        try:
            payload = json.loads(msg.payload.decode())
            event = InventoryEvent.from_dict(payload)
            
            # Call registered callbacks
            for callback in self.message_callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"Error in message callback: {e}")
                    
        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")
    
    def connect(self) -> None:
        """Connect to MQTT broker."""
        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            raise
    
    def disconnect(self) -> None:
        """Disconnect from MQTT broker."""
        self.client.loop_stop()
        self.client.disconnect()
    
    def subscribe_to_events(
        self, 
        topic_prefix: str = "inventory",
        product_id: Optional[str] = None
    ) -> None:
        """
        Subscribe to inventory events.
        
        Args:
            topic_prefix: MQTT topic prefix
            product_id: Specific product ID to subscribe to (optional)
        """
        if product_id:
            topic = f"{topic_prefix}/events/{product_id}"
        else:
            topic = f"{topic_prefix}/events/+"
        
        self.client.subscribe(topic, qos=1)
        logger.info(f"Subscribed to topic: {topic}")
    
    def subscribe_to_predictions(
        self, 
        topic_prefix: str = "inventory",
        product_id: Optional[str] = None
    ) -> None:
        """
        Subscribe to prediction results.
        
        Args:
            topic_prefix: MQTT topic prefix
            product_id: Specific product ID to subscribe to (optional)
        """
        if product_id:
            topic = f"{topic_prefix}/predictions/{product_id}"
        else:
            topic = f"{topic_prefix}/predictions/+"
        
        self.client.subscribe(topic, qos=1)
        logger.info(f"Subscribed to topic: {topic}")
    
    def add_message_callback(self, callback: Callable[[InventoryEvent], None]) -> None:
        """Add a callback function for received messages."""
        self.message_callbacks.append(callback)


class InventoryDataSimulator:
    """Simulates inventory data for testing and demonstration."""
    
    def __init__(
        self, 
        products: List[str],
        locations: List[str],
        initial_stock_range: tuple = (50, 300),
        sales_rate_range: tuple = (5, 30)
    ):
        """
        Initialize the data simulator.
        
        Args:
            products: List of product IDs
            locations: List of warehouse locations
            initial_stock_range: Range for initial stock levels
            sales_rate_range: Range for daily sales rates
        """
        self.products = products
        self.locations = locations
        self.initial_stock_range = initial_stock_range
        self.sales_rate_range = sales_rate_range
        
        # Initialize product states
        self.product_states = {}
        for product in products:
            self.product_states[product] = {
                'current_stock': np.random.randint(*initial_stock_range),
                'daily_sales': np.random.uniform(*sales_rate_range),
                'days_since_restock': np.random.randint(1, 15),
                'incoming_shipment': np.random.randint(0, 100)
            }
    
    def generate_event(self, product_id: Optional[str] = None) -> InventoryEvent:
        """
        Generate a random inventory event.
        
        Args:
            product_id: Specific product ID (optional)
            
        Returns:
            Generated inventory event
        """
        if product_id is None:
            product_id = np.random.choice(self.products)
        
        location = np.random.choice(self.locations)
        state = self.product_states[product_id]
        
        # Simulate stock changes
        stock_change = np.random.randint(-5, 10)  # Can go down or up
        state['current_stock'] = max(0, state['current_stock'] + stock_change)
        
        # Simulate sales variation
        sales_variation = np.random.normal(0, 2)
        state['daily_sales'] = max(0.1, state['daily_sales'] + sales_variation)
        
        # Increment days since restock
        state['days_since_restock'] += 1
        
        # Randomly add incoming shipments
        if np.random.random() < 0.1:  # 10% chance
            state['incoming_shipment'] = np.random.randint(50, 200)
            state['days_since_restock'] = 0  # Reset counter
        
        # Create event
        event = InventoryEvent(
            timestamp=datetime.now(timezone.utc),
            product_id=product_id,
            location=location,
            current_stock=state['current_stock'],
            daily_sales=state['daily_sales'],
            days_since_restock=state['days_since_restock'],
            incoming_shipment=state['incoming_shipment'],
            sensor_id=f"sensor_{product_id}_{location}",
            event_type="stock_update"
        )
        
        return event
    
    def simulate_stream(
        self, 
        duration_seconds: int = 60,
        event_interval: float = 1.0,
        publisher: Optional[MQTTInventoryPublisher] = None
    ) -> List[InventoryEvent]:
        """
        Simulate a stream of inventory events.
        
        Args:
            duration_seconds: Duration of simulation in seconds
            event_interval: Interval between events in seconds
            publisher: Optional MQTT publisher
            
        Returns:
            List of generated events
        """
        events = []
        start_time = time.time()
        
        logger.info(f"Starting simulation for {duration_seconds} seconds")
        
        while time.time() - start_time < duration_seconds:
            event = self.generate_event()
            events.append(event)
            
            # Publish to MQTT if publisher is provided
            if publisher:
                publisher.publish_inventory_event(event)
            
            # Wait for next event
            time.sleep(event_interval)
        
        logger.info(f"Simulation completed. Generated {len(events)} events")
        return events


class EdgeDataProcessor:
    """Processes streaming inventory data for edge inference."""
    
    def __init__(
        self, 
        buffer_size: int = 100,
        prediction_threshold: float = 0.5
    ):
        """
        Initialize the edge data processor.
        
        Args:
            buffer_size: Size of the data buffer
            prediction_threshold: Threshold for stock alert predictions
        """
        self.buffer = InventoryDataBuffer(max_size=buffer_size)
        self.prediction_threshold = prediction_threshold
        self.model = None
        self.scaler = None
    
    def set_model(self, model, scaler) -> None:
        """Set the trained model and scaler."""
        self.model = model
        self.scaler = scaler
    
    def process_event(self, event: InventoryEvent) -> Optional[PredictionResult]:
        """
        Process an inventory event and generate prediction.
        
        Args:
            event: Inventory event to process
            
        Returns:
            Prediction result or None if model not available
        """
        if self.model is None or self.scaler is None:
            logger.warning("Model or scaler not set")
            return None
        
        # Add event to buffer
        self.buffer.add_event(event)
        
        # Prepare features
        features = np.array([[
            event.current_stock,
            event.daily_sales,
            event.days_since_restock,
            event.incoming_shipment
        ]])
        
        # Normalize features
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        prediction_proba = self.model.predict(features_scaled, verbose=0)[0][0]
        prediction = prediction_proba > self.prediction_threshold
        confidence = prediction_proba if prediction else 1 - prediction_proba
        
        # Create prediction result
        result = PredictionResult(
            timestamp=datetime.now(timezone.utc),
            product_id=event.product_id,
            location=event.location,
            prediction=prediction,
            confidence=confidence,
            features=features[0].tolist(),
            model_version="edge_v1.0"
        )
        
        return result


def main():
    """Demonstrate the streaming data pipeline."""
    logger.info("Inventory streaming data pipeline module loaded successfully")


if __name__ == "__main__":
    main()
