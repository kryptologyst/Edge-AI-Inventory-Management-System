"""
Interactive Streamlit Demo for Edge AI Inventory Management

This module provides a web-based demo simulating edge constraints and
real-time inventory predictions with performance monitoring.

Author: Edge AI & IoT Project
License: MIT
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page config
st.set_page_config(
    page_title="Edge AI Inventory Management",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-card {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
    }
    .success-card {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <h4>⚠️ DISCLAIMER</h4>
    <p><strong>This is a research and educational demonstration only.</strong> 
    This system is NOT intended for safety-critical deployments or production use. 
    The predictions and recommendations should not be used for actual inventory management 
    without proper validation and safety measures.</p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">📦 Edge AI Inventory Management System</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["Original", "Quantized", "Pruned", "Distilled"],
    help="Choose the model variant to simulate"
)

# Edge device simulation
device_type = st.sidebar.selectbox(
    "Edge Device Type",
    ["Raspberry Pi 4", "Jetson Nano", "Android Phone", "MCU (ESP32)"],
    help="Simulate different edge device constraints"
)

# Simulation parameters
st.sidebar.subheader("📊 Simulation Parameters")
num_products = st.sidebar.slider("Number of Products", 5, 50, 20)
simulation_speed = st.sidebar.slider("Simulation Speed (events/sec)", 0.1, 5.0, 1.0)
alert_threshold = st.sidebar.slider("Alert Threshold", 0.1, 0.9, 0.5)

# Device constraints based on selection
device_constraints = {
    "Raspberry Pi 4": {
        "cpu_cores": 4,
        "ram_mb": 4000,
        "inference_time_ms": 15,
        "power_watts": 3.5
    },
    "Jetson Nano": {
        "cpu_cores": 4,
        "ram_mb": 4000,
        "inference_time_ms": 8,
        "power_watts": 5.0
    },
    "Android Phone": {
        "cpu_cores": 8,
        "ram_mb": 6000,
        "inference_time_ms": 5,
        "power_watts": 2.0
    },
    "MCU (ESP32)": {
        "cpu_cores": 2,
        "ram_mb": 320,
        "inference_time_ms": 50,
        "power_watts": 0.1
    }
}

constraints = device_constraints[device_type]

# Initialize session state
if 'inventory_data' not in st.session_state:
    st.session_state.inventory_data = []
if 'predictions' not in st.session_state:
    st.session_state.predictions = []
if 'performance_metrics' not in st.session_state:
    st.session_state.performance_metrics = {
        'inference_times': [],
        'memory_usage': [],
        'cpu_usage': [],
        'timestamps': []
    }

# Simulate inventory data
@st.cache_data
def generate_sample_products(num_products: int) -> List[Dict[str, Any]]:
    """Generate sample product data."""
    products = []
    for i in range(num_products):
        products.append({
            'product_id': f'PROD_{i+1:03d}',
            'name': f'Product {i+1}',
            'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books', 'Tools']),
            'current_stock': np.random.randint(10, 500),
            'daily_sales': np.random.uniform(5, 30),
            'days_since_restock': np.random.randint(1, 30),
            'incoming_shipment': np.random.randint(0, 200),
            'location': np.random.choice(['Warehouse A', 'Warehouse B', 'Store 1', 'Store 2'])
        })
    return products

# Simulate prediction
def simulate_prediction(product: Dict[str, Any]) -> Dict[str, Any]:
    """Simulate model prediction based on product data."""
    # Simple heuristic for demonstration
    stock_ratio = product['current_stock'] / (product['daily_sales'] * 7)  # weeks of stock
    restock_factor = 1.0 if product['days_since_restock'] < 14 else 0.5
    shipment_factor = 1.0 if product['incoming_shipment'] > 50 else 0.3
    
    # Calculate risk score
    risk_score = (1 / stock_ratio) * (1 / restock_factor) * (1 / shipment_factor)
    
    # Normalize to probability
    probability = min(0.95, max(0.05, risk_score / 10))
    
    prediction = probability > alert_threshold
    confidence = probability if prediction else 1 - probability
    
    return {
        'product_id': product['product_id'],
        'prediction': prediction,
        'confidence': confidence,
        'risk_score': risk_score,
        'timestamp': datetime.now()
    }

# Generate products
products = generate_sample_products(num_products)

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔮 Predictions", "⚡ Performance", "📈 Analytics"])

with tab1:
    st.header("📊 Real-time Dashboard")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_products = len(products)
        st.metric("Total Products", total_products)
    
    with col2:
        low_stock_count = sum(1 for p in products if p['current_stock'] < 50)
        st.metric("Low Stock Items", low_stock_count)
    
    with col3:
        avg_stock = np.mean([p['current_stock'] for p in products])
        st.metric("Average Stock", f"{avg_stock:.0f}")
    
    with col4:
        total_value = sum(p['current_stock'] * np.random.uniform(10, 100) for p in products)
        st.metric("Total Inventory Value", f"${total_value:,.0f}")
    
    # Real-time simulation
    if st.button("🔄 Start Simulation", key="start_sim"):
        st.session_state.simulation_running = True
    
    if st.button("⏹️ Stop Simulation", key="stop_sim"):
        st.session_state.simulation_running = False
    
    # Simulation status
    if st.session_state.get('simulation_running', False):
        st.success("🟢 Simulation Running")
        
        # Update data
        for product in products:
            # Simulate stock changes
            product['current_stock'] = max(0, product['current_stock'] + np.random.randint(-2, 3))
            product['daily_sales'] = max(0.1, product['daily_sales'] + np.random.normal(0, 1))
            product['days_since_restock'] += 1
            
            # Generate prediction
            prediction = simulate_prediction(product)
            st.session_state.predictions.append(prediction)
            
            # Update performance metrics
            current_time = datetime.now()
            st.session_state.performance_metrics['timestamps'].append(current_time)
            st.session_state.performance_metrics['inference_times'].append(constraints['inference_time_ms'])
            st.session_state.performance_metrics['memory_usage'].append(constraints['ram_mb'] * 0.1)
            st.session_state.performance_metrics['cpu_usage'].append(np.random.uniform(20, 80))
        
        # Keep only recent data
        max_data_points = 100
        for key in st.session_state.performance_metrics:
            if len(st.session_state.performance_metrics[key]) > max_data_points:
                st.session_state.performance_metrics[key] = st.session_state.performance_metrics[key][-max_data_points:]
        
        time.sleep(1 / simulation_speed)
        st.rerun()
    else:
        st.info("🔴 Simulation Stopped")
    
    # Product overview table
    st.subheader("📋 Product Overview")
    df_products = pd.DataFrame(products)
    st.dataframe(df_products, use_container_width=True)

with tab2:
    st.header("🔮 Stock Predictions")
    
    # Generate predictions for all products
    predictions = []
    for product in products:
        prediction = simulate_prediction(product)
        predictions.append(prediction)
    
    # Create predictions DataFrame
    df_predictions = pd.DataFrame(predictions)
    
    # Alert summary
    alerts = df_predictions[df_predictions['prediction'] == True]
    no_alerts = df_predictions[df_predictions['prediction'] == False]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="alert-card">', unsafe_allow_html=True)
        st.subheader(f"🚨 Stock Alerts ({len(alerts)})")
        if len(alerts) > 0:
            for _, alert in alerts.iterrows():
                st.write(f"**{alert['product_id']}**: {alert['confidence']:.1%} confidence")
        else:
            st.write("No stock alerts at this time")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="success-card">', unsafe_allow_html=True)
        st.subheader(f"✅ Stock OK ({len(no_alerts)})")
        if len(no_alerts) > 0:
            for _, ok in no_alerts.iterrows():
                st.write(f"**{ok['product_id']}**: {ok['confidence']:.1%} confidence")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Predictions table
    st.subheader("📊 Detailed Predictions")
    st.dataframe(df_predictions, use_container_width=True)
    
    # Confidence distribution
    fig_confidence = px.histogram(
        df_predictions, 
        x='confidence', 
        nbins=20,
        title="Prediction Confidence Distribution",
        labels={'confidence': 'Confidence Level', 'count': 'Number of Products'}
    )
    st.plotly_chart(fig_confidence, use_container_width=True)

with tab3:
    st.header("⚡ Edge Performance Monitoring")
    
    # Device information
    st.subheader(f"🖥️ {device_type} Specifications")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("CPU Cores", constraints['cpu_cores'])
    with col2:
        st.metric("RAM", f"{constraints['ram_mb']} MB")
    with col3:
        st.metric("Power", f"{constraints['power_watts']} W")
    with col4:
        st.metric("Inference Time", f"{constraints['inference_time_ms']} ms")
    
    # Performance metrics
    if st.session_state.performance_metrics['timestamps']:
        st.subheader("📈 Real-time Performance")
        
        # Create performance plots
        fig_performance = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Inference Time', 'Memory Usage', 'CPU Usage', 'Throughput'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        timestamps = st.session_state.performance_metrics['timestamps']
        inference_times = st.session_state.performance_metrics['inference_times']
        memory_usage = st.session_state.performance_metrics['memory_usage']
        cpu_usage = st.session_state.performance_metrics['cpu_usage']
        
        # Inference time
        fig_performance.add_trace(
            go.Scatter(x=timestamps, y=inference_times, name='Inference Time', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Memory usage
        fig_performance.add_trace(
            go.Scatter(x=timestamps, y=memory_usage, name='Memory Usage', line=dict(color='green')),
            row=1, col=2
        )
        
        # CPU usage
        fig_performance.add_trace(
            go.Scatter(x=timestamps, y=cpu_usage, name='CPU Usage', line=dict(color='red')),
            row=2, col=1
        )
        
        # Throughput
        throughput = [1000 / t for t in inference_times]  # FPS
        fig_performance.add_trace(
            go.Scatter(x=timestamps, y=throughput, name='Throughput', line=dict(color='orange')),
            row=2, col=2
        )
        
        fig_performance.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig_performance, use_container_width=True)
        
        # Performance summary
        st.subheader("📊 Performance Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_inference = np.mean(inference_times)
            st.metric("Avg Inference Time", f"{avg_inference:.1f} ms")
        
        with col2:
            avg_memory = np.mean(memory_usage)
            st.metric("Avg Memory Usage", f"{avg_memory:.1f} MB")
        
        with col3:
            avg_cpu = np.mean(cpu_usage)
            st.metric("Avg CPU Usage", f"{avg_cpu:.1f}%")
        
        with col4:
            avg_throughput = np.mean(throughput)
            st.metric("Avg Throughput", f"{avg_throughput:.1f} FPS")
    
    else:
        st.info("Start simulation to see performance metrics")

with tab4:
    st.header("📈 Analytics & Insights")
    
    # Model comparison
    st.subheader("🔬 Model Comparison")
    
    model_comparison_data = {
        'Model': ['Original', 'Quantized', 'Pruned', 'Distilled'],
        'Accuracy': [0.92, 0.91, 0.89, 0.88],
        'Size (MB)': [2.5, 0.8, 1.2, 0.6],
        'Inference Time (ms)': [25, 8, 12, 6],
        'Memory (MB)': [50, 20, 30, 15]
    }
    
    df_comparison = pd.DataFrame(model_comparison_data)
    
    # Accuracy vs Size scatter plot
    fig_comparison = px.scatter(
        df_comparison, 
        x='Size (MB)', 
        y='Accuracy',
        size='Inference Time (ms)',
        color='Model',
        title="Model Accuracy vs Size Trade-off",
        hover_data=['Memory (MB)']
    )
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    # Performance comparison table
    st.subheader("📊 Performance Comparison Table")
    st.dataframe(df_comparison, use_container_width=True)
    
    # Edge deployment recommendations
    st.subheader("💡 Edge Deployment Recommendations")
    
    if device_type == "MCU (ESP32)":
        st.warning("""
        **MCU Constraints Detected:**
        - Very limited RAM (320 MB)
        - High inference time (50 ms)
        - **Recommendation**: Use heavily quantized model or consider cloud inference
        """)
    elif device_type == "Raspberry Pi 4":
        st.info("""
        **Raspberry Pi 4 Capabilities:**
        - Good balance of performance and power consumption
        - **Recommendation**: Use quantized or pruned model for optimal performance
        """)
    elif device_type == "Jetson Nano":
        st.success("""
        **Jetson Nano Advantages:**
        - GPU acceleration available
        - **Recommendation**: Can handle original model or use GPU-optimized versions
        """)
    elif device_type == "Android Phone":
        st.info("""
        **Android Phone Capabilities:**
        - High-end mobile processor
        - **Recommendation**: Use quantized model optimized for mobile inference
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>Edge AI Inventory Management System - Research & Educational Demo</p>
    <p><strong>⚠️ NOT FOR SAFETY-CRITICAL USE</strong></p>
</div>
""", unsafe_allow_html=True)
