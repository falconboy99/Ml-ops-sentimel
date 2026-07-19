"""
MLOps Sentinel — Models Dashboard Page.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta

st.set_page_config(page_title="Models | MLOps Sentinel", page_icon="🤖", layout="wide")

st.markdown("# 🤖 Model Registry")
st.markdown("Browse registered models, versions, and training metadata.")

# Model overview
st.markdown("### Registered Models")

models = pd.DataFrame({
    "Model Name": ["sentinel-classifier"],
    "Status": ["🟢 Production"],
    "Version": ["v1"],
    "Accuracy": ["96.7%"],
    "F1 Score": ["95.5%"],
    "Registered": [datetime.now() - timedelta(days=5)],
    "Training Run": ["abc123def"],
})

st.dataframe(models, hide_index=True, use_container_width=True)

st.markdown("---")

# Version history
st.markdown("### Version History")

versions = pd.DataFrame({
    "Version": ["v1", "v0.2", "v0.1"],
    "Stage": ["🟢 Production", "📦 Archived", "📦 Archived"],
    "Accuracy": ["96.7%", "94.2%", "91.5%"],
    "F1 Score": ["95.5%", "93.1%", "89.8%"],
    "Created": [
        datetime.now() - timedelta(days=5),
        datetime.now() - timedelta(days=15),
        datetime.now() - timedelta(days=30),
    ],
    "Run ID": ["abc123", "def456", "ghi789"],
})

st.dataframe(versions, hide_index=True, use_container_width=True)

# Model actions
st.markdown("---")
st.markdown("### Model Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔄 Trigger Retraining", type="primary"):
        st.success("Retraining job queued successfully!")

with col2:
    if st.button("📊 Generate Report"):
        st.info("Monitoring report generation started...")

with col3:
    if st.button("🔍 Run Health Check"):
        st.success("Health check passed — all systems operational.")

# Training parameters
st.markdown("---")
st.markdown("### Current Model Training Parameters")

col1, col2 = st.columns(2)

with col1:
    st.json({
        "algorithm": "RandomForestClassifier",
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42,
        "test_size": 0.2,
    })

with col2:
    st.json({
        "n_train_samples": 120,
        "n_test_samples": 30,
        "n_features": 4,
        "training_duration": "2.3s",
        "mlflow_experiment": "sentinel-iris-classifier",
    })
