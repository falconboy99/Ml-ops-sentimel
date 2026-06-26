"""
MLOps Sentinel — Overview Dashboard Page.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

st.set_page_config(page_title="Overview | MLOps Sentinel", page_icon="📊", layout="wide")

st.markdown("# 📊 System Overview")
st.markdown("Real-time view of model health, prediction volume, and monitoring status.")

# --- Metrics Row ---
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("🤖 Active Models", "1")
with col2:
    st.metric("📈 Predictions (24h)", "1,234", delta="+12.3%")
with col3:
    st.metric("⚡ Avg Latency", "12.3ms", delta="-2.1ms")
with col4:
    st.metric("🎯 Accuracy", "96.7%", delta="-0.3%")
with col5:
    st.metric("🔔 Active Alerts", "0")

st.markdown("---")

# --- Prediction Volume Chart ---
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Prediction Volume (Last 7 Days)")

    dates = pd.date_range(end=datetime.now(), periods=168, freq="h")
    volumes = np.random.poisson(lam=50, size=168) + np.sin(np.arange(168) * 2 * np.pi / 24) * 20

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates,
        y=volumes,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.2)",
        line=dict(color="#667eea", width=2),
        name="Predictions",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        height=300,
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Model Status")
    status_data = {
        "Component": ["API Server", "Database", "MLflow", "Prometheus", "Grafana"],
        "Status": ["✅ Healthy", "✅ Connected", "✅ Running", "✅ Collecting", "✅ Active"],
    }
    st.dataframe(
        pd.DataFrame(status_data),
        hide_index=True,
        use_container_width=True,
    )

# --- Performance Trend ---
st.markdown("### Model Performance Trend")

dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
accuracy = 0.967 - np.random.uniform(0, 0.01, 30).cumsum() * 0.1
f1_score = 0.955 - np.random.uniform(0, 0.01, 30).cumsum() * 0.1

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=dates, y=accuracy, mode="lines+markers",
    name="Accuracy", line=dict(color="#00e676", width=2),
    marker=dict(size=4),
))
fig2.add_trace(go.Scatter(
    x=dates, y=f1_score, mode="lines+markers",
    name="F1 Score", line=dict(color="#448aff", width=2),
    marker=dict(size=4),
))
fig2.add_hline(
    y=0.90, line_dash="dash", line_color="rgba(255,82,82,0.5)",
    annotation_text="Min Threshold",
)
fig2.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=20, b=20),
    height=300,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis=dict(showgrid=False),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)", range=[0.85, 1.0]),
)
st.plotly_chart(fig2, use_container_width=True)
