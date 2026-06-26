"""
MLOps Sentinel — Performance Dashboard Page.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title="Performance | MLOps Sentinel", page_icon="🎯", layout="wide")

st.markdown("# 🎯 Model Performance")
st.markdown("Track classification metrics, latency, and degradation over time.")

# Metric cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Accuracy", "96.7%", delta="-0.3%", delta_color="inverse")
with col2:
    st.metric("Precision", "95.2%", delta="-0.5%", delta_color="inverse")
with col3:
    st.metric("Recall", "94.8%", delta="+0.2%")
with col4:
    st.metric("F1 Score", "95.5%", delta="-0.1%", delta_color="inverse")

st.markdown("---")

# Performance over time
st.markdown("### Performance Metrics Over Time")

dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
np.random.seed(42)

metrics_data = {
    "Accuracy": 0.967 + np.random.normal(0, 0.005, 30).cumsum() * 0.01,
    "Precision": 0.952 + np.random.normal(0, 0.005, 30).cumsum() * 0.01,
    "Recall": 0.948 + np.random.normal(0, 0.005, 30).cumsum() * 0.01,
    "F1 Score": 0.955 + np.random.normal(0, 0.005, 30).cumsum() * 0.01,
}

selected_metrics = st.multiselect(
    "Select Metrics",
    list(metrics_data.keys()),
    default=["Accuracy", "F1 Score"],
)

colors = {"Accuracy": "#00e676", "Precision": "#448aff", "Recall": "#ffd740", "F1 Score": "#e040fb"}

fig = go.Figure()
for metric in selected_metrics:
    fig.add_trace(go.Scatter(
        x=dates, y=np.clip(metrics_data[metric], 0.85, 1.0),
        mode="lines+markers",
        name=metric,
        line=dict(color=colors.get(metric, "#ffffff"), width=2),
        marker=dict(size=4),
    ))

fig.add_hline(y=0.90, line_dash="dash", line_color="rgba(255,82,82,0.5)",
              annotation_text="Min Threshold (90%)")
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=400,
    margin=dict(l=20, r=20, t=20, b=20),
    yaxis=dict(range=[0.85, 1.0], title="Score"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig, use_container_width=True)

# Latency distribution
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Prediction Latency Distribution")
    latencies = np.random.lognormal(mean=2.5, sigma=0.5, size=1000)
    fig_lat = go.Figure()
    fig_lat.add_trace(go.Histogram(
        x=latencies, nbinsx=50,
        marker_color="rgba(102, 126, 234, 0.6)",
    ))
    fig_lat.add_vline(x=np.percentile(latencies, 95), line_dash="dash",
                      line_color="#ff5252", annotation_text="P95")
    fig_lat.add_vline(x=np.percentile(latencies, 50), line_dash="dash",
                      line_color="#00e676", annotation_text="P50")
    fig_lat.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        xaxis=dict(title="Latency (ms)"),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_lat, use_container_width=True)

with col2:
    st.markdown("### Confusion Matrix")
    cm = np.array([[48, 1, 0], [2, 45, 1], [0, 1, 47]])
    labels = ["Setosa", "Versicolor", "Virginica"]

    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0, "#1a1a2e"], [1, "#667eea"]],
        text=cm, texttemplate="%{text}",
        textfont=dict(size=16, color="white"),
    ))
    fig_cm.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        xaxis=dict(title="Predicted"),
        yaxis=dict(title="Actual"),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_cm, use_container_width=True)
