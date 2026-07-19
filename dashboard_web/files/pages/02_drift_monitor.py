"""
MLOps Sentinel — Drift Monitor Dashboard Page.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title="Drift Monitor | MLOps Sentinel", page_icon="📈", layout="wide")

st.markdown("# 📈 Data Drift Monitor")
st.markdown("Track feature distribution changes between training and production data.")

# Controls
col1, col2, col3 = st.columns(3)
with col1:
    drift_type = st.selectbox("Drift Type", ["Data Drift", "Concept Drift", "Target Drift"])
with col2:
    time_window = st.selectbox("Time Window", ["Last 24h", "Last 7 Days", "Last 30 Days"])
with col3:
    threshold = st.slider("Drift Threshold", 0.05, 0.50, 0.15, 0.05)

st.markdown("---")

# Overall Drift Score
features = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
drift_scores = [0.042, 0.128, 0.067, 0.031]
is_drifted = [s > threshold for s in drift_scores]
overall_score = np.mean(drift_scores)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        "Overall Drift Score",
        f"{overall_score:.3f}",
        delta=f"Threshold: {threshold}",
        delta_color="inverse" if overall_score > threshold else "normal",
    )
with col2:
    n_drifted = sum(is_drifted)
    st.metric("Drifted Features", f"{n_drifted}/{len(features)}")
with col3:
    status = "🔴 Drift Detected" if overall_score > threshold else "✅ No Drift"
    st.metric("Status", status)

st.markdown("---")

# Per-Feature Drift Scores Bar Chart
st.markdown("### Per-Feature Drift Scores")

colors = ["#ff5252" if d else "#00e676" for d in is_drifted]

fig = go.Figure()
fig.add_trace(go.Bar(
    x=features,
    y=drift_scores,
    marker_color=colors,
    text=[f"{s:.3f}" for s in drift_scores],
    textposition="outside",
))
fig.add_hline(
    y=threshold, line_dash="dash", line_color="#ffd740",
    annotation_text=f"Threshold ({threshold})",
)
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=20, b=20),
    height=350,
    yaxis=dict(title="Drift Score", range=[0, max(drift_scores) * 1.3]),
    xaxis=dict(title="Feature"),
)
st.plotly_chart(fig, use_container_width=True)

# Feature Distribution Comparison
st.markdown("### Feature Distribution Comparison")

selected_feature = st.selectbox("Select Feature", features)

col1, col2 = st.columns(2)

np.random.seed(42)
ref_data = np.random.normal(5.84, 0.83, 500)
cur_data = np.random.normal(5.84 + 0.1, 0.83, 500)

with col1:
    st.markdown("**Reference (Training)**")
    fig_ref = go.Figure()
    fig_ref.add_trace(go.Histogram(
        x=ref_data, nbinsx=30,
        marker_color="rgba(102, 126, 234, 0.6)",
        name="Reference",
    ))
    fig_ref.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=20, r=20, t=10, b=20),
    )
    st.plotly_chart(fig_ref, use_container_width=True)

with col2:
    st.markdown("**Current (Production)**")
    fig_cur = go.Figure()
    fig_cur.add_trace(go.Histogram(
        x=cur_data, nbinsx=30,
        marker_color="rgba(118, 75, 162, 0.6)",
        name="Current",
    ))
    fig_cur.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=20, r=20, t=10, b=20),
    )
    st.plotly_chart(fig_cur, use_container_width=True)

# Drift Timeline
st.markdown("### Drift Score Timeline")

dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
timeline_scores = np.clip(np.random.normal(0.08, 0.04, 30).cumsum() * 0.01 + 0.05, 0, 0.5)

fig_timeline = go.Figure()
fig_timeline.add_trace(go.Scatter(
    x=dates, y=timeline_scores,
    mode="lines+markers",
    fill="tozeroy",
    fillcolor="rgba(102, 126, 234, 0.1)",
    line=dict(color="#667eea", width=2),
    marker=dict(size=5),
    name="Drift Score",
))
fig_timeline.add_hline(
    y=threshold, line_dash="dash", line_color="#ff5252",
    annotation_text="Alert Threshold",
)
fig_timeline.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=300,
    margin=dict(l=20, r=20, t=20, b=20),
    yaxis=dict(title="Drift Score", range=[0, 0.5]),
)
st.plotly_chart(fig_timeline, use_container_width=True)
