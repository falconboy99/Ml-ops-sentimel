"""
MLOps Sentinel — Explainability Dashboard Page.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Explainability | MLOps Sentinel", page_icon="🔍", layout="wide")

st.markdown("# 🔍 Model Explainability (SHAP)")
st.markdown("Understand model decisions with SHAP feature attributions.")

# Feature importance
st.markdown("### Global Feature Importance")

features = ["petal_length_cm", "petal_width_cm", "sepal_length_cm", "sepal_width_cm"]
importance = [0.45, 0.35, 0.12, 0.08]

fig = go.Figure()
fig.add_trace(go.Bar(
    y=features[::-1],
    x=importance[::-1],
    orientation="h",
    marker=dict(
        color=importance[::-1],
        colorscale=[[0, "#764ba2"], [1, "#667eea"]],
    ),
    text=[f"{v:.3f}" for v in importance[::-1]],
    textposition="outside",
))
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=250,
    margin=dict(l=20, r=60, t=20, b=20),
    xaxis=dict(title="Mean |SHAP Value|"),
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Single prediction explanation
st.markdown("### Single Prediction Explanation")

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("**Input Features:**")
    sl = st.number_input("Sepal Length", value=5.1, step=0.1)
    sw = st.number_input("Sepal Width", value=3.5, step=0.1)
    pl = st.number_input("Petal Length", value=1.4, step=0.1)
    pw = st.number_input("Petal Width", value=0.2, step=0.1)

    if st.button("🔍 Explain Prediction", type="primary"):
        st.success("Prediction: **Setosa** (98.7%)")

with col2:
    st.markdown("**SHAP Waterfall Plot**")

    # Simulated SHAP waterfall
    shap_values = [0.15, -0.05, 0.35, 0.25]
    base_value = 0.33

    fig_waterfall = go.Figure()

    cumulative = base_value
    for i, (feat, val) in enumerate(zip(features, shap_values)):
        fig_waterfall.add_trace(go.Bar(
            x=[val],
            y=[feat],
            orientation="h",
            marker_color="#00e676" if val > 0 else "#ff5252",
            showlegend=False,
            text=[f"{val:+.3f}"],
            textposition="outside",
        ))

    fig_waterfall.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=20, r=60, t=20, b=20),
        xaxis=dict(title="SHAP Value (impact on prediction)"),
        barmode="relative",
    )
    st.plotly_chart(fig_waterfall, use_container_width=True)

# Feature importance over time
st.markdown("---")
st.markdown("### Feature Importance Stability")

import pandas as pd
from datetime import datetime, timedelta

dates = pd.date_range(end=datetime.now(), periods=14, freq="D")
np.random.seed(42)

fig_stability = go.Figure()
colors = ["#667eea", "#764ba2", "#00e676", "#ffd740"]
for i, feat in enumerate(features):
    base = importance[i]
    trend = base + np.random.normal(0, 0.02, len(dates)).cumsum() * 0.1
    fig_stability.add_trace(go.Scatter(
        x=dates, y=np.clip(trend, 0, 1),
        mode="lines+markers",
        name=feat,
        line=dict(color=colors[i], width=2),
        marker=dict(size=4),
    ))

fig_stability.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=300,
    margin=dict(l=20, r=20, t=20, b=20),
    yaxis=dict(title="Feature Importance"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig_stability, use_container_width=True)
