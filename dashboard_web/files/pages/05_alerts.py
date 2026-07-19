"""
MLOps Sentinel — Alerts Dashboard Page.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime, timedelta

st.set_page_config(page_title="Alerts | MLOps Sentinel", page_icon="🔔", layout="wide")

st.markdown("# 🔔 Alert Management")
st.markdown("Monitor, acknowledge, and resolve model alerts.")

# Alert stats
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🚨 Critical", "0")
with col2:
    st.metric("⚠️ Warning", "2")
with col3:
    st.metric("ℹ️ Info", "5")
with col4:
    st.metric("✅ Resolved (7d)", "12")

st.markdown("---")

# Filters
col1, col2, col3 = st.columns(3)
with col1:
    severity_filter = st.selectbox("Severity", ["All", "Critical", "Warning", "Info"])
with col2:
    status_filter = st.selectbox("Status", ["All", "Triggered", "Acknowledged", "Resolved"])
with col3:
    type_filter = st.selectbox("Type", ["All", "Drift", "Performance", "Data Quality", "System"])

# Alert timeline
st.markdown("### Alert Timeline")

alerts_data = pd.DataFrame({
    "Time": [
        datetime.now() - timedelta(hours=2),
        datetime.now() - timedelta(hours=5),
        datetime.now() - timedelta(days=1),
        datetime.now() - timedelta(days=2),
        datetime.now() - timedelta(days=3),
    ],
    "Type": ["Data Quality", "Drift", "Performance", "Drift", "System"],
    "Severity": ["⚠️ Warning", "⚠️ Warning", "ℹ️ Info", "⚠️ Warning", "ℹ️ Info"],
    "Message": [
        "Missing values detected in feature 'sepal_width' (2.3%)",
        "Data drift score 0.18 exceeds threshold 0.15",
        "Accuracy decreased from 96.7% to 95.2%",
        "Feature 'petal_length' distribution shifted",
        "Prediction latency P95 above 50ms",
    ],
    "Status": ["Triggered", "Acknowledged", "Resolved", "Resolved", "Resolved"],
})

for _, alert in alerts_data.iterrows():
    with st.expander(f"{alert['Severity']} | {alert['Type']} — {alert['Time'].strftime('%Y-%m-%d %H:%M')}"):
        st.markdown(f"**Message:** {alert['Message']}")
        st.markdown(f"**Status:** {alert['Status']}")

        col1, col2, col3 = st.columns(3)
        with col1:
            if alert["Status"] == "Triggered":
                st.button("✅ Acknowledge", key=f"ack_{alert['Time']}")
        with col2:
            if alert["Status"] in ["Triggered", "Acknowledged"]:
                st.button("🔇 Resolve", key=f"res_{alert['Time']}")
        with col3:
            st.button("🔍 Details", key=f"det_{alert['Time']}")

# Alert history chart
st.markdown("### Alert Frequency (Last 30 Days)")

dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
critical = [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
warning = [1, 0, 2, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]
info = [2, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]

fig = go.Figure()
fig.add_trace(go.Bar(x=dates, y=critical, name="Critical", marker_color="#ff5252"))
fig.add_trace(go.Bar(x=dates, y=warning, name="Warning", marker_color="#ffd740"))
fig.add_trace(go.Bar(x=dates, y=info, name="Info", marker_color="#448aff"))
fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    barmode="stack",
    height=300,
    margin=dict(l=20, r=20, t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
st.plotly_chart(fig, use_container_width=True)
