"""
MLOps Sentinel — Streamlit Dashboard.

Multi-page monitoring dashboard with dark theme, real-time updates,
and interactive visualizations.
"""

import streamlit as st

# Page config must be first Streamlit command
st.set_page_config(
    page_title="MLOps Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium dark theme
st.markdown("""
<style>
    /* Global Dark Theme */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 16px;
        backdrop-filter: blur(10px);
    }

    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    /* Headers */
    h1 {
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }

    /* Cards */
    .sentinel-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 24px;
        margin: 8px 0;
        backdrop-filter: blur(10px);
    }

    .status-healthy { color: #00e676; }
    .status-warning { color: #ffd740; }
    .status-critical { color: #ff5252; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.05);
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def main() -> None:
    """Main dashboard application."""
    # Sidebar
    with st.sidebar:
        st.markdown("# 🛡️ MLOps Sentinel")
        st.markdown("---")
        st.markdown("### Navigation")
        st.markdown("""
        Use the sidebar pages to navigate:
        - 📊 **Overview** — System health
        - 📈 **Drift Monitor** — Data drift
        - 🎯 **Performance** — Model metrics
        - 🔍 **Explainability** — SHAP
        - 🔔 **Alerts** — Alert history
        - 🤖 **Models** — Registry
        """)

        st.markdown("---")
        st.markdown("### Configuration")

        api_url = st.text_input(
            "API Base URL",
            value="http://localhost:8000",
            key="api_url",
        )

        refresh_rate = st.selectbox(
            "Auto-Refresh",
            options=[0, 10, 30, 60],
            format_func=lambda x: "Off" if x == 0 else f"Every {x}s",
            index=0,
        )

        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; opacity: 0.5; font-size: 12px;'>"
            "MLOps Sentinel v1.0.0<br/>Real-Time ML Monitoring"
            "</div>",
            unsafe_allow_html=True,
        )

    # Main content
    st.markdown("# 🛡️ MLOps Sentinel Dashboard")
    st.markdown("##### Real-Time ML Model Monitoring Platform")

    # Quick overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Models", "1", delta="0")
    with col2:
        st.metric("Predictions (24h)", "1,234", delta="+12%")
    with col3:
        st.metric("Drift Status", "✅ Normal", delta="No drift")
    with col4:
        st.metric("Active Alerts", "0", delta="0")

    st.markdown("---")

    st.info(
        "👈 Use the **sidebar pages** to explore drift monitoring, "
        "performance tracking, SHAP explainability, and more."
    )

    # System status cards
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏥 System Health")
        st.markdown("""
        <div class="sentinel-card">
            <p><span class="status-healthy">●</span> API Server — <strong>Healthy</strong></p>
            <p><span class="status-healthy">●</span> Database — <strong>Connected</strong></p>
            <p><span class="status-healthy">●</span> MLflow — <strong>Running</strong></p>
            <p><span class="status-healthy">●</span> Prometheus — <strong>Collecting</strong></p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 📊 Quick Stats")
        st.markdown("""
        <div class="sentinel-card">
            <p>📈 Avg Latency: <strong>12.3ms</strong></p>
            <p>🎯 Current Accuracy: <strong>96.7%</strong></p>
            <p>📉 Drift Score: <strong>0.042</strong></p>
            <p>🔄 Last Retrain: <strong>2 days ago</strong></p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
