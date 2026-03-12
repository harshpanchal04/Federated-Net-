"""Streamlit Observability Dashboard for FedNet.

This module provides a real-time visualization of the Global Model's
performance across Federated Averaging communication rounds.

It reads the CSV log file generated continuously by the FastAPI
Aggregator (`server/app.py`).

Usage
-----
Run via Streamlit from the project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st

# ---- Configuration ---------------------------------------------------------
METRICS_FILE = "logs/metrics.csv"
REFRESH_RATE_SEC = 2.0

st.set_page_config(
    page_title="FedNet Global Aggregation Dashboard",
    page_icon="🌐",
    layout="wide",
)

st.title("🌐 FedNet: Global Aggregation Dashboard")
st.markdown("Real-time monitoring of the Differential Privacy Federated Learning system.")

st.sidebar.header("Controls")
auto_refresh = st.sidebar.checkbox("Auto-Refresh Data", value=True)
if st.sidebar.button("Manual Refresh"):
    st.rerun()

# ---- Fault Tolerant File Read ----------------------------------------------
if not os.path.exists(METRICS_FILE):
    st.info(
        f"⏳ Waiting for Server...\n\n"
        f"The telemetry file `{METRICS_FILE}` does not exist yet. "
        f"Please start the FastAPI Server and the Edge Workers."
    )
elif os.path.getsize(METRICS_FILE) == 0:
    st.warning(f"File `{METRICS_FILE}` exists but is empty. Waiting for Round 0.")
else:
    try:
        # Load the CSV
        df = pd.read_csv(METRICS_FILE)

        if df.empty:
            st.warning("No data points recorded yet.")
        else:
            # Display Key Metrics
            latest_round = df["round"].iloc[-1]
            latest_acc = df["accuracy"].iloc[-1]
            latest_loss = df["loss"].iloc[-1]

            col1, col2, col3 = st.columns(3)
            col1.metric("Current Round", f"{int(latest_round)}")
            col2.metric("Global Accuracy", f"{latest_acc:.2f}%")
            col3.metric("Global Loss", f"{latest_loss:.4f}")

            st.divider()

            # Display Charts
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("Global Test Accuracy Progression")
                st.line_chart(df.set_index("round")["accuracy"], color="#00ff00")

            with chart_col2:
                st.subheader("Global Test Loss Degradation")
                st.line_chart(df.set_index("round")["loss"], color="#ff0000")

            st.divider()

            # Display Raw Data Table
            with st.expander("Show Raw Data Table"):
                st.dataframe(df.style.highlight_max(axis=0, subset=["accuracy"]))

    except pd.errors.EmptyDataError:
        st.warning("The log file is currently updating. Please wait...")
    except Exception as e:
        st.error(f"Error reading telemetry: {e}")

# ---- Auto Refresh Loop -----------------------------------------------------
if auto_refresh:
    time.sleep(REFRESH_RATE_SEC)
    st.rerun()
