import streamlit as st
import pandas as pd
import requests

import os

API_URL = os.getenv("ADAPTIVE_AI_API_URL", "http://127.0.0.1:8001")

st.set_page_config(
    page_title="Adaptive AI | Evaluation Dashboard", page_icon="📊", layout="wide"
)

st.title("📊 Adaptive AI Evaluation Dashboard")
st.caption("Monitor model execution, agent performance and API reliability.")

if st.button("🔄 Refresh Dashboard"):
    st.rerun()


def fetch_data(endpoint):
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"Could not connect to Adaptive AI API: {error}")
        return None


summary = fetch_data("/metrics/summary")
agents = fetch_data("/metrics/breakdown/agent")
models = fetch_data("/metrics/breakdown/selected_model")
tasks = fetch_data("/metrics/breakdown/task")
recent = fetch_data("/metrics/recent?limit=100")


if summary is not None:

    st.subheader("Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Requests", summary["total_requests"])

    col2.metric("Success Rate", f'{summary["success_rate"]}%')

    col3.metric("Failed Requests", summary["failed_requests"])

    col4.metric("Average Latency", f'{summary["average_latency_ms"] / 1000:.2f}s')

    st.divider()

    st.subheader("Agent and Model Analytics")

    chart1, chart2 = st.columns(2)

    if agents is not None:
        with chart1:
            st.markdown("#### Agent Usage")

            agent_data = pd.DataFrame(agents["items"])

            if not agent_data.empty:
                st.bar_chart(agent_data.set_index("name")["count"])
            else:
                st.info("No agent executions recorded yet.")

    if models is not None:
        with chart2:
            st.markdown("#### Model Usage")

            model_data = pd.DataFrame(models["items"])

            if not model_data.empty:
                st.bar_chart(model_data.set_index("name")["count"])
            else:
                st.info("No model executions recorded yet.")

    st.divider()

    if tasks is not None:
        st.subheader("Task Distribution")

        task_data = pd.DataFrame(tasks["items"])

        if not task_data.empty:
            st.bar_chart(task_data.set_index("name")["count"])
        else:
            st.info("No task data available.")

    st.divider()

    st.subheader("Recent Execution History")

    if recent is not None:

        execution_data = pd.DataFrame(recent["executions"])

        if not execution_data.empty:

            execution_data["latency_seconds"] = (
                execution_data["latency_ms"] / 1000
            ).round(2)

            display_columns = [
                "timestamp",
                "task",
                "agent",
                "selected_model",
                "latency_seconds",
                "status",
                "source_count",
            ]

            st.dataframe(
                execution_data[display_columns],
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("No executions recorded yet.")

    st.caption("Metrics are retrieved from the Adaptive AI SQLite telemetry database.")
