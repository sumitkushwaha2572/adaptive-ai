import streamlit as st

from app.monitoring.benchmark import (
    run_benchmark,
    get_benchmark_summary,
    get_benchmark_history,
)

st.set_page_config(
    page_title="Model Benchmarking | Adaptive AI",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Model Benchmarking")
st.caption("Compare model performance across different AI tasks.")

# ---------------- RUN BENCHMARK ----------------

st.subheader("Run Benchmark")

st.warning(
    "Running benchmarks sends real requests to Gemini and Ollama. "
    "Cloud API usage and response times may vary."
)

if st.button("▶ Run New Benchmark", type="primary"):

    with st.spinner("Running model benchmarks..."):

        results = run_benchmark()

    successful = sum(1 for result in results if result["status"] == "success")

    st.success(
        f"Benchmark completed: {successful}/{len(results)} " "successful responses."
    )

    st.rerun()


# ---------------- SUMMARY ----------------

st.divider()
st.subheader("Performance Summary")

summary = get_benchmark_summary()

if not summary:

    st.info("No benchmark data available. Run your first benchmark.")

else:

    total_runs = sum(item["total_runs"] for item in summary)

    successful_runs = sum(item["successful_runs"] for item in summary)

    overall_success = successful_runs / total_runs * 100 if total_runs else 0

    average_latency = (
        sum(item["average_latency_ms"] * item["total_runs"] for item in summary)
        / total_runs
        if total_runs
        else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Benchmark Runs", total_runs)
    col2.metric("Overall Success Rate", f"{overall_success:.1f}%")
    col3.metric("Average Latency", f"{average_latency / 1000:.2f} sec")

    # ---------------- DETAILED RESULTS ----------------

    st.divider()
    st.subheader("Model vs Task Comparison")

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    # ---------------- LATENCY CHART ----------------

    st.subheader("Average Latency Comparison")

    latency_data = {}

    for item in summary:
        task = item["task"]
        model = item["model"]

        latency_data.setdefault(task, {})
        latency_data[task][model] = item["average_latency_ms"] / 1000

    st.caption("Latency in seconds. Lower is faster.")

    for task, model_values in latency_data.items():

        st.markdown(f"**{task.replace('_', ' ').title()}**")

        st.bar_chart(
            model_values,
            horizontal=True,
        )

    # ---------------- SUCCESS RATE ----------------

    st.divider()
    st.subheader("Model Reliability")

    for item in summary:

        success_rate = (
            item["successful_runs"] / item["total_runs"] * 100
            if item["total_runs"]
            else 0
        )

        st.write(
            f"**{item['model'].upper()} — "
            f"{item['task'].replace('_', ' ').title()}**"
        )

        st.progress(success_rate / 100)

        st.caption(
            f"{success_rate:.1f}% success rate "
            f"({item['successful_runs']}/{item['total_runs']} runs)"
        )

    # ---------------- TOKEN USAGE ----------------

    st.divider()
    st.subheader("Token Usage")

    st.dataframe(
        [
            {
                "Model": item["model"],
                "Task": item["task"],
                "Average Tokens": item["average_token_usage"],
            }
            for item in summary
        ],
        use_container_width=True,
        hide_index=True,
    )


# ---------------- HISTORY ----------------

st.divider()
st.subheader("Recent Benchmark History")

history = get_benchmark_history(limit=50)

if history:

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info("No benchmark history available.")
