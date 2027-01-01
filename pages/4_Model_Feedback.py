import streamlit as st

from app.monitoring.feedback import (
    record_feedback,
    get_feedback_summary,
    get_feedback_history,
)

st.set_page_config(
    page_title="Model Feedback | Adaptive AI",
    page_icon="⭐",
    layout="wide",
)

st.title("⭐ Model Quality & User Feedback")
st.caption("Collect human feedback to evaluate model response quality.")

# ---------------- FEEDBACK FORM ----------------

st.subheader("Submit Response Feedback")

with st.form("model_feedback_form"):

    model = st.selectbox("Model", ["qwen", "gemini"])

    task = st.selectbox(
        "Task",
        [
            "general_qa",
            "reasoning",
            "coding",
            "summarization",
            "research",
            "document",
        ],
    )

    rating = st.slider(
        "Rate the response quality",
        min_value=1,
        max_value=5,
        value=4,
        help="1 = Very poor, 5 = Excellent",
    )

    comment = st.text_area(
        "Feedback comment", placeholder="Was the answer correct, relevant and useful?"
    )

    submitted = st.form_submit_button("Submit Feedback", type="primary")

    if submitted:

        try:
            record_feedback(
                model=model,
                task=task,
                rating=rating,
                comment=comment,
            )

            st.success("Feedback saved successfully!")
            st.rerun()

        except Exception as error:
            st.error(f"Could not save feedback: {error}")


# ---------------- FEEDBACK SUMMARY ----------------

st.divider()
st.subheader("Model Quality Summary")

summary = get_feedback_summary()

if summary:

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Average Quality Ratings")

    for item in summary:

        st.write(
            f"**{item['model'].upper()} — "
            f"{item['task'].replace('_', ' ').title()}**"
        )

        st.progress(item["average_rating"] / 5)

        st.caption(
            f"Average rating: {item['average_rating']}/5 "
            f"({item['total_ratings']} ratings)"
        )

else:

    st.info("No feedback has been submitted yet.")


# ---------------- FEEDBACK HISTORY ----------------

st.divider()
st.subheader("Recent Feedback")

history = get_feedback_history()

if history:

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info("Feedback history is empty.")
