
from app.agents.coding_agent import stream_coding_agent


def test_coding_agent_stream():
    query = "Write a Python function to reverse a string."

    answer = ""

    for token in stream_coding_agent(query):
        print(token, end="", flush=True)
        answer += token

    assert len(answer) > 0
