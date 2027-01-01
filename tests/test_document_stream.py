from app.agents.document_agent import stream_document_agent


def test_document_agent_stream():
    # Replace this with an actual document ID
    document_id = "31c621f8-66a1-4c77-a5c4-d3bc61c464b3"

    query = "Summarize the important placement policies and eligibility criteria."

    answer = ""

    for token in stream_document_agent(query, document_id):
        print(token, end="", flush=True)
        answer += token

    assert len(answer) > 0
