import os
import time
import json
import requests
import streamlit as st

API_URL = os.getenv("ADAPTIVE_AI_API_URL", "").strip()

if not API_URL:
    try:
        API_URL = st.secrets["ADAPTIVE_AI_API_URL"]
    except (KeyError, FileNotFoundError):
        API_URL = "http://127.0.0.1:8001"

API_URL = API_URL.rstrip("/")

st.set_page_config(page_title="Adaptive AI", page_icon="🤖", layout="wide")


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "selected_document_id" not in st.session_state:
    st.session_state.selected_document_id = None


# ---------------- API FUNCTIONS ----------------


def fetch_documents():
    try:
        response = requests.get(f"{API_URL}/documents", timeout=15)
        response.raise_for_status()
        st.session_state.documents = response.json().get("documents", [])
    except requests.RequestException as error:
        st.error(f"Could not load documents: {error}")


def upload_documents(files):
    for uploaded_file in files:
        try:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    },
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()

            st.success(
                f"Uploaded {result['filename']} "
                f"({result['pages']} pages, "
                f"{result['chunks']} chunks)"
            )

        except requests.RequestException as error:
            st.error(f"Upload failed for {uploaded_file.name}: {error}")


def ask_question(query, document_id=None, document_mode=False):
    payload = {
        "query": query,
        "document_mode": document_mode,
        "document_id": document_id if document_mode else None,
    }

    response = requests.post(
        f"{API_URL}/chat",
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


# ---------------- STREAMING FUNCTION ----------------


def normalize_research_sources(sources) -> list[dict]:
    """Normalize source entries into non-empty {title, url, body} dicts."""
    if not isinstance(sources, list):
        return []

    normalized = []
    seen_urls = set()

    for item in sources:
        if isinstance(item, str):
            raw_url = item.strip()
            raw_title = ""
            raw_body = ""
        elif isinstance(item, dict):
            raw_url = str(
                item.get("url") or item.get("href") or item.get("link") or ""
            ).strip()
            raw_title = str(item.get("title") or item.get("name") or "").strip()
            raw_body = str(
                item.get("body") or item.get("snippet") or item.get("summary") or ""
            ).strip()
        else:
            continue

        title = " ".join(raw_title.split())
        body = " ".join(raw_body.split())
        url = raw_url if raw_url.startswith(("http://", "https://")) else ""

        if not title and not url and not body:
            continue

        if url:
            if url in seen_urls:
                continue
            seen_urls.add(url)

        if not title:
            title = url or "Untitled source"

        normalized.append({"title": title, "url": url, "body": body})

    return normalized


def format_source_markdown(index: int, item: dict) -> str:
    """Format a normalized source item as a safe Markdown list entry."""
    title = str(item.get("title") or "").strip() or "Untitled source"
    url = str(item.get("url") or "").strip()

    safe_title = title.replace("[", "\\[").replace("]", "\\]")
    if url:
        safe_url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
        return f"{index}. [{safe_title}]({safe_url})"

    return f"{index}. {safe_title}"


def render_research_sources(sources):
    """Render the Research Sources expander with clickable links."""
    cleaned = normalize_research_sources(sources)
    if not cleaned:
        return

    with st.expander("🌐 Research Sources"):
        for index, item in enumerate(cleaned, start=1):
            st.markdown(format_source_markdown(index, item))
            if item.get("body"):
                st.caption(item["body"])


def stream_question(
    query,
    response_placeholder,
    document_id=None,
    document_mode=False,
):
    """
    Receive Server-Sent Events from FastAPI and progressively display tokens.
    Supports General, Coding, Research, Document and MCP Tool agents.
    """

    payload = {
        "query": query,
        "document_mode": document_mode,
        "document_id": document_id if document_mode else None,
    }

    start_time = time.perf_counter()

    response = requests.post(
        f"{API_URL}/chat/stream",
        json=payload,
        stream=True,
        timeout=(10, 300),
    )
    response.raise_for_status()

    answer = ""
    metadata = {}
    sources = []
    tool_details = None
    event_name = None

    try:
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                event_name = None
                continue

            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()

            elif line.startswith("data:"):
                data_text = line[len("data:") :].strip()
                data = json.loads(data_text)

                if event_name == "metadata":
                    metadata = data

                elif event_name == "sources":
                    sources = normalize_research_sources(data.get("sources", []))

                elif event_name == "tool_result":
                    tool_details = data

                elif event_name == "token":
                    answer += data.get("content", "")
                    response_placeholder.markdown(answer + "▌")

                elif event_name == "error":
                    raise RuntimeError(data.get("message", "Streaming failed"))

                elif event_name == "done":
                    break

    finally:
        response.close()

    elapsed_time = time.perf_counter() - start_time
    response_placeholder.markdown(answer)

    return {
        "response": answer,
        "agent": metadata.get("agent", "unknown"),
        "model": metadata.get("model", "unknown"),
        "task": metadata.get("task", "unknown"),
        "sources": sources,
        "tool_details": tool_details,
        "elapsed_time": elapsed_time,
    }


# ---------------- SIDEBAR ----------------

st.sidebar.title("📁 Document Manager")

if st.sidebar.button("🔄 Refresh Documents"):
    fetch_documents()

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if st.sidebar.button("Upload Selected PDFs", disabled=not uploaded_files):
    upload_documents(uploaded_files)
    fetch_documents()
    st.rerun()

if not st.session_state.documents:
    fetch_documents()

st.sidebar.divider()
st.sidebar.subheader("Your Documents")

documents = st.session_state.documents

selected_document_id = None
selected_document = None

if documents:
    document_options = {
        f"{doc['filename']} ({doc['pages']} pages) — "
        f"{doc['document_id'][:8]}": doc["document_id"]
        for doc in documents
    }

    labels = list(document_options.keys())
    selected_label = st.sidebar.selectbox(
        "Select a document",
        options=labels,
    )

    selected_document_id = document_options[selected_label]

    selected_document = next(
        doc for doc in documents if doc["document_id"] == selected_document_id
    )

    st.session_state.selected_document_id = selected_document_id
    st.sidebar.success(f"Selected: {selected_document['filename']}")

else:
    st.sidebar.info("Upload a PDF to get started.")


# ---------------- CHAT MODE ----------------

st.sidebar.divider()
st.sidebar.subheader("Chat Configuration")

chat_mode = st.sidebar.radio(
    "Choose Chat Mode",
    ["General AI / Research / Tools", "Document Q&A"],
    index=0,
)

document_mode = chat_mode == "Document Q&A"

if document_mode and not selected_document_id:
    st.sidebar.warning("Upload and select a PDF first.")

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()


# ---------------- MAIN DASHBOARD ----------------

st.title("🤖 Adaptive AI")
st.caption("Intelligent Model Selection & Multi-Agent Orchestration Platform")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Uploaded Documents", len(documents))

with col2:
    st.metric("Total Pages", sum(doc["pages"] for doc in documents))

with col3:
    st.metric("Total Chunks", sum(doc["chunks"] for doc in documents))

st.divider()

if document_mode:
    st.subheader("📄 Document Intelligence")

    if selected_document:
        st.write(f"Currently chatting with: **{selected_document['filename']}**")
    else:
        st.info("Select a PDF to start document chat.")
else:
    st.subheader("💬 General AI / Research / Tool Chat")
    st.info(
        "Ask questions, request live web research, write code, "
        "or perform calculations and time lookups with MCP tools."
    )


# ---------------- CHAT HISTORY ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("metadata"):
            st.caption(message["metadata"])

        if message.get("tool_details"):
            details = message["tool_details"]
            with st.expander("🛠️ MCP Tool Execution Details"):
                st.write(f"**Tool:** {details.get('tool', 'Unknown')}")
                st.write("**Tool output:**")
                st.code(
                    json.dumps(details.get("tool_result"), indent=2),
                    language="json",
                )

        if message.get("sources"):
            render_research_sources(message["sources"])


# ---------------- CHAT INPUT ----------------

query = st.chat_input("Ask Adaptive AI anything...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            if document_mode and not selected_document_id:
                st.error("Please select a PDF first.")

            else:
                with st.spinner("Connecting to Adaptive AI..."):
                    result = stream_question(
                        query=query,
                        response_placeholder=st.empty(),
                        document_id=selected_document_id,
                        document_mode=document_mode,
                    )

                answer = result["response"]
                sources = result.get("sources", [])
                tool_details = result.get("tool_details")
                elapsed_time = result["elapsed_time"]

                metadata = (
                    f"Agent: {result['agent']} "
                    f"| Model: {result['model']} "
                    f"| Task: {result['task']} "
                    f"| Response time: {elapsed_time:.2f}s"
                )

                st.caption(metadata)

                if tool_details:
                    with st.expander("🛠️ MCP Tool Execution Details"):
                        st.write(f"**Tool:** {tool_details.get('tool', 'Unknown')}")
                        st.write("**Tool output:**")
                        st.code(
                            json.dumps(
                                tool_details.get("tool_result"),
                                indent=2,
                            ),
                            language="json",
                        )

                if sources:
                    render_research_sources(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "metadata": metadata,
                        "sources": sources,
                        "tool_details": tool_details,
                    }
                )

        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
        ) as error:
            error_message = f"API request failed: {error}"
            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                }
            )
