import json
import os
import re
import logging
import time

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agents.supervisor import run_supervisor
from app.agents.coding_agent import stream_coding_agent
from app.agents.research_agent import search_web, stream_research_agent
from app.agents.document_agent import stream_document_agent
from app.agents.tool_agent import tool_agent

from app.router.task_classifier import classify_task
from app.router.model_router import select_model
from app.router.executor import stream_query
from app.models.provider_factory import is_local_ollama_enabled

from app.rag.pipeline import ingest_document

from app.monitoring.telemetry import (
    record_execution,
    get_summary,
    get_breakdown,
    get_recent_executions,
)

from app.guardrails.input_guardrails import validate_input
from app.guardrails.output_guardrails import validate_agent_result

# ---------------- LOGGING ----------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("adaptive_ai")


# ---------------- FASTAPI APP ----------------

app = FastAPI(
    title="Adaptive AI API",
    description="Intelligent model selection and multi-agent orchestration",
    version="2.7.0",
)


DOCUMENT_DIR = Path("data/documents")
MANIFEST_PATH = DOCUMENT_DIR / "manifest.json"


def get_document_dir() -> Path:
    """Resolve the document storage directory from environment or default."""
    explicit = os.getenv("DOCUMENT_DIR")
    if explicit:
        return Path(explicit)

    data_dir = os.getenv("DATA_DIR")
    if data_dir:
        return Path(data_dir) / "documents"

    return DOCUMENT_DIR


def get_manifest_path() -> Path:
    return get_document_dir() / "manifest.json"


# ---------------- REQUEST MODEL ----------------


class ChatRequest(BaseModel):
    query: str
    document_id: str | None = None
    document_mode: bool = False


# ---------------- INPUT GUARDRAILS ----------------


def check_input(query: str):
    validation = validate_input(query)

    if not validation["valid"]:
        raise HTTPException(
            status_code=400,
            detail=validation["message"],
        )


# ---------------- DOCUMENT FUNCTIONS ----------------


def load_manifest():
    doc_dir = get_document_dir()
    manifest_path = get_manifest_path()
    doc_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        return []

    try:
        raw = manifest_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        raise HTTPException(
            status_code=500,
            detail="Could not read the document manifest.",
        )


def save_manifest(documents):
    doc_dir = get_document_dir()
    manifest_path = get_manifest_path()
    doc_dir.mkdir(parents=True, exist_ok=True)

    temp_path = manifest_path.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4)
    os.replace(temp_path, manifest_path)


def validate_document(request: ChatRequest):
    if not request.document_mode:
        return

    if not request.document_id:
        raise HTTPException(
            status_code=400,
            detail="Select a document before asking a document question.",
        )

    documents = load_manifest()

    if not any(item["document_id"] == request.document_id for item in documents):
        raise HTTPException(
            status_code=404,
            detail="Selected document was not found.",
        )


# ---------------- HOME ----------------


@app.get("/")
def home():
    return {
        "message": "Welcome to Adaptive AI API",
        "version": "2.7.0",
    }


# ---------------- HEALTH ----------------


@app.get("/health")
def health():
    return {"status": "healthy"}


# ---------------- TELEMETRY ----------------


@app.get("/metrics/summary")
def metrics_summary():
    return get_summary()


@app.get("/metrics/breakdown/{dimension}")
def metrics_breakdown(dimension: str):
    try:
        return {"items": get_breakdown(dimension)}
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


@app.get("/metrics/recent")
def metrics_recent(limit: int = 50):
    if limit < 1 or limit > 200:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 200.",
        )

    return {"executions": get_recent_executions(limit)}


# ---------------- DOCUMENT LIST ----------------


@app.get("/documents")
def list_documents():
    return {"documents": load_manifest()}


# ---------------- PDF UPLOAD ----------------


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed.",
        )

    content = await file.read()

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid PDF.",
        )

    safe_name = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        Path(file.filename).name,
    )

    doc_dir = get_document_dir()
    file_path = doc_dir / f"{uuid4()}_{safe_name}"
    doc_dir.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(content)

    try:
        result = ingest_document(str(file_path))

        entry = {
            "document_id": result["document_id"],
            "filename": safe_name,
            "pages": result["pages"],
            "chunks": result["chunks"],
        }

        documents = load_manifest()
        documents.append(entry)
        save_manifest(documents)

        return {
            "success": True,
            "message": "PDF uploaded and indexed successfully.",
            **entry,
        }

    except Exception as error:
        if file_path.exists():
            file_path.unlink()

        logger.exception("PDF processing failed")

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {type(error).__name__}: {error}",
        )


# ---------------- NORMAL CHAT ----------------


@app.post("/chat")
def chat(request: ChatRequest):
    check_input(request.query)
    validate_document(request)

    start_time = time.perf_counter()

    status = "failed"
    error_type = None
    source_count = 0
    task = "unknown"
    agent_name = "supervisor"
    selected_model = None
    actual_model = None

    try:
        result = run_supervisor(
            query=request.query,
            document_mode=request.document_mode,
            document_id=request.document_id,
        )

        agent_result = result.get("result", {}) or {}
        decision = result.get("decision", {}) or {}

        task = result.get("task", "unknown")
        agent_name = agent_result.get(
            "agent",
            result.get("agent", "supervisor"),
        )

        selected_model = (
            decision.get("selected_model")
            or agent_result.get("selected_model")
            or agent_result.get("model")
        )

        actual_model = (
            agent_result.get("actual_model")
            or agent_result.get("model")
            or selected_model
        )

        sources = agent_result.get("sources", []) or []
        source_count = len(sources)

        validation = validate_agent_result(agent_result)

        if not validation["valid"]:
            logger.error(
                "Output validation failed: %s",
                validation["message"],
            )

            raise HTTPException(
                status_code=502,
                detail=validation["message"],
            )

        # Respect the agent's success flag when it provides one.
        # Agents without an explicit flag are treated as successful
        # if they reach this point without raising an exception.
        agent_success = agent_result.get("success", True)
        status = "success" if agent_success else "failed"

        return {
            "success": agent_success,
            "task": task,
            "decision": decision,
            "agent": agent_name,
            "model": actual_model,
            "selected_model": selected_model,
            "actual_model": actual_model,
            "tool": agent_result.get("tool"),
            "tool_result": agent_result.get("tool_result"),
            "response": agent_result.get("response", ""),
            "sources": sources,
        }

    except HTTPException as error:
        error_type = f"HTTPException_{error.status_code}"
        raise

    except Exception as error:
        error_type = type(error).__name__

        logger.exception("Normal chat request failed")

        raise HTTPException(
            status_code=500,
            detail=f"Request failed: {type(error).__name__}: {error}",
        )

    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000

        record_execution(
            task=task,
            agent=agent_name,
            selected_model=selected_model,
            actual_model=actual_model,
            latency_ms=latency_ms,
            status=status,
            error_type=error_type,
            source_count=source_count,
            query=request.query,
        )

        logger.info(
            "Chat telemetry recorded | task=%s | agent=%s | "
            "selected=%s | actual=%s | status=%s | latency=%.2fms",
            task,
            agent_name,
            selected_model,
            actual_model,
            status,
            latency_ms,
        )


# ---------------- STREAMING CHAT ----------------


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    check_input(request.query)
    validate_document(request)

    # ---------------- ROUTING ----------------

    decision = None
    local_enabled = is_local_ollama_enabled()

    if request.document_mode:
        task = "document"
        agent_name = "document_agent"
        selected_model = "qwen" if local_enabled else "groq"
        decision = {
            "task": task,
            "selected_model": selected_model,
            "prefer_local": local_enabled,
            "allow_cloud": True,
        }

    else:
        task = classify_task(request.query)

        if task == "research":
            agent_name = "research_agent"
            decision = select_model(request.query)
            selected_model = decision["selected_model"]

        elif task == "tool":
            agent_name = "tool_agent"
            selected_model = "qwen" if local_enabled else "groq"

        else:
            decision = select_model(request.query)
            selected_model = decision["selected_model"]

            if task == "coding":
                agent_name = "coding_agent"
            else:
                agent_name = "general_agent"

    # ---------------- SSE GENERATOR ----------------

    def generate():
        start_time = time.perf_counter()

        status = "failed"
        error_type = None
        source_count = 0

        try:
            logger.info(
                "Starting stream | task=%s | agent=%s | model=%s",
                task,
                agent_name,
                selected_model,
            )

            metadata = {
                "task": task,
                "agent": agent_name,
                "model": selected_model,
            }

            yield ("event: metadata\n" f"data: {json.dumps(metadata)}\n\n")

            # DOCUMENT AGENT
            if request.document_mode:
                for token in stream_document_agent(
                    request.query,
                    request.document_id,
                    decision=decision,
                ):
                    yield (
                        "event: token\n" f"data: {json.dumps({'content': token})}\n\n"
                    )

            # RESEARCH AGENT
            elif task == "research":
                search_results = search_web(request.query)

                if not search_results:
                    raise RuntimeError("Live web search could not retrieve results.")

                source_count = len(search_results)

                yield (
                    "event: sources\n"
                    f"data: {json.dumps({'sources': search_results})}\n\n"
                )

                for token in stream_research_agent(
                    request.query,
                    search_results,
                    decision=decision,
                ):
                    yield (
                        "event: token\n" f"data: {json.dumps({'content': token})}\n\n"
                    )

            # MCP TOOL AGENT
            elif task == "tool":
                tool_result = tool_agent(request.query)

                validation = validate_agent_result(tool_result)

                if not validation["valid"]:
                    raise RuntimeError(validation["message"])

                tool_event = {
                    "tool": tool_result.get("tool"),
                    "tool_result": tool_result.get("tool_result"),
                    "response": tool_result.get("response", ""),
                }

                yield ("event: tool_result\n" f"data: {json.dumps(tool_event)}\n\n")

                response_text = tool_result.get("response", "")

                if response_text:
                    yield (
                        "event: token\n"
                        f"data: {json.dumps({'content': response_text})}\n\n"
                    )

            # CODING AGENT
            elif task == "coding":
                for token in stream_coding_agent(request.query, decision=decision):
                    yield (
                        "event: token\n" f"data: {json.dumps({'content': token})}\n\n"
                    )

            # GENERAL AGENT
            else:
                for token in stream_query(request.query, decision):
                    yield (
                        "event: token\n" f"data: {json.dumps({'content': token})}\n\n"
                    )

            status = "success"
            yield "event: done\ndata: {}\n\n"

        except Exception as error:
            error_type = type(error).__name__

            logger.exception(
                "Streaming failed | agent=%s",
                agent_name,
            )

            error_data = {
                "message": f"{error_type}: {error}",
            }

            yield ("event: error\n" f"data: {json.dumps(error_data)}\n\n")

        finally:
            latency_ms = (time.perf_counter() - start_time) * 1000

            record_execution(
                task=task,
                agent=agent_name,
                selected_model=selected_model,
                actual_model=selected_model,
                latency_ms=latency_ms,
                status=status,
                error_type=error_type,
                source_count=source_count,
                query=request.query,
            )

            logger.info(
                "Telemetry recorded | agent=%s | status=%s | latency=%.2fms",
                agent_name,
                status,
                latency_ms,
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
