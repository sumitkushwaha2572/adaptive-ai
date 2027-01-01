# Adaptive AI – Intelligent Model Selection & Multi-Agent Orchestration Platform

An AI orchestration platform that intelligently routes user requests to specialized agents and selects suitable language models based on task requirements.

## Overview

Adaptive AI is a multi-agent platform built with **LangGraph, FastAPI and Streamlit**. It provides a unified interface for general question answering, coding assistance, web research, document analysis and tool execution.

Instead of relying on a single model for every request, the platform uses a capability-aware routing mechanism to select an appropriate model and agent. It also includes fallback handling when a selected model fails.

## Key Features

- **Intelligent Model Routing:** Selects a suitable model based on task classification and model capabilities.
- **Multi-Agent Orchestration:** Uses LangGraph to coordinate specialized agents.
- **Model Fallback:** Attempts an alternative model when the selected provider encounters an error.
- **Document RAG:** Supports PDF ingestion, text chunking, vector indexing and contextual retrieval using ChromaDB.
- **Web Research:** Retrieves web search results using DuckDuckGo Search (DDGS).
- **MCP Tool Integration:** Supports tool execution through a Model Context Protocol integration.
- **Guardrails:** Includes input and output validation components.
- **Monitoring:** Tracks model execution, latency and status through telemetry.
- **Evaluation:** Includes model benchmarking and human feedback interfaces.
- **Docker Support:** Runs the API and Streamlit application using Docker Compose.

## Supported Workflows

| Agent | Responsibility |
|---|---|
| General Q&A | General-purpose question answering |
| Coding Agent | Programming assistance and code-related queries |
| Research Agent | Web search and research assistance |
| Document Agent | PDF-based retrieval and question answering |
| Tool Agent | Tool execution through MCP integration |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit UI]
    B --> C[FastAPI Backend]
    C --> D[LangGraph Supervisor]
    D --> E[Task Classifier]
    E --> F[Model Router]
    F --> G[Model Executor]
    G --> H[Ollama - Qwen]
    G --> I[Gemini API]
    D --> J[Specialized Agents]
    J --> K[Coding Agent]
    J --> L[Research Agent]
    J --> M[Document Agent]
    J --> N[Tool Agent]
    M --> O[ChromaDB RAG]
    L --> P[DDGS Search]
    N --> Q[MCP Tools]
    C --> R[Telemetry and Monitoring]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Agent Orchestration | LangGraph |
| LLM Providers | Ollama, Google Gemini |
| Local Model | Qwen 2.5 3B |
| Retrieval | RAG, ChromaDB |
| Web Search | DDGS |
| Tool Integration | MCP |
| Monitoring | SQLite, Telemetry |
| Deployment | Docker, Docker Compose |
| Testing | Pytest |

## Project Structure

```text
adaptive-ai/
│
├── app/
│   ├── agents/
│   ├── guardrails/
│   ├── mcp/
│   ├── models/
│   ├── monitoring/
│   ├── rag/
│   ├── router/
│   ├── api.py
│   └── main.py
│
├── pages/
│   ├── 2_Evaluation_Dashboard.py
│   ├── 3_Model_Benchmark.py
│   └── 4_Model_Feedback.py
│
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run_benchmark.py
└── ui.py
```

## Running Locally

### Prerequisites

- Python
- Docker Desktop
- Ollama (for local model inference)
- Google Gemini API key (for Gemini inference)

### 1. Clone the repository

```bash
git clone https://github.com/sumitkushwaha2572/adaptive-ai.git
cd adaptive-ai
```

### 2. Configure environment variables

Create a `.env` file in the project root and configure the required provider credentials and application settings according to the project configuration.

Never commit API keys or secrets to GitHub.

### 3. Start the application

```bash
docker compose up --build
```

### 4. Access the application

- **Streamlit UI:** http://localhost:8501
- **FastAPI:** http://localhost:8001
- **API Documentation:** http://localhost:8001/docs

## Testing

Run the test suite from the project environment:

```bash
pytest
```

## Model Routing Approach

The current routing mechanism uses task classification and declared model capabilities to select a suitable model.

The platform also includes performance-aware routing logic that considers recorded latency, success rates and available human feedback.

If a selected model encounters an execution failure, the fallback mechanism can attempt another configured provider.

**Note:** The routing strategy is currently heuristic and rule-based. It is not a trained machine learning model-selection system.

## Current Limitations

- Model capabilities are manually configured in the model registry.
- Performance-based routing relies on recorded observations and limited human feedback.
- Actual inference cost is not calculated by a dedicated cost estimator.
- Research results depend on the availability and quality of external search results.
- Cloud deployment requires separate provider configuration; local Ollama models are not automatically accessible from a cloud host.
- Image/vision capabilities are not implemented as an end-to-end inference workflow.

## Future Improvements

- Benchmark-driven model selection.
- Automated response-quality evaluation.
- More model providers and model capabilities.
- Improved research source verification.
- Cloud deployment and scalable infrastructure.

## Author

**Sumit Kushwaha**

GitHub: [@sumitkushwaha2572](https://github.com/sumitkushwaha2572)

---

*Adaptive AI – Intelligent Model Selection & Multi-Agent Orchestration Platform.*
