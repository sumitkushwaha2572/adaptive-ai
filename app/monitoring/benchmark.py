
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from time import perf_counter

from app.models.registry import MODEL_REGISTRY
from app.models.provider_factory import (
    get_gemini_model,
    get_ollama_model,
)


DB_PATH = Path("data/benchmark.db")

MODEL_FACTORIES = {
    "gemini": get_gemini_model,
    "qwen": get_ollama_model,
}

BENCHMARK_TASKS = {
    "general_qa": (
        "Explain the difference between supervised and unsupervised "
        "machine learning in approximately 100 words."
    ),
    "reasoning": (
        "A machine learning model has 95% training accuracy but only "
        "70% test accuracy. Explain the likely problem and suggest "
        "three ways to improve generalization."
    ),
}


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_benchmark_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_results (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                task TEXT NOT NULL,
                latency_ms REAL,
                status TEXT NOT NULL,
                response_length INTEGER DEFAULT 0,
                token_usage INTEGER,
                response_preview TEXT,
                error_type TEXT,
                error_message TEXT
            )
        """)
        connection.commit()


def extract_token_usage(response):
    """Extract token usage when exposed by the provider."""

    usage = getattr(response, "usage_metadata", None)

    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total is not None:
            return int(total)

    metadata = getattr(response, "response_metadata", {}) or {}
    token_data = metadata.get("token_usage", {})

    if isinstance(token_data, dict):
        total = token_data.get("total_tokens")
        if total is not None:
            return int(total)

    return None


def run_single_benchmark(model_name, task, prompt):
    if model_name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model missing from registry: {model_name}")

    start = perf_counter()

    result = {
        "model": model_name,
        "task": task,
        "latency_ms": 0,
        "status": "failed",
        "response_length": 0,
        "token_usage": None,
        "response": "",
        "error_type": None,
        "error_message": None,
    }

    try:
        model = MODEL_FACTORIES[model_name]()
        response = model.invoke(prompt)

        content = response.content
        if not isinstance(content, str):
            content = str(content)

        result.update({
            "status": "success" if content.strip() else "failed",
            "response_length": len(content),
            "token_usage": extract_token_usage(response),
            "response": content,
        })

        if not content.strip():
            result["error_type"] = "EmptyResponse"
            result["error_message"] = "Model returned an empty response."

    except Exception as error:
        result.update({
            "error_type": type(error).__name__,
            "error_message": str(error)[:1000],
        })

    finally:
        result["latency_ms"] = round(
            (perf_counter() - start) * 1000, 2
        )

    save_benchmark_result(result)
    return result


def save_benchmark_result(result):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO benchmark_results (
                id, timestamp, model, task, latency_ms,
                status, response_length, token_usage,
                response_preview, error_type, error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(uuid4()),
            datetime.now(timezone.utc).isoformat(),
            result["model"],
            result["task"],
            result["latency_ms"],
            result["status"],
            result["response_length"],
            result["token_usage"],
            result["response"][:500],
            result["error_type"],
            result["error_message"],
        ))
        connection.commit()


def run_benchmark(models=None, tasks=None):
    models = models or list(MODEL_FACTORIES.keys())
    tasks = tasks or BENCHMARK_TASKS

    results = []

    for task, prompt in tasks.items():
        for model_name in models:

            # Only benchmark tasks supported by the registry.
            capabilities = MODEL_REGISTRY[model_name]["strengths"]

            if task not in capabilities:
                print(
                    f"Skipping {model_name} for {task}: "
                    "task not declared as a capability."
                )
                continue

            print(f"\nBenchmarking {model_name} | {task}")

            result = run_single_benchmark(
                model_name=model_name,
                task=task,
                prompt=prompt,
            )

            results.append(result)

            print(
                f"Status: {result['status']} | "
                f"Latency: {result['latency_ms']} ms | "
                f"Response length: {result['response_length']}"
            )

            if result["error_type"]:
                print(
                    f"Error: {result['error_type']} - "
                    f"{result['error_message'][:200]}"
                )

    return results


def get_benchmark_summary():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                model,
                task,
                COUNT(*) AS total_runs,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    AS successful_runs,
                ROUND(AVG(latency_ms), 2) AS average_latency_ms,
                ROUND(AVG(response_length), 2) AS average_response_length,
                ROUND(AVG(token_usage), 2) AS average_token_usage
            FROM benchmark_results
            GROUP BY model, task
            ORDER BY task, model
        """).fetchall()

    return [dict(row) for row in rows]


def get_benchmark_history(limit=100):
    limit = max(1, min(int(limit), 500))

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM benchmark_results
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


initialize_benchmark_db()
