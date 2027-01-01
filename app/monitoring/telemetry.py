import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

DB_PATH = Path("data/telemetry.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_telemetry():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS executions (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                task TEXT,
                agent TEXT,
                selected_model TEXT,
                actual_model TEXT,
                latency_ms REAL,
                status TEXT NOT NULL,
                error_type TEXT,
                source_count INTEGER DEFAULT 0,
                query_preview TEXT
            )
        """)

        # Migrate existing databases without deleting old records.
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(executions)").fetchall()
        }

        if "actual_model" not in columns:
            connection.execute("ALTER TABLE executions ADD COLUMN actual_model TEXT")

        connection.commit()


def record_execution(
    task,
    agent,
    selected_model,
    latency_ms,
    status,
    error_type=None,
    source_count=0,
    query=None,
    actual_model=None,
):
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO executions (
                    id,
                    timestamp,
                    task,
                    agent,
                    selected_model,
                    actual_model,
                    latency_ms,
                    status,
                    error_type,
                    source_count,
                    query_preview
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    datetime.now(timezone.utc).isoformat(),
                    task,
                    agent,
                    selected_model,
                    actual_model or selected_model,
                    round(latency_ms, 2),
                    status,
                    error_type,
                    source_count,
                    (query or "")[:120],
                ),
            )
            connection.commit()

    except Exception as error:
        # Monitoring must never break the user's AI request.
        print(f"[Telemetry] Could not record execution: {error}")


def get_summary():
    with get_connection() as connection:
        row = connection.execute("""
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    AS successful_requests,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
                    AS failed_requests,
                AVG(latency_ms) AS average_latency_ms
            FROM executions
        """).fetchone()

    total = row["total_requests"] or 0
    successful = row["successful_requests"] or 0
    failed = row["failed_requests"] or 0

    return {
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": failed,
        "success_rate": round(successful / total * 100, 2) if total else 0,
        "average_latency_ms": round(row["average_latency_ms"] or 0, 2),
    }


def get_breakdown(column):
    allowed_columns = {
        "agent",
        "selected_model",
        "actual_model",
        "task",
    }

    if column not in allowed_columns:
        raise ValueError("Unsupported breakdown column")

    with get_connection() as connection:
        rows = connection.execute(f"""
            SELECT {column} AS name, COUNT(*) AS count
            FROM executions
            GROUP BY {column}
            ORDER BY count DESC
        """).fetchall()

    return [
        {
            "name": row["name"] or "Unknown",
            "count": row["count"],
        }
        for row in rows
    ]


def get_recent_executions(limit=50):
    limit = max(1, min(int(limit), 200))

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                timestamp,
                task,
                agent,
                selected_model,
                actual_model,
                latency_ms,
                status,
                error_type,
                source_count,
                query_preview
            FROM executions
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


initialize_telemetry()
