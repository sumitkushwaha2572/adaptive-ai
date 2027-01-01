import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

DB_PATH = Path("data/benchmark.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_feedback():

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_feedback (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                task TEXT NOT NULL,
                rating INTEGER NOT NULL,
                comment TEXT
            )
        """)
        connection.commit()


def record_feedback(model, task, rating, comment=""):

    if not 1 <= int(rating) <= 5:
        raise ValueError("Rating must be between 1 and 5.")

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO model_feedback (
                id, timestamp, model, task, rating, comment
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """,
            (
                str(uuid4()),
                datetime.now(timezone.utc).isoformat(),
                model,
                task,
                int(rating),
                (comment or "")[:1000],
            ),
        )
        connection.commit()


def get_feedback_summary():

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                model,
                task,
                COUNT(*) AS total_ratings,
                ROUND(AVG(rating), 2) AS average_rating
            FROM model_feedback
            GROUP BY model, task
            ORDER BY task, model
        """).fetchall()

    return [dict(row) for row in rows]


def get_feedback_history(limit=100):

    limit = max(1, min(int(limit), 500))

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT timestamp, model, task, rating, comment
            FROM model_feedback
            ORDER BY timestamp DESC
            LIMIT ?
        """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


initialize_feedback()
