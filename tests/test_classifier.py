
from app.router.task_classifier import classify_task


def test_coding():
    assert classify_task("Write Python code for binary search") == "coding"


def test_summarization():
    assert classify_task("Summarize this document") == "summarization"


def test_reasoning():
    assert classify_task("Explain transformer architecture") == "reasoning"


def test_general_qa():
    assert classify_task("What is the capital of India?") == "general_qa"
