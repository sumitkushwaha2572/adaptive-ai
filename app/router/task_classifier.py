def classify_task(query: str) -> str:

    text = query.lower().strip()

    # MCP tool requests
    tool_keywords = [
        "calculate",
        "what is the value of",
        "solve this calculation",
        "multiply",
        "divide",
        "add these numbers",
        "subtract",
        "current time",
        "what time is it",
        "date and time",
        "what is today's date",
    ]

    research_keywords = [
        "research",
        "investigate",
        "research paper",
        "literature review",
        "compare technologies",
        "research report",
        "latest developments",
        "latest research",
    ]

    coding_keywords = [
        "write code",
        "write a function",
        "write python",
        "python function",
        "implement",
        "debug",
        "program",
        "coding",
        "code",
        "algorithm",
        "create a script",
        "build a function",
        "fix this code",
        "prime number",
        "reverse a string",
    ]

    summarization_keywords = [
        "summarize",
        "summary",
        "shorten",
        "key points",
    ]

    reasoning_keywords = [
        "explain",
        "why",
        "compare",
        "analyze",
        "how does",
        "derive",
        "describe",
        "what is the difference",
        "what are the differences",
        "how do",
    ]

    for keyword in tool_keywords:
        if keyword in text:
            return "tool"

    for keyword in research_keywords:
        if keyword in text:
            return "research"

    for keyword in coding_keywords:
        if keyword in text:
            return "coding"

    for keyword in summarization_keywords:
        if keyword in text:
            return "summarization"

    for keyword in reasoning_keywords:
        if keyword in text:
            return "reasoning"

    return "general_qa"
