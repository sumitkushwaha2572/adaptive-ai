
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()

_FALSE_VALUES = {"0", "false", "no", "off"}
_TRUE_VALUES = {"1", "true", "yes", "on"}


def is_local_ollama_enabled() -> bool:
    """Return True when local Ollama should be used in the current environment."""
    explicit = os.getenv("USE_LOCAL_OLLAMA")
    if explicit is not None:
        normalized = explicit.strip().lower()
        if normalized in _FALSE_VALUES:
            return False
        if normalized in _TRUE_VALUES:
            return True

    if os.getenv("RENDER", "").strip().lower() in _TRUE_VALUES:
        return False

    return True


def extract_text_content(content) -> str:
    """
    Extract user-facing plain text from LangChain message/chunk content.

    Handles both plain string responses and Gemini 3+ structured content
    block lists while filtering out internal thinking blocks.
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type == "thinking":
                    continue
                if block_type in (None, "text"):
                    text = item.get("text")
                    if isinstance(text, str) and text:
                        parts.append(text)
        return "".join(parts)

    if isinstance(content, dict):
        if content.get("type") == "thinking":
            return ""
        if content.get("type") in (None, "text") and isinstance(content.get("text"), str):
            return content["text"]
        return ""

    return str(content)


def get_groq_model():
    """Create a Groq cloud model."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing")

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=api_key,
        temperature=0,
        timeout=60,
        max_retries=1,
    )


def get_gemini_model():
    """Create a Gemini cloud model."""
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing")

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        temperature=0,
        timeout=90,
        max_retries=1,
    )


def get_ollama_model():
    """Create a local Ollama model."""
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        temperature=0,
    )
