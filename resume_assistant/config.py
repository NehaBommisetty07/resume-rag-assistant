"""Settings and API-key lookup."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project folder, whatever the current directory is.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Preferred Groq models, best first. Groq retires models from time to time
# (v1 broke when llama-3.3-70b-versatile was removed), so the app also asks
# Groq which models exist and falls back to any available chat model.
MODELS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (best answers)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (fastest)",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B",
}
DEFAULT_MODEL = os.getenv("GROQ_MODEL", next(iter(MODELS)))

# If every uploaded resume together is shorter than this, the whole text goes
# to the model (no retrieval step, so nothing can be missed). ~24k chars is
# roughly 6k tokens, which stays inside Groq's free-tier per-minute limits.
FULL_CONTEXT_CHAR_BUDGET = int(os.getenv("FULL_CONTEXT_CHAR_BUDGET", "24000"))

# How many earlier chat messages are sent along with a new question.
MAX_HISTORY_MESSAGES = 8

# Retrieval settings, used only when the resumes exceed the budget above.
RETRIEVAL_TOP_K = 8
CHUNK_CHARS = 900


def get_api_key(explicit: str | None = None) -> str | None:
    """Return a Groq key from the UI field, Streamlit secrets, or the environment."""
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        import streamlit as st

        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key)
    except Exception:  # no secrets.toml, or not running under Streamlit
        pass
    return os.getenv("GROQ_API_KEY") or None
