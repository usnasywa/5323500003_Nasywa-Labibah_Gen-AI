"""Provider config: Google AI Studio (Gemini Developer API) free tier."""

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from google import genai

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")
load_dotenv(PROJECT_DIR.parents[2] / ".env")
load_dotenv(find_dotenv())

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-3.1-flash-lite"

_CLIENT: genai.Client | None = None


def gemini_client() -> genai.Client:
    """Return a cached Google GenAI client using GEMINI_API_KEY."""
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set GEMINI_API_KEY in your .env file (get a free key at aistudio.google.com)"
            )
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def embedding_model() -> str:
    return os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def chat_model() -> str:
    return os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)