import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


ROOT_ENV = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ROOT_ENV)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_BATCH_SIZE = 100


_CLIENT: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a cached Google GenAI client using GEMINI_API_KEY from the root .env file."""
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY in the root .env file (free key at aistudio.google.com)")
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def provider_name() -> str:
    return "Google AI Studio (Gemini API)"


def embedding_model() -> str:
    return os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def chat_model() -> str:
    return os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def embed_texts(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Generate batched embeddings via Gemini's free-tier embedding model."""
    if not texts:
        return []

    client = get_client()
    selected_model = model or embedding_model()
    embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(
            model=selected_model,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        if not response.embeddings:
            raise RuntimeError("Gemini API returned empty embeddings for batch.")
        embeddings.extend(list(item.values) for item in response.embeddings if item.values is not None)

    return embeddings


def generate_answer(system: str, user: str) -> str:
    """Generate a grounded RAG response using a free-tier Gemini chat model."""
    client = get_client()
    response = client.models.generate_content(
        model=chat_model(),
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            max_output_tokens=300,
        ),
    )
    return response.text or ""