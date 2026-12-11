import json
import os
from pathlib import Path
import queue
import threading

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types

from backend.agent import AutonomousAgent
from backend.memory import SessionMemory
from backend.models import QueryRequest, QueryResponse

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")
load_dotenv(PROJECT_DIR.parents[2] / ".env")
load_dotenv(find_dotenv())

DEFAULT_CHAT_MODEL = "gemini-3.8-flash"
_CLIENT: genai.Client | None = None


def get_gemini_client() -> genai.Client:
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


def _to_gemini_contents(messages: list[dict]) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    return contents


def gemini_llm(system: str, messages: list[dict]) -> str:
    """Provider-neutral LLM adapter backed by Google AI Studio's free tier."""
    client = get_gemini_client()
    model_name = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    response = client.models.generate_content(
        model=model_name,
        contents=_to_gemini_contents(messages),
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            max_output_tokens=1024,
        ),
    )
    return response.text or ""


app = FastAPI(title="Autonomous Agent API (Gemini)")
agent = AutonomousAgent(gemini_llm)
memory = SessionMemory()


@app.post("/agent/query", response_model=QueryResponse)
def query(body: QueryRequest):
    prior_history = memory.history(body.session_id)
    memory.add_message(body.session_id, "user", body.query)
    result = agent.run(body.query, body.session_id, history=prior_history)
    memory.add_message(body.session_id, "assistant", result["answer"])
    return {**result, "session_id": body.session_id}


@app.post("/agent/query/stream")
def stream(body: QueryRequest):
    prior_history = memory.history(body.session_id)
    memory.add_message(body.session_id, "user", body.query)

    def events():
        event_queue: queue.Queue[str | None] = queue.Queue()

        def on_tool_event(event: dict) -> None:
            event_queue.put(f"data: {json.dumps({'type': 'tool_call', **event})}\n\n")

        def worker() -> None:
            try:
                result = agent.run(
                    body.query,
                    body.session_id,
                    on_event=on_tool_event,
                    history=prior_history,
                )
                memory.add_message(body.session_id, "assistant", result["answer"])
                event_queue.put(
                    f"data: {json.dumps({'type': 'done', 'answer': result['answer']})}\n\n"
                )
            except Exception as exc:
                event_queue.put(
                    f"data: {json.dumps({'type': 'done', 'answer': f'Agent error: {exc}'})}\n\n"
                )
            finally:
                event_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            chunk = event_queue.get()
            if chunk is None:
                break
            yield chunk

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)}


@app.get("/agent/sessions/{session_id}")
def session(session_id: str):
    return {
        "session_id": session_id,
        "messages": memory.history(session_id),
        "notes": memory.notes(session_id),
    }