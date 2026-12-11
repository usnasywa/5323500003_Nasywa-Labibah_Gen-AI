from collections.abc import Iterator
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEFAULT_CHAT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_CHAT_MODEL = "gemini-2.5-flash"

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


def _to_gemini_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    """Convert standard chat history dicts into Gemini Content objects."""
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


def stream_answer(
    messages: list[dict[str, str]],
    system: str,
    model: str,
    max_output_tokens: int = 1024,
) -> Iterator[str]:
    """Yield streamed text chunks from Google AI Studio's Gemini API."""
    client = get_client()
    stream = client.models.generate_content_stream(
        model=model,
        contents=_to_gemini_contents(messages),
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_output_tokens,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


def streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="AI Chat (Gemini)", layout="centered")
    st.title("AI Chat")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    model_options = list(
        dict.fromkeys(
            [
                os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL),
                DEFAULT_CHAT_MODEL,
                FALLBACK_CHAT_MODEL,
            ]
        )
    )

    with st.sidebar:
        model = st.selectbox("Model", model_options)
        system = st.text_area("System prompt", "You are a helpful, concise assistant.")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Type a message..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(
                    stream_answer(
                        st.session_state.messages,
                        system=system,
                        model=model,
                        max_output_tokens=1024,
                    )
                )
                st.session_state.messages.append({"role": "assistant", "content": str(answer)})
            except Exception as exc:
                st.session_state.messages.pop()
                st.error(f"Gemini streaming error: {exc}")


def cli_demo() -> None:
    model = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    prompt = "Explain token streaming in one short sentence."
    print("=== Streaming Gemini Chat Demo ===")
    print(f"Model:  {model}")
    print(f"Prompt: {prompt}")
    print("Answer: ", end="", flush=True)

    answer = ""
    history = [{"role": "user", "content": prompt}]
    for token in stream_answer(history, system="Be concise.", model=model, max_output_tokens=200):
        answer += token
        print(token.replace("’", "'").replace("‘", "'").replace("—", "-"), end="", flush=True)
    print(f"\nStream completed: {bool(answer.strip())}")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True):
        streamlit_app()
    else:
        cli_demo()