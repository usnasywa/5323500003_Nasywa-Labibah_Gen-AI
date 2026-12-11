import json
import os
import requests
import streamlit as st

st.set_page_config(page_title="Content Studio (Gemini)", layout="wide")
st.title("Multi-Agent Content Studio")

backend = os.getenv("CONTENT_BACKEND_URL", "http://localhost:8000").rstrip("/")

FREE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
]

with st.sidebar:
    st.subheader("Google AI Studio (Free Tier)")
    model = st.selectbox("Gemini Model", FREE_GEMINI_MODELS, index=0)
    topic = st.text_input("Topic", placeholder="e.g., Retrieval-Augmented Generation")
    keyword = st.text_input("Primary keyword", placeholder="e.g., RAG pipeline")
    audience = st.selectbox("Audience", ["software developers", "data scientists", "business executives"])
    tone = st.selectbox("Tone", ["professional", "conversational", "technical", "educational"])
    words = st.slider("Target words", 400, 2000, 800, 100)
    generate = st.button("Generate Article", disabled=not (topic.strip() and keyword.strip()))

progress_col, article_col = st.columns([1, 2])

if generate:
    st.session_state.pop("article", None)
    st.session_state["progress_log"] = []
    try:
        response = requests.post(
            f"{backend}/jobs",
            json={
                "topic": topic.strip(),
                "primary_keyword": keyword.strip(),
                "audience": audience,
                "tone": tone,
                "target_words": words,
                "model": model,
            },
            timeout=10,
        )
        response.raise_for_status()
        job_id = response.json()["job_id"]

        with progress_col, st.spinner("4-agent CrewAI pipeline running on Gemini..."):
            status_box = st.empty()
            with requests.get(f"{backend}/jobs/{job_id}/stream", stream=True, timeout=600) as stream:
                stream.raise_for_status()
                for line in stream.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: "):
                        data = json.loads(line[6:])
                        if data["type"] == "progress":
                            st.session_state["progress_log"].append(data["message"])
                            status_box.info("\n\n".join(st.session_state["progress_log"]))
                        elif data["type"] == "done":
                            st.session_state["article"] = data["result"]
                            break
                        elif data["type"] == "error":
                            article_col.error(f"Pipeline error: {data['message']}")
                            break
    except requests.RequestException as exc:
        st.error(
            f"Backend error: {exc}\n\nMake sure the FastAPI server is running on {backend}!"
        )

for step in st.session_state.get("progress_log", []):
    progress_col.info(step)

if st.session_state.get("article"):
    article_col.markdown(st.session_state["article"])
    article_col.download_button(
        "Download Markdown",
        st.session_state["article"],
        file_name="article.md",
        mime="text/markdown",
    )