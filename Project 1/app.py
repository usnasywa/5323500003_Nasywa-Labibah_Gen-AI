import os
import tempfile
import streamlit as st
from src.indexer import ResearchIndex
from src.retriever import Retriever
from src.generator import stream_answer
from src.citations import extract_cited_sources

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("AI Research Assistant")
@st.cache_resource
def resources():
    index = ResearchIndex(); return index, Retriever(index)
index, retriever = resources()
if "messages" not in st.session_state: st.session_state.messages = []
with st.sidebar:
    uploads = st.file_uploader("PDF, TXT, or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for upload in uploads or []:
        if upload.name not in index.sources():
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1]) as tmp: tmp.write(upload.read()); path = tmp.name
            try: st.success(f"Indexed {index.add_file(path, source_name=upload.name)} chunks from {upload.name}")
            finally: os.unlink(path)
    selected = st.multiselect("Filter sources", index.sources())
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("caption"): st.caption(message["caption"])
if question := st.chat_input("Ask a research question...", disabled=not index.sources()):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"): st.markdown(question)
    chunks = retriever.retrieve(question, sources=selected or None)
    with st.chat_message("assistant"):
        answer = st.write_stream(stream_answer(question, chunks, [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:-1]]))
        cited = extract_cited_sources(answer, chunks)
        caption = "Sources: " + "; ".join(f"[{c['number']}] {c['source']}, page {c['page']} (score {c['score']})" for c in cited) if cited else ""
        if caption: st.caption(caption)
    st.session_state.messages.append({"role": "assistant", "content": answer, "caption": caption})
