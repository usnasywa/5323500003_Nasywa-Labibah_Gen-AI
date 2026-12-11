import json
import os
import uuid
import requests
import streamlit as st

st.set_page_config(page_title="AI Agent", layout="wide")
st.title("Autonomous AI Agent")
backend = os.getenv("AGENT_BACKEND_URL", "http://localhost:8000")
if "session_id" not in st.session_state: st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state: st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        for tool in message.get("tools", []): st.caption(f"Tool: {tool}")
        st.markdown(message["content"])
if query := st.chat_input("Ask the agent anything..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"): st.markdown(query)
    with st.chat_message("assistant"):
        placeholder, answer, tools = st.empty(), "", []
        try:
            with requests.post(f"{backend}/agent/query/stream", json={"query": query, "session_id": st.session_state.session_id}, stream=True, timeout=120) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: "):
                        data = json.loads(line[6:])
                        if data["type"] == "tool_call": tools.append(data["tool"]); st.caption(f"Tool: {data['tool']}")
                        elif data["type"] == "done": answer = data["answer"]; placeholder.markdown(answer)
        except requests.RequestException as exc: answer = f"Backend error: {exc}"; placeholder.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer, "tools": tools})
