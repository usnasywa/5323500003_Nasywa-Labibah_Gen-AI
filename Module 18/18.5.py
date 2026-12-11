import streamlit as st
from streamlit.runtime import exists as streamlit_runtime_exists
def read_text(path: str) -> str:
    from pathlib import Path
    return Path(path).read_text(encoding="utf-8")


if streamlit_runtime_exists():
    load_text = st.cache_data(ttl=3600)(read_text)
else:
    load_text = read_text

def process_with_progress(items: list, process) -> list:
    progress, output = st.progress(0, text="Processing..."), []
    for index, item in enumerate(items, 1):
        output.append(process(item))
        progress.progress(index / len(items), text=f"Processed {index}/{len(items)}")
    progress.empty()
    return output


if __name__ == "__main__":
    from pathlib import Path
    import tempfile

    demo_file = Path(tempfile.gettempdir()) / "module18_cache_demo.txt"
    demo_file.write_text("Cached GenAI application data", encoding="utf-8")
    first = read_text(str(demo_file))
    second = read_text(str(demo_file))
    print("=== Streamlit Performance Patterns ===")
    print("Pattern 1: @st.cache_data for repeatable file/data loads")
    print("Pattern 2: @st.cache_resource for API clients and models")
    print("Pattern 3: progress indicators for long-running batches")
    print(f"Cached value: {first}")
    print(f"Repeat load identical: {first == second}")
