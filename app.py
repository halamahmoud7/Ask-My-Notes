import tempfile
from pathlib import Path

import streamlit as st

from rag import NotesIndex, answer

st.set_page_config(page_title="Ask My Notes", page_icon="📖")
st.title("Ask My Notes")
st.caption("Ask questions about your study notes and see where each answer comes from.")

files = st.file_uploader(
    "Upload notes (or use the sample notes)", type=["txt", "md", "pdf"],
    accept_multiple_files=True,
)
question = st.text_input("Your question", placeholder="What is overfitting?")

if question:
    try:
        if files:
            with tempfile.TemporaryDirectory() as folder:
                for f in files:
                    (Path(folder) / Path(f.name).name).write_bytes(f.getvalue())
                index = NotesIndex.from_folder(folder)
        else:
            index = NotesIndex.from_folder(Path(__file__).parent / "data")
        text, results = answer(index, question)
    except Exception as error:
        st.error(f"Something went wrong: {error}")
    else:
        st.write(text)
        for n, (chunk, score) in enumerate(results, 1):
            with st.expander(f"[{n}] {chunk.source} (score {score:.2f})"):
                st.write(chunk.text)
