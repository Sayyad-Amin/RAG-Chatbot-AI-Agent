import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on the path so tools can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

from tools.ingest_pdf import ingest_pdf
from tools.retrieve_context import retrieve_relevant_chunks
from tools.generate_response import generate_answer

st.set_page_config(page_title="RAG Document Chat", layout="wide")
st.title("RAG Document Chat")

# --- Check for API key ---
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY not found. Add it to your .env file and restart the app.")
    st.stop()

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []

# --- Sidebar: PDF upload ---
with st.sidebar:
    st.header("Documents")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None and uploaded_file.name not in st.session_state.ingested_docs:
        upload_dir = Path(".tmp/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = upload_dir / uploaded_file.name

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner(f"Ingesting {uploaded_file.name}..."):
            try:
                result = ingest_pdf(str(pdf_path))
                if result["status"] == "success":
                    st.session_state.ingested_docs.append(uploaded_file.name)
                    st.success(f"Ingested {result['total_chunks']} chunks from {uploaded_file.name}")
                else:
                    st.error(f"Failed: {result.get('message', 'Unknown error')}")
            except Exception as e:
                st.error(f"Error ingesting PDF: {e}")

    if st.session_state.ingested_docs:
        st.subheader("Ingested Documents")
        for doc in st.session_state.ingested_docs:
            st.write(f"- {doc}")

# --- Chat history ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat input ---
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            context_chunks = retrieve_relevant_chunks(prompt)
            answer = generate_answer(prompt, context_chunks)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
