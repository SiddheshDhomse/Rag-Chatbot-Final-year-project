from pathlib import Path
import sys

import streamlit as st

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.rag_pipeline import RAGPipeline


st.set_page_config(page_title="Offline RAG Chatbot", layout="wide")


@st.cache_resource
def init_pipeline():
    return RAGPipeline(model_name="llama3.1:8b", retrieval_k=3)


def save_uploaded_files(uploaded_files):
    DATA_DIR.mkdir(exist_ok=True)
    saved_paths = []

    for uploaded_file in uploaded_files:
        file_path = DATA_DIR / uploaded_file.name
        file_path.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(file_path)

    return saved_paths


def process_documents(rag, uploaded_files):
    saved_paths = save_uploaded_files(uploaded_files)
    rag.vectordb.reset_collection()

    for file_path in saved_paths:
        rag.ingest_document(str(file_path))

    st.session_state.documents_processed = True
    st.session_state.processed_files = [path.name for path in saved_paths]
    st.session_state.chat_history = []


def main():
    rag = init_pipeline()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "documents_processed" not in st.session_state:
        st.session_state.documents_processed = False
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    st.title("Offline Document RAG Chatbot")
    st.write("Upload PDF, DOCX, or Excel files and ask questions over them locally.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Documents")
        uploaded_files = st.file_uploader(
            "Upload your documents",
            type=["pdf", "docx", "xlsx", "xls"],
            accept_multiple_files=True
        )

        if st.button("Process Documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one document.")
            else:
                with st.spinner("Processing documents..."):
                    process_documents(rag, uploaded_files)
                st.success("Documents processed successfully.")

        if st.session_state.processed_files:
            st.caption("Indexed files:")
            for file_name in st.session_state.processed_files:
                st.write(f"- {file_name}")

        top_k = st.slider("Top-k chunks", min_value=2, max_value=8, value=3, step=1)

    with col2:
        st.subheader("Ask Questions")
        user_query = st.text_input("Enter your question")

        if st.button("Ask", use_container_width=True):
            if not st.session_state.documents_processed:
                st.warning("Process documents before asking questions.")
            elif not user_query.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Generating answer..."):
                    result = rag.query(user_query, k=top_k)

                st.session_state.chat_history.append({
                    "question": user_query,
                    "answer": result["answer"],
                    "sources": result["sources"]
                })

        for chat in reversed(st.session_state.chat_history):
            st.markdown(f"### Question\n{chat['question']}")
            st.markdown(f"### Answer\n{chat['answer']}")

            with st.expander("Sources"):
                for src in chat["sources"]:
                    st.write(src["metadata"])


if __name__ == "__main__":
    main()
