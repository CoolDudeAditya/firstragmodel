import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from src.loader import load_pdf
from src.splitter import split_documents
from src.retriever import create_vectorstore, load_vectorstore, retrieve_relevant_chunks
from src.generator import generate_answer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Simple RAG — Gemini + FAISS",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Simple RAG System")
st.caption("Upload a PDF, process it, then ask questions powered by Google Gemini.")

# ── Sidebar: PDF Upload & Processing ─────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Document Setup")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        if st.button("🔄 Process Document", use_container_width=True):
            with st.spinner("Processing PDF…"):
                try:
                    # Save uploaded file to a temporary path
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    # Step 1: Load PDF
                    st.info("📥 Loading PDF…")
                    documents = load_pdf(tmp_path)
                    st.success(f"Loaded {len(documents)} page(s).")

                    # Step 2: Split into chunks
                    st.info("✂️ Splitting into chunks…")
                    chunks = split_documents(documents)
                    st.success(f"Created {len(chunks)} chunks.")

                    # Step 3: Create embeddings + FAISS vectorstore
                    st.info("🔢 Creating embeddings and storing in FAISS…")
                    vectorstore = create_vectorstore(chunks)
                    st.success("Vector store created and saved.")

                    st.session_state["vectorstore_ready"] = True
                    st.session_state["vectorstore"] = vectorstore

                except Exception as e:
                    st.error(f"❌ Error processing document: {e}")
                finally:
                    # Clean up temp file
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

    # Show status
    if st.session_state.get("vectorstore_ready"):
        st.success("✅ Vector store is ready. Ask a question!")
    else:
        st.warning("⚠️ No document processed yet.")

# ── Main: Q&A Interface ───────────────────────────────────────────────────────
st.divider()
st.header("💬 Ask a Question")

question = st.text_input(
    "Enter your question:",
    placeholder="What is this document about?",
)

if st.button("🔍 Get Answer", use_container_width=False):
    if not question.strip():
        st.warning("Please enter a question.")
    elif not st.session_state.get("vectorstore_ready"):
        st.warning("Please upload and process a PDF first.")
    else:
        with st.spinner("Retrieving relevant chunks and generating answer…"):
            try:
                vectorstore = st.session_state["vectorstore"]

                # Step 4: Retrieve relevant chunks
                relevant_docs = retrieve_relevant_chunks(question, vectorstore, k=4)

                # Step 5: Generate answer via Gemini
                answer = generate_answer(question, relevant_docs)

                st.subheader("📝 Answer")
                st.write(answer)

                with st.expander("📚 Source Chunks Used"):
                    for i, doc in enumerate(relevant_docs, 1):
                        st.markdown(f"**Chunk {i}** (page {doc.metadata.get('page', 'N/A')})")
                        st.text(doc.page_content[:500] + ("…" if len(doc.page_content) > 500 else ""))
                        st.divider()

            except Exception as e:
                st.error(f"❌ Error generating answer: {e}")
