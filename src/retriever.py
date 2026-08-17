import os
from langchain_community.vectorstores import FAISS
from src.embedding import get_embeddings

VECTORSTORE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectorstore")

def create_vectorstore(chunks):
    """Create a FAISS vector store from document chunks and persist it."""
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(VECTORSTORE_PATH, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)
    return vectorstore

def load_vectorstore():
    """Load the persisted FAISS vector store."""
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore

def retrieve_relevant_chunks(query, vectorstore, k=4):
    """Retrieve the top-k most relevant chunks for a given query."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    return docs
