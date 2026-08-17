"""
Basic smoke tests for the RAG pipeline.
Run with: python -m pytest tests/test_rag.py -v
"""
import os
import sys
import pytest

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_split_documents():
    """Test that the splitter correctly chunks a list of fake documents."""
    from langchain_core.documents import Document
    from src.splitter import split_documents

    fake_docs = [Document(page_content="word " * 500, metadata={"page": 0})]
    chunks = split_documents(fake_docs)
    assert len(chunks) > 1, "Expected multiple chunks for a long document."


def test_get_embeddings():
    """Test that the embedding model loads without errors."""
    from src.embedding import get_embeddings
    embeddings = get_embeddings()
    assert embeddings is not None


def test_embeddings_encode():
    """Test that the embedding model can encode a simple string."""
    from src.embedding import get_embeddings
    embeddings = get_embeddings()
    result = embeddings.embed_query("Hello world")
    assert isinstance(result, list)
    assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
