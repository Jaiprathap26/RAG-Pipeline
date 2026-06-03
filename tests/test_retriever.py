import pytest
from unittest.mock import patch, MagicMock
import os
import pipeline.retriever

@patch('pipeline.retriever.create_engine')
@patch('pipeline.retriever.sessionmaker')
@patch('pipeline.retriever.Retriever._init_db')
def test_retriever_initialization(mock_init_db, mock_sessionmaker, mock_create_engine):
    os.environ["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/test"
    retriever = pipeline.retriever.Retriever()
    mock_create_engine.assert_called_once_with("postgresql://user:pass@localhost:5432/test")
    mock_init_db.assert_called_once()
    mock_sessionmaker.assert_called_once()

@patch('pipeline.retriever.create_engine')
@patch('pipeline.retriever.sessionmaker')
@patch('pipeline.retriever.Retriever._init_db')
def test_add_chunks(mock_init_db, mock_sessionmaker, mock_create_engine):
    os.environ["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/test"
    mock_session_instance = MagicMock()
    mock_sessionmaker.return_value = MagicMock(return_value=mock_session_instance)
    mock_session_instance.__enter__.return_value = mock_session_instance
    retriever = pipeline.retriever.Retriever()
    chunks = [{"content": "test content", "metadata": {"file": "test.txt"}}]
    embeddings = [[0.1] * 768]
    retriever.add_chunks(chunks, embeddings, "fixed")
    assert mock_session_instance.add.called
    assert mock_session_instance.commit.called

@patch('pipeline.retriever.create_engine')
@patch('pipeline.retriever.sessionmaker')
@patch('pipeline.retriever.Retriever._init_db')
def test_add_chunks_mismatch(mock_init_db, mock_sessionmaker, mock_create_engine):
    os.environ["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/test"
    retriever = pipeline.retriever.Retriever()
    chunks = [{"content": "test content", "metadata": {"file": "test.txt"}}]
    embeddings = []
    with pytest.raises(ValueError, match="Number of chunks and embeddings must match."):
        retriever.add_chunks(chunks, embeddings, "fixed")
