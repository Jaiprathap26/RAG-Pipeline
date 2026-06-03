import pytest
from unittest.mock import patch, MagicMock
from pipeline.embedder import Embedder
import os

@patch('pipeline.embedder.genai')
def test_embedder_init_no_key(mock_genai):
    if "GEMINI_API_KEY" in os.environ:
        del os.environ["GEMINI_API_KEY"]

    embedder = Embedder()
    assert not mock_genai.configure.called

@patch('pipeline.embedder.genai')
def test_embed_texts(mock_genai):
    os.environ["GEMINI_API_KEY"] = "test-key"
    embedder = Embedder()

    mock_genai.embed_content.return_value = {'embedding': [[0.1, 0.2, 0.3]]}

    res = embedder.embed_texts(["hello"])
    assert len(res) == 1
    assert res[0] == [0.1, 0.2, 0.3]
    mock_genai.embed_content.assert_called_once()

@patch('pipeline.embedder.genai')
def test_embed_texts_empty(mock_genai):
    os.environ["GEMINI_API_KEY"] = "test-key"
    embedder = Embedder()

    res = embedder.embed_texts([])
    assert res == []
    assert not mock_genai.embed_content.called

@patch('pipeline.embedder.genai')
def test_embed_query(mock_genai):
    os.environ["GEMINI_API_KEY"] = "test-key"
    embedder = Embedder()

    mock_genai.embed_content.return_value = {'embedding': [0.1, 0.2, 0.3]}

    res = embedder.embed_query("hello")
    assert res == [0.1, 0.2, 0.3]
