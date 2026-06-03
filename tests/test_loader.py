import pytest
from unittest.mock import patch, MagicMock
from pipeline.loader import GCSLoader

@patch('pipeline.loader.storage.Client')
def test_loader_init(mock_client):
    mock_client_instance = MagicMock()
    mock_client.return_value = mock_client_instance

    loader = GCSLoader("test-bucket")

    assert loader.bucket_name == "test-bucket"
    mock_client_instance.bucket.assert_called_once_with("test-bucket")

@patch('pipeline.loader.storage.Client')
def test_loader_load_documents(mock_client):
    mock_client_instance = MagicMock()
    mock_bucket = MagicMock()
    mock_client.return_value = mock_client_instance
    mock_client_instance.bucket.return_value = mock_bucket

    mock_blob = MagicMock()
    mock_blob.name = "test.txt"
    mock_blob.download_as_text.return_value = "hello world"
    mock_bucket.list_blobs.return_value = [mock_blob]

    loader = GCSLoader("test-bucket")
    docs = loader.load_documents()

    assert len(docs) == 1
    assert docs[0]["content"] == "hello world"
    assert docs[0]["metadata"]["filename"] == "test.txt"

@patch('pipeline.loader.storage.Client')
def test_loader_unsupported(mock_client):
    mock_client_instance = MagicMock()
    mock_bucket = MagicMock()
    mock_client.return_value = mock_client_instance
    mock_client_instance.bucket.return_value = mock_bucket

    mock_blob = MagicMock()
    mock_blob.name = "test.jpg"
    mock_bucket.list_blobs.return_value = [mock_blob]

    loader = GCSLoader("test-bucket")
    docs = loader.load_documents()

    assert len(docs) == 0
