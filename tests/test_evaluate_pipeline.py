import pytest
from unittest.mock import patch, MagicMock
from evaluate_pipeline import generate_answer, main

@patch('evaluate_pipeline.genai.GenerativeModel')
def test_generate_answer(mock_model):
    mock_instance = MagicMock()
    mock_model.return_value = mock_instance
    mock_instance.generate_content.return_value.text = "This is the answer"

    result = generate_answer("query?", ["ctx"])
    assert result == "This is the answer"
