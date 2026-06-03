import pytest
import os
from evaluation.evaluator import Evaluator
from unittest.mock import MagicMock

@pytest.fixture(autouse=True)
def set_testing_env():
    os.environ["TESTING"] = "1"
    yield
    del os.environ["TESTING"]

def test_evaluator_success():
    evaluator = Evaluator()
    data = [{"question": "Q1", "answer": "A1", "contexts": ["C1"], "ground_truth": "G1"}]

    result = evaluator.evaluate(data)

    assert result == {"context_recall": 0.8, "faithfulness": 0.9}

def test_evaluator_empty_data():
    evaluator = Evaluator()
    result = evaluator.evaluate([])
    assert result == {}
