import pytest
from app.services.bm25 import tokenize_text
from app.models.schemas import DocumentInput, SearchRequest, AskRequest, HousekeepingResponse, TaskResponse
from app.services.task_manager import _get_checkpoint_path

def test_tokenize_text():
    tokens = tokenize_text("The fast brown fox jumps over the lazy dog!")
    assert "fast" in tokens
    assert "brown" in tokens
    assert "fox" in tokens
    assert "the" not in tokens  # Stopword removed

def test_tokenize_fallback_short():
    tokens = tokenize_text("is it")
    assert len(tokens) > 0  # Fallback when all words are stopwords

def test_schemas_validation():
    doc = DocumentInput(title="Test", text="Hello world")
    assert doc.title == "Test"
    assert doc.text == "Hello world"
    assert isinstance(doc.metadata, dict)

    search = SearchRequest(query="machine learning")
    assert search.top_k == 5
    assert search.dense_weight == 0.5
    assert search.sparse_weight == 0.5
    assert search.fusion_method == "rrf"

    ask = AskRequest(query="how it works?")
    assert ask.temperature == 0.0

    housekeep = HousekeepingResponse(
        timestamp="2026-10-21T00:00:00Z",
        duration_ms=42.5,
        status="healthy"
    )
    assert housekeep.status == "healthy"
    assert housekeep.duration_ms == 42.5

def test_checkpoint_path():
    path = _get_checkpoint_path("task_test123")
    assert "task_test123_checkpoint.json" in str(path)

