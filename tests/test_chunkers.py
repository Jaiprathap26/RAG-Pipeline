import pytest
from pipeline.chunkers.fixed_chunker import FixedChunker
from pipeline.chunkers.semantic_chunker import SemanticChunker

def test_fixed_chunker():
    chunker = FixedChunker(chunk_size=10, chunk_overlap=2)
    # 10 words, roughly 10 tokens depending on encoder, but let's test logic.
    doc_content = "This is a simple test document for fixed size chunking."
    docs = [{"content": doc_content, "metadata": {"filename": "test.txt"}}]

    chunks = chunker.chunk(docs)

    assert len(chunks) > 0
    assert "strategy" in chunks[0]["metadata"]
    assert chunks[0]["metadata"]["strategy"] == "fixed"
    assert chunks[0]["metadata"]["filename"] == "test.txt"

def mock_embed_fn(sentences):
    # Returns a dummy embedding matrix
    # For a semantic shift to happen, we can manipulate the vectors
    # E.g., first 2 sentences similar, 3rd different
    embeddings = []
    for i, s in enumerate(sentences):
        if i < 2:
            embeddings.append([1.0, 0.0, 0.0]) # Same meaning
        else:
            embeddings.append([0.0, 1.0, 0.0]) # Different meaning
    return embeddings

def test_semantic_chunker():
    chunker = SemanticChunker(embed_fn=mock_embed_fn, similarity_threshold=0.5)

    doc_content = "This is the first sentence. This is the second sentence. Now for something completely different."
    docs = [{"content": doc_content, "metadata": {"filename": "test.txt"}}]

    chunks = chunker.chunk(docs)

    # We expect 2 chunks because sentences 1 & 2 have similarity 1.0,
    # but sentence 2 & 3 have similarity 0.0 (< threshold 0.5)
    assert len(chunks) == 2
    assert "strategy" in chunks[0]["metadata"]
    assert chunks[0]["metadata"]["strategy"] == "semantic"
    assert "Now for something completely different" in chunks[1]["content"]
