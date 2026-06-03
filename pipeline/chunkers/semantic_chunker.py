import logging
import re
import numpy as np
from typing import List, Dict, Any, Callable
from sklearn.metrics.pairwise import cosine_similarity
from .base import BaseChunker

logger = logging.getLogger(__name__)

class SemanticChunker(BaseChunker):
    """Chunker that splits documents at natural semantic boundaries using embedding similarity."""

    def __init__(self, embed_fn: Callable[[List[str]], List[List[float]]], similarity_threshold: float = 0.5):
        """
        Initializes the SemanticChunker.

        Args:
            embed_fn: A function that takes a list of strings and returns a list of embedding vectors.
            similarity_threshold: Threshold below which a new chunk is started.
        """
        self.embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold

    def _split_into_sentences(self, text: str) -> List[str]:
        """Splits text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Splits documents based on semantic similarity of consecutive sentences.

        Args:
            documents: List of documents.

        Returns:
            List of chunked documents.
        """
        chunks = []
        for doc in documents:
            text = doc.get("content", "")
            metadata = doc.get("metadata", {})

            sentences = self._split_into_sentences(text)
            if not sentences:
                continue

            try:
                embeddings = self.embed_fn(sentences)
            except Exception as e:
                logger.error(f"Error getting embeddings for semantic chunking: {e}")
                continue

            current_chunk_sentences = [sentences[0]]
            chunk_index = 0

            for i in range(1, len(sentences)):
                # Calculate similarity between previous sentence and current sentence
                prev_embedding = np.array(embeddings[i-1]).reshape(1, -1)
                curr_embedding = np.array(embeddings[i]).reshape(1, -1)

                similarity = cosine_similarity(prev_embedding, curr_embedding)[0][0]

                if similarity < self.similarity_threshold:
                    # Semantic shift detected, create a new chunk
                    chunk_text = " ".join(current_chunk_sentences)

                    chunk_metadata = metadata.copy()
                    chunk_metadata["chunk_index"] = chunk_index
                    chunk_metadata["strategy"] = "semantic"

                    chunks.append({
                        "content": chunk_text,
                        "metadata": chunk_metadata
                    })

                    logger.debug(f"Created semantic chunk {chunk_index} for {metadata.get('filename', 'unknown')} with {len(current_chunk_sentences)} sentences.")

                    current_chunk_sentences = [sentences[i]]
                    chunk_index += 1
                else:
                    # Continue current chunk
                    current_chunk_sentences.append(sentences[i])

            # Add the last chunk
            if current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences)
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = chunk_index
                chunk_metadata["strategy"] = "semantic"

                chunks.append({
                    "content": chunk_text,
                    "metadata": chunk_metadata
                })
                logger.debug(f"Created semantic chunk {chunk_index} for {metadata.get('filename', 'unknown')} with {len(current_chunk_sentences)} sentences.")

        return chunks
