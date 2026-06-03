import logging
import tiktoken
from typing import List, Dict, Any
from .base import BaseChunker

logger = logging.getLogger(__name__)

class FixedChunker(BaseChunker):
    """Chunker that splits documents into fixed-size token chunks with overlap."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50, encoding_name: str = "cl100k_base"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = tiktoken.get_encoding(encoding_name)

    def chunk(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = []
        for doc in documents:
            text = doc.get("content", "")
            metadata = doc.get("metadata", {})
            tokens = self.encoder.encode(text)

            if not tokens:
                continue

            i = 0
            chunk_index = 0
            while i < len(tokens):
                end_i = min(i + self.chunk_size, len(tokens))
                chunk_tokens = tokens[i:end_i]
                chunk_text = self.encoder.decode(chunk_tokens)

                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = chunk_index
                chunk_metadata["strategy"] = "fixed"

                chunks.append({
                    "content": chunk_text,
                    "metadata": chunk_metadata
                })

                logger.debug(f"Created fixed chunk {chunk_index} for {metadata.get('filename', 'unknown')} with {len(chunk_tokens)} tokens.")

                chunk_index += 1
                i += (self.chunk_size - self.chunk_overlap)

                if i >= len(tokens):
                    break
        return chunks
