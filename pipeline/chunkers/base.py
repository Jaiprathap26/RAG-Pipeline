from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseChunker(ABC):
    """Base interface for chunking strategies."""

    @abstractmethod
    def chunk(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Splits documents into smaller chunks.

        Args:
            documents: A list of documents containing 'content' and 'metadata'.

        Returns:
            A list of chunked documents containing 'content', 'metadata', and optionally other fields.
        """
        pass
