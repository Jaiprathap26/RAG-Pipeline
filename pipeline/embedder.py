import logging
import os
import google.generativeai as genai
from typing import List

logger = logging.getLogger(__name__)

class Embedder:
    """Wrapper for Google Gemini Embeddings API."""

    def __init__(self, model_name: str = "models/text-embedding-004"):
        """
        Initializes the Embedder.

        Args:
            model_name: The Gemini embedding model to use.
        """
        self.model_name = model_name
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY environment variable not set. API calls will fail.")
        else:
            genai.configure(api_key=api_key)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of texts.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        if not texts:
            return []

        try:
            # We use task_type="RETRIEVAL_DOCUMENT" for documents being stored
            # In a real app we might want to differentiate between query and document embeddings
            result = genai.embed_content(
                model=self.model_name,
                content=texts,
                task_type="RETRIEVAL_DOCUMENT"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise

    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a search query.

        Args:
            query: The search query string.

        Returns:
            The embedding vector.
        """
        try:
            result = genai.embed_content(
                model=self.model_name,
                content=query,
                task_type="RETRIEVAL_QUERY"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise
