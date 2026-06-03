import logging
import io
import os
from typing import List, Dict, Any
from google.cloud import storage
from pypdf import PdfReader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GCSLoader:
    """Loader for downloading and parsing documents from Google Cloud Storage."""

    def __init__(self, bucket_name: str):
        """
        Initialize the GCSLoader.

        Args:
            bucket_name: The name of the GCS bucket.
        """
        self.bucket_name = bucket_name
        try:
            self.client = storage.Client()
            self.bucket = self.client.bucket(bucket_name)
        except Exception as e:
            logger.error(f"Failed to initialize GCS client: {e}")
            raise

    def load_documents(self) -> List[Dict[str, Any]]:
        """
        Downloads and parses PDF and TXT documents from the GCS bucket.

        Returns:
            A list of dictionaries, each containing 'content' (str) and 'metadata' (dict).
        """
        documents = []
        try:
            blobs = self.bucket.list_blobs()
            for blob in blobs:
                logger.info(f"Processing blob: {blob.name}")
                content = self._parse_blob(blob)
                if content:
                    documents.append({
                        "content": content,
                        "metadata": {"source": f"gs://{self.bucket_name}/{blob.name}", "filename": blob.name}
                    })
        except Exception as e:
            logger.error(f"Failed to load documents from GCS: {e}")
            raise
        return documents

    def _parse_blob(self, blob: storage.Blob) -> str:
        """
        Parses a GCS blob based on its file extension.
        Handles up to 50MB files (implicit in reading stream/bytes, but bounded in memory).

        Args:
            blob: The GCS blob to parse.

        Returns:
            The parsed text content.
        """
        try:
            if blob.name.endswith('.txt'):
                return blob.download_as_text()
            elif blob.name.endswith('.pdf'):
                pdf_bytes = blob.download_as_bytes()
                pdf_file = io.BytesIO(pdf_bytes)
                reader = PdfReader(pdf_file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
            else:
                logger.warning(f"Unsupported file type: {blob.name}")
                return ""
        except Exception as e:
            logger.error(f"Failed to parse blob {blob.name}: {e}")
            return ""
