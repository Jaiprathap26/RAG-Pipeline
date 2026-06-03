import argparse
import logging
import os
from dotenv import load_dotenv

from pipeline.loader import GCSLoader
from pipeline.chunkers.fixed_chunker import FixedChunker
from pipeline.chunkers.semantic_chunker import SemanticChunker
from pipeline.embedder import Embedder
from pipeline.retriever import Retriever

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Run the RAG Ingestion Pipeline.")
    parser.add_argument("--source", type=str, required=True, choices=["gcs"], help="Data source.")
    parser.add_argument("--bucket", type=str, required=True, help="GCS bucket name.")
    args = parser.parse_args()

    logger.info(f"Starting ingestion from {args.source} bucket: {args.bucket}")

    try:
        # 1. Load documents
        loader = GCSLoader(bucket_name=args.bucket)
        documents = loader.load_documents()
        logger.info(f"Loaded {len(documents)} documents.")

        if not documents:
            logger.warning("No documents to process. Exiting.")
            return

        # Initialize Embedder and Retriever
        embedder = Embedder()
        retriever = Retriever()

        # 2 & 3. Process with Fixed Chunker
        logger.info("Processing with Fixed Chunker...")
        fixed_chunker = FixedChunker()
        fixed_chunks = fixed_chunker.chunk(documents)

        if fixed_chunks:
            fixed_texts = [c['content'] for c in fixed_chunks]
            logger.info("Generating embeddings for fixed chunks...")
            fixed_embeddings = embedder.embed_texts(fixed_texts)

            logger.info("Storing fixed chunks in database...")
            retriever.add_chunks(fixed_chunks, fixed_embeddings, strategy="fixed")

        # 2 & 3. Process with Semantic Chunker
        logger.info("Processing with Semantic Chunker...")
        semantic_chunker = SemanticChunker(embed_fn=embedder.embed_texts)
        semantic_chunks = semantic_chunker.chunk(documents)

        if semantic_chunks:
            semantic_texts = [c['content'] for c in semantic_chunks]
            logger.info("Generating embeddings for semantic chunks...")
            semantic_embeddings = embedder.embed_texts(semantic_texts)

            logger.info("Storing semantic chunks in database...")
            retriever.add_chunks(semantic_chunks, semantic_embeddings, strategy="semantic")

        logger.info("Ingestion pipeline completed successfully.")

    except Exception as e:
        logger.error(f"Ingestion pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()
