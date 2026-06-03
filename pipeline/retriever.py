import logging
import os
import json
from typing import List, Dict, Any, Tuple
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, text
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Base = declarative_base()

class DocumentChunk(Base):
    """SQLAlchemy model for storing document chunks and their embeddings."""
    __tablename__ = 'document_chunks'

    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(Text, nullable=False)
    # 768 is the typical dimension for Gemini embeddings (text-embedding-004 is 768)
    embedding = Column(Vector(768))
    metadata_ = Column("metadata", JSONB) # using metadata_ since metadata is reserved in Base
    strategy = Column(String(50)) # 'fixed' or 'semantic'

class Retriever:
    """Vector store retrieval using PostgreSQL and pgvector."""

    def __init__(self, db_url: str = None):
        """
        Initializes the Retriever and creates tables if they don't exist.

        Args:
            db_url: PostgreSQL connection string. If None, tries to read from DATABASE_URL env var.
        """
        self.db_url = db_url or os.environ.get("DATABASE_URL")
        if not self.db_url:
            raise ValueError("DATABASE_URL environment variable must be set.")

        try:
            self.engine = create_engine(self.db_url)
            self._init_db()
            self.Session = sessionmaker(bind=self.engine)
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    def _init_db(self):
        """Initializes the database schema."""
        try:
            # Create pgvector extension if it doesn't exist
            with self.engine.connect() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()

            Base.metadata.create_all(self.engine)
            logger.info("Database initialized successfully.")
        except Exception as e:
            logger.error(f"Error creating database tables: {e}")
            raise

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]], strategy: str):
        """
        Stores chunks and their embeddings in the vector database.

        Args:
            chunks: List of dictionaries with 'content' and 'metadata'.
            embeddings: List of embedding vectors.
            strategy: Chunking strategy used ('fixed' or 'semantic').
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")

        try:
            with self.Session() as session:
                for chunk, embedding in zip(chunks, embeddings):
                    doc_chunk = DocumentChunk(
                        content=chunk['content'],
                        embedding=embedding,
                        metadata_=chunk['metadata'],
                        strategy=strategy
                    )
                    session.add(doc_chunk)
                session.commit()
                logger.info(f"Successfully added {len(chunks)} chunks for strategy '{strategy}'.")
        except Exception as e:
            logger.error(f"Failed to add chunks to database: {e}")
            raise

    def retrieve(self, query_embedding: List[float], strategy: str = None, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most similar chunks for a given query embedding.

        Args:
            query_embedding: The embedding vector of the search query.
            strategy: Filter by chunking strategy (e.g., 'fixed', 'semantic'). If None, searches all.
            top_k: Number of results to return.

        Returns:
            List of dictionaries containing 'content', 'metadata', and 'score'.
        """
        try:
            with self.Session() as session:
                # pgvector operator <-> calculates L2 distance.
                # Smaller distance = more similar.

                query = session.query(
                    DocumentChunk,
                    DocumentChunk.embedding.l2_distance(query_embedding).label('distance')
                )

                if strategy:
                    query = query.filter(DocumentChunk.strategy == strategy)

                results = query.order_by('distance').limit(top_k).all()

                return [
                    {
                        "content": chunk.content,
                        "metadata": chunk.metadata_,
                        "strategy": chunk.strategy,
                        "distance": float(distance)
                    }
                    for chunk, distance in results
                ]
        except Exception as e:
            logger.error(f"Failed to retrieve chunks: {e}")
            raise
