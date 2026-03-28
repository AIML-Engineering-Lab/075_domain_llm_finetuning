"""RAG indexing for document retrieval."""

import logging
from pathlib import Path
from typing import Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.config import settings, get_logger

logger = get_logger(__name__)


class DocumentIndexer:
    """Index documents for retrieval."""

    def __init__(self, embedding_model: Optional[str] = None):
        """
        Initialize indexer.
        
        Args:
            embedding_model: Name of sentence transformer model.
        """
        self.embedding_model_name = embedding_model or settings.EMBEDDING_MODEL
        self.encoder = None
        self.index = None
        self.documents = []
        self.metadata = []

    def load_encoder(self) -> None:
        """Load sentence transformer model."""
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.encoder = SentenceTransformer(self.embedding_model_name)
        logger.info("Embedding model loaded")

    def create_index(self, dimension: int) -> None:
        """
        Create FAISS index.
        
        Args:
            dimension: Embedding dimension.
        """
        logger.info(f"Creating FAISS index with dimension {dimension}")
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        logger.info("FAISS index created")

    def add_documents(
        self,
        documents: list[str],
        metadata: Optional[list[dict]] = None,
        batch_size: int = 32,
    ) -> None:
        """
        Add documents to index.
        
        Args:
            documents: List of document texts.
            metadata: Optional metadata for each document.
            batch_size: Batch size for embedding generation.
        """
        logger.info(f"Adding {len(documents)} documents to index")
        
        if self.encoder is None:
            self.load_encoder()
        
        # Generate embeddings
        embeddings = self.encoder.encode(
            documents,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index if needed
        if self.index is None:
            self.create_index(embeddings.shape[1])
        
        # Add to index
        self.index.add(embeddings)
        
        # Store documents and metadata
        self.documents.extend(documents)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in documents])
        
        logger.info(f"Index now contains {len(self.documents)} documents")

    def search(
        self, query: str, k: int = 5
    ) -> list[tuple[str, float, dict]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text.
            k: Number of results to return.
            
        Returns:
            List of (document, score, metadata) tuples.
        """
        if self.encoder is None or self.index is None:
            raise ValueError("Index not initialized")
        
        # Encode query
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                results.append((
                    self.documents[idx],
                    float(score),
                    self.metadata[idx],
                ))
        
        return results

    def save(self, path: Path) -> None:
        """Save index and metadata."""
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(path / "index.faiss"))
        
        # Save documents and metadata
        import json
        with open(path / "documents.json", "w") as f:
            json.dump({
                "documents": self.documents,
                "metadata": self.metadata,
            }, f)
        
        logger.info(f"Index saved to {path}")

    def load(self, path: Path) -> None:
        """Load index and metadata."""
        if self.encoder is None:
            self.load_encoder()
        
        # Load FAISS index
        self.index = faiss.read_index(str(path / "index.faiss"))
        
        # Load documents and metadata
        import json
        with open(path / "documents.json", "r") as f:
            data = json.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]
        
        logger.info(f"Index loaded from {path}")
