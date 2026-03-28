"""Hybrid retrieval combining dense and sparse methods."""

import logging
from typing import Optional
from rank_bm25 import BM25Okapi

from src.rag.indexer import DocumentIndexer
from src.config import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """Combine dense (vector) and sparse (BM25) retrieval."""

    def __init__(
        self,
        dense_indexer: Optional[DocumentIndexer] = None,
        dense_weight: float = 0.7,
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_indexer: Dense vector indexer.
            dense_weight: Weight for dense scores (sparse gets 1 - dense_weight).
        """
        self.dense_indexer = dense_indexer or DocumentIndexer()
        self.dense_weight = dense_weight
        self.sparse_weight = 1 - dense_weight
        self.bm25 = None
        self.documents = []

    def index_documents(self, documents: list[str]) -> None:
        """
        Index documents for both dense and sparse retrieval.
        
        Args:
            documents: List of document texts.
        """
        logger.info(f"Indexing {len(documents)} documents for hybrid retrieval")
        
        # Dense indexing
        self.dense_indexer.add_documents(documents)
        
        # Sparse indexing (BM25)
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents
        
        logger.info("Hybrid indexing complete")

    def search(self, query: str, k: int = 5) -> list[tuple[str, float, dict]]:
        """
        Perform hybrid search.
        
        Args:
            query: Query text.
            k: Number of results.
            
        Returns:
            List of (document, score, metadata) tuples.
        """
        if self.bm25 is None:
            raise ValueError("Index not initialized")
        
        # Dense retrieval
        dense_results = self.dense_indexer.search(query, k=k * 2)
        
        # Sparse retrieval
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Combine scores
        doc_scores = {}
        
        # Add dense scores
        for doc, score, metadata in dense_results:
            if doc in self.documents:
                idx = self.documents.index(doc)
                doc_scores[idx] = self.dense_weight * score
        
        # Add sparse scores
        for idx, score in enumerate(bm25_scores):
            if idx in doc_scores:
                doc_scores[idx] += self.sparse_weight * score
            else:
                doc_scores[idx] = self.sparse_weight * score
        
        # Sort and get top-k
        sorted_indices = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        # Prepare results
        results = []
        for idx, score in sorted_indices:
            if idx < len(self.documents):
                metadata = self.dense_indexer.metadata[idx] if idx < len(self.dense_indexer.metadata) else {}
                results.append((
                    self.documents[idx],
                    score,
                    metadata,
                ))
        
        return results


def retrieve_context(
    query: str, retriever: HybridRetriever, k: int = 3
) -> str:
    """
    Retrieve context for RAG.
    
    Args:
        query: User query.
        retriever: Hybrid retriever instance.
        k: Number of documents to retrieve.
        
    Returns:
        Concatenated context string.
    """
    results = retriever.search(query, k=k)
    
    context_parts = []
    for idx, (doc, score, metadata) in enumerate(results, 1):
        source = metadata.get("source", "Unknown")
        context_parts.append(f"[Document {idx}] (Source: {source})\n{doc}\n")
    
    return "\n".join(context_parts)
