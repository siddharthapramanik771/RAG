"""
Services package for Hybrid RAG & Re-ranking Engine.
Provides lazy-loaded service accessors to prevent eager imports of heavy ML frameworks.
"""

from typing import Any

__all__ = [
    "get_embedding_service",
    "EmbeddingService",
    "get_vector_db_service",
    "VectorDBService",
    "get_bm25_service",
    "BM25Service",
    "chunk_document",
    "SemanticChunker",
    "SlidingWindowChunker",
    "enrich_chunks_with_context",
    "get_contextualizer",
    "get_reranker_service",
    "CrossEncoderReranker",
    "get_hybrid_engine",
    "HybridSearchEngine",
]

def __getattr__(name: str) -> Any:
    if name in ("get_embedding_service", "EmbeddingService"):
        from .embeddings import get_embedding_service, EmbeddingService
        return locals()[name]
    if name in ("get_vector_db_service", "VectorDBService"):
        from .vector_db import get_vector_db_service, VectorDBService
        return locals()[name]
    if name in ("get_bm25_service", "BM25Service"):
        from .bm25 import get_bm25_service, BM25Service
        return locals()[name]
    if name in ("chunk_document", "SemanticChunker", "SlidingWindowChunker"):
        from .chunking import chunk_document, SemanticChunker, SlidingWindowChunker
        return locals()[name]
    if name in ("enrich_chunks_with_context", "get_contextualizer"):
        from .contextual import enrich_chunks_with_context, get_contextualizer
        return locals()[name]
    if name in ("get_reranker_service", "CrossEncoderReranker"):
        from .reranker import get_reranker_service, CrossEncoderReranker
        return locals()[name]
    if name in ("get_hybrid_engine", "HybridSearchEngine"):
        from .hybrid import get_hybrid_engine, HybridSearchEngine
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
