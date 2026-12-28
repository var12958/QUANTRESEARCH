"""
RAG Vector Store — Phase 6 implementation stub.
Uses FAISS for local vector storage with HuggingFace embeddings.
"""
from loguru import logger
import config


class VectorStore:
    """FAISS-backed vector store. Full implementation in Phase 6."""

    def __init__(self):
        self._store = None
        self._embeddings = None

    def _init_embeddings(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._embeddings = SentenceTransformer(config.EMBEDDING_MODEL)
            logger.info(f"Embeddings initialized: {config.EMBEDDING_MODEL}")
        except ImportError:
            logger.warning("sentence-transformers not installed. RAG unavailable.")

    def add_documents(self, texts: list[str], metadatas: list[dict] = None):
        """Add documents to the vector store."""
        raise NotImplementedError("Vector store will be fully implemented in Phase 6.")

    def similarity_search(self, query: str, k: int = config.RAG_TOP_K) -> list[dict]:
        """Search for similar documents."""
        raise NotImplementedError("Vector store will be fully implemented in Phase 6.")

    def is_available(self) -> bool:
        return False  # Phase 6
