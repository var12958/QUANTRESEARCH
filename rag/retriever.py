"""
rag/embeddings.py and rag/retriever.py stubs — Phase 6.
"""
from loguru import logger
from urllib.parse import urlparse
import config


class EmbeddingModel:
    """Wrapper around HuggingFace sentence-transformers."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self._model = None
        self._model_name = model_name

    def encode(self, texts: list[str]) -> list:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
            except Exception as e:
                logger.error(f"Embedding model load failed: {e}")
                return []
        return self._model.encode(texts).tolist()


class RAGRetriever:
    """Rank cited evidence acquired by the current research run."""

    def retrieve(self, query: str, company: str, doc_types: list[str] | None = None,
                 *, evidence: list[dict] | None = None) -> list[dict]:
        from sklearn.feature_extraction.text import TfidfVectorizer

        documents = []
        for item in evidence or []:
            url = urlparse(item.get("source_url", ""))
            if url.scheme not in ("https", "http") or not url.hostname:
                continue
            if doc_types and item.get("document_type") not in doc_types:
                continue
            text = " ".join(str(item.get(key, "")) for key in ("claim", "value", "evidence_text"))
            if text.strip():
                documents.append((text, item))
        if not documents:
            return []
        try:
            vectors = TfidfVectorizer(stop_words="english").fit_transform(
                [f"{company} {query}", *[text for text, _ in documents]]
            )
        except ValueError:
            return []
        similarity = (vectors[1:] @ vectors[0].T).toarray().ravel()
        rankings = similarity.argsort()[::-1][:config.RAG_TOP_K]
        return [documents[i][1] for i in rankings if similarity[i] > 0]
