"""Retriever utilities to query the vectorstore and return relevant docs.

This module exposes `ResumeRetriever`, a small helper that performs
similarity-based searches against a FAISS vectorstore and returns the most
relevant resume chunks. The retriever supports configurable search types and
returns source metadata alongside results.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union
import logging

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from .vectorstore import VectorStoreManager

logger = logging.getLogger("ai_resume_screening.retriever")


class ResumeRetriever:
    """Perform similarity searches over a FAISS vectorstore.

    Args:
        vectorstore_manager: An instance of `VectorStoreManager` used to load
            or create vectorstores.
        index_name: The name of the index to operate on (default: "default").
    """

    def __init__(self, vectorstore_manager: VectorStoreManager, index_name: str = "default") -> None:
        self.vs_manager = vectorstore_manager
        self.index_name = index_name

    def _ensure_store(self) -> FAISS:
        """Load the FAISS vectorstore, raising if unavailable."""
        vs = self.vs_manager.load_vectorstore(self.index_name)
        if vs is None:
            logger.error("Vectorstore '%s' not found", self.index_name)
            raise RuntimeError(f"Vectorstore '{self.index_name}' not found")
        return vs

    def search(
        self,
        query: str,
        top_k: int = 5,
        search_type: str = "similarity",
        fetch_k: Optional[int] = None,
    ) -> Union[List[Document], List[Tuple[Document, float]]]:
        """Search the vectorstore and return relevant resume chunks.

        Args:
            query: The text query to search for.
            top_k: Number of top results to return (default: 5).
            search_type: One of 'similarity', 'similarity_with_score', or 'mmr'.
            fetch_k: Only for 'mmr' search: number of candidate results to fetch
                before applying MMR. If not provided, a reasonable default is used.

        Returns:
            - For 'similarity': a list of `Document` objects.
            - For 'similarity_with_score': a list of tuples `(Document, score)`.
            - For 'mmr': a list of `Document` objects resulting from MMR.
        """
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")

        try:
            vs = self._ensure_store()
        except Exception:
            logger.exception("Failed to load vectorstore for search")
            raise

        try:
            if search_type == "similarity":
                docs = vs.similarity_search(query, k=top_k)
                logger.info("Similarity search returned %d documents for query", len(docs))
                return docs

            if search_type == "similarity_with_score":
                results = vs.similarity_search_with_score(query, k=top_k)
                logger.info("Similarity-with-score search returned %d results", len(results))
                return results

            if search_type == "mmr":
                fk = fetch_k or max(top_k * 2, 10)
                docs = vs.max_marginal_relevance_search(query, k=top_k, fetch_k=fk)
                logger.info("MMR search returned %d documents (fetch_k=%d)", len(docs), fk)
                return docs

            raise ValueError("Unsupported search_type: %s" % (search_type,))
        except Exception as exc:
            logger.exception("Search failed for query '%s': %s", query, exc)
            raise


__all__ = ["ResumeRetriever"]

