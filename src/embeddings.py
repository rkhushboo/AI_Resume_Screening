"""Embeddings configuration using HuggingFace sentence-transformers.

Provides `EmbeddingManager`, a thin wrapper around HuggingFace
`sentence-transformers/all-MiniLM-L6-v2` embeddings. This module performs
lazy model loading and exposes helpers to embed documents and queries.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Union
import logging

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

logger = logging.getLogger("ai_resume_screening.embeddings")


class EmbeddingManager:
    """Manage a HuggingFace embeddings model with lazy loading.

    Args:
        model_name: The HuggingFace model name to use. Defaults to
            `sentence-transformers/all-MiniLM-L6-v2`.
        model_kwargs: Optional keyword arguments forwarded to the
            `HuggingFaceEmbeddings` constructor.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", model_kwargs: Optional[dict] = None) -> None:
        self.model_name: str = model_name
        self.model_kwargs: dict = model_kwargs.copy() if model_kwargs else {}
        self._client: Optional[HuggingFaceEmbeddings] = None

    def load_model(self) -> HuggingFaceEmbeddings:
        """Lazily load and return the `HuggingFaceEmbeddings` instance.

        Returns:
            The loaded `HuggingFaceEmbeddings` instance.

        Raises:
            Exception: If model initialization fails.
        """
        if self._client is not None:
            return self._client

        try:
            self._client = HuggingFaceEmbeddings(model_name=self.model_name, **self.model_kwargs)
            logger.info("Loaded embeddings model: %s", self.model_name)
            return self._client
        except Exception as exc:
            logger.exception("Failed to load embeddings model %s: %s", self.model_name, exc)
            raise

    def embed_documents(self, documents: Iterable[Union[Document, str]]) -> List[List[float]]:
        """Embed a sequence of documents or strings.

        Args:
            documents: Iterable of `Document` or raw text strings.

        Returns:
            A list of embedding vectors, one per input item.
        """
        texts: List[str] = []
        for item in documents:
            if isinstance(item, Document):
                texts.append(item.page_content)
            elif isinstance(item, str):
                texts.append(item)
            else:
                raise TypeError(f"Unsupported document type: {type(item)!r}")

        if not texts:
            return []

        model = self.load_model()
        try:
            embeddings = model.embed_documents(texts)
            return embeddings
        except Exception as exc:
            logger.exception("Failed to embed documents: %s", exc)
            raise

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string.

        Args:
            query: The query text to embed.

        Returns:
            A vector embedding for the query.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        model = self.load_model()
        try:
            return model.embed_query(query)
        except Exception as exc:
            logger.exception("Failed to embed query: %s", exc)
            raise


__all__ = ["EmbeddingManager"]
