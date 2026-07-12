"""FAISS VectorStore manager.

Provides `VectorStoreManager` to create, load, save, and incrementally update
FAISS vectorstores persisted under the project's `vectorstores/` directory.

The manager uses an `EmbeddingManager` instance to obtain embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import logging

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from .config import config
from .embeddings import EmbeddingManager

logger = logging.getLogger("ai_resume_screening.vectorstore")


class VectorStoreManager:
    """Manage FAISS vectorstores persisted locally.

    Args:
        embeddings: An `EmbeddingManager` instance used to compute embeddings.
        store_root: Optional root directory for storing FAISS indexes. If not
            provided, will use `config.VECTORSTORES_DIR`.
    """

    def __init__(self, embeddings: EmbeddingManager, store_root: Optional[Path] = None) -> None:
        self.embeddings = embeddings
        self.store_root: Path = (store_root or config.VECTORSTORES_DIR).resolve()
        try:
            self.store_root.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Unable to create vectorstore root directory %s: %s", self.store_root, exc)
            raise

    def _index_path(self, name: str) -> Path:
        return self.store_root / name

    def create_vectorstore(self, documents: Iterable[Document], name: str = "default") -> FAISS:
        """Create a new FAISS vectorstore from documents and persist it.

        Args:
            documents: Iterable of LangChain `Document` objects.
            name: Name of the index directory under `vectorstores/`.

        Returns:
            The created `FAISS` vectorstore instance.
        """
        docs_list = list(documents)
        if not docs_list:
            logger.error("No documents provided to create_vectorstore('%s')", name)
            raise ValueError("documents must not be empty")

        try:
            embedder = self.embeddings.load_model()
            vs = FAISS.from_documents(docs_list, embedding=embedder)
            self.save_vectorstore(vs, name=name)
            logger.info("Created and saved vectorstore '%s' (%d docs)", name, len(docs_list))
            return vs
        except Exception as exc:
            logger.exception("Failed to create vectorstore '%s': %s", name, exc)
            raise

    def load_vectorstore(self, name: str = "default") -> Optional[FAISS]:
        """Load an existing FAISS vectorstore by name.

        Uses `allow_dangerous_deserialization=True` during loading as required
        for certain FAISS serialized indexes. This flag is only used here.

        Returns None if the index directory does not exist.
        """
        idx_path = self._index_path(name)
        if not idx_path.exists() or not idx_path.is_dir():
            logger.info("Vectorstore '%s' does not exist at %s", name, idx_path)
            return None

        try:
            embedder = self.embeddings.load_model()
            # allow_dangerous_deserialization is required to read some FAISS files
            vs = FAISS.load_local(str(idx_path), embeddings=embedder, allow_dangerous_deserialization=True)
            logger.info("Loaded vectorstore '%s' from %s", name, idx_path)
            return vs
        except Exception as exc:
            logger.exception("Failed to load vectorstore '%s' from %s: %s", name, idx_path, exc)
            raise

    def save_vectorstore(self, vs: FAISS, name: str = "default") -> Path:
        """Persist a FAISS vectorstore to disk under the given name.

        Returns the path to the saved index directory.
        """
        idx_path = self._index_path(name)
        try:
            idx_path.mkdir(parents=True, exist_ok=True)
            vs.save_local(str(idx_path))
            logger.info("Saved vectorstore '%s' to %s", name, idx_path)
            return idx_path
        except Exception as exc:
            logger.exception("Failed to save vectorstore '%s' to %s: %s", name, idx_path, exc)
            raise

    def add_documents(self, documents: Iterable[Document], name: str = "default") -> FAISS:
        """Add documents to an existing vectorstore, creating it if necessary.

        Supports incremental updates by loading the existing vectorstore if
        present and calling `add_documents`. The updated store is persisted
        before being returned.
        """
        docs_list = list(documents)
        if not docs_list:
            logger.warning("No documents provided to add_documents('%s'), nothing to add", name)
            existing = self.load_vectorstore(name)
            if existing is None:
                raise ValueError("No documents provided and no existing vectorstore to update")
            return existing

        try:
            vs = self.load_vectorstore(name)
            embedder = self.embeddings.load_model()
            if vs is None:
                logger.info("Vectorstore '%s' not found. Creating new one.", name)
                vs = FAISS.from_documents(docs_list, embedding=embedder)
            else:
                vs.add_documents(docs_list)

            self.save_vectorstore(vs, name=name)
            logger.info("Added %d documents to vectorstore '%s'", len(docs_list), name)
            return vs
        except Exception as exc:
            logger.exception("Failed to add documents to vectorstore '%s': %s", name, exc)
            raise


__all__ = ["VectorStoreManager"]
