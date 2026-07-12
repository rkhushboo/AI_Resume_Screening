"""Text splitting utilities using RecursiveCharacterTextSplitter.

This module exposes `ResumeSplitter`, a reusable utility that splits
LangChain `Document` objects into chunks using
`RecursiveCharacterTextSplitter`. Metadata from the original documents is
preserved and augmented with chunk-specific information.
"""

from __future__ import annotations

from typing import Iterable, List, Optional
import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("ai_resume_screening.splitter")


class ResumeSplitter:
    """Split resume Documents into smaller chunks while preserving metadata.

    Args:
        chunk_size: Maximum size of each chunk (default: 1000).
        chunk_overlap: Overlap between chunks (default: 200).
        separators: Optional list of separators passed to the splitter.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, separators: Optional[List[str]] = None) -> None:
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.separators = separators

        try:
            if separators:
                self._splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=separators,
                )
            else:
                self._splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Failed to initialize RecursiveCharacterTextSplitter: %s", exc)
            raise

    def split_documents(self, documents: Iterable[Document]) -> List[Document]:
        """Split an iterable of `Document` into chunked `Document`s.

        Each resulting `Document` preserves the original metadata and adds
        two keys:
        - `chunk_index`: the 1-based index of the chunk within the source
        - `chunk_source`: identifier of the source document (if present)

        Args:
            documents: An iterable of LangChain `Document` objects.

        Returns:
            A list of chunked `Document` objects.
        """
        docs_list = list(documents)
        if not docs_list:
            logger.debug("No documents provided to split_documents.")
            return []

        try:
            # RecursiveCharacterTextSplitter supports splitting a list of
            # Documents and will preserve metadata; use its helper.
            chunked = self._splitter.split_documents(docs_list)
        except Exception as exc:
            logger.exception("Error during splitting documents: %s", exc)
            raise

        # Ensure metadata is preserved and augment with chunk info where
        # possible. The splitter should pass through original metadata, but
        # we defensively add chunk indices grouped by source `source` or
        # filename if available.
        augmented: List[Document] = []
        # We will group chunks by their source path to compute indices
        # per source document.
        try:
            # Build mapping from source -> list of chunks
            source_map = {}
            for chunk in chunked:
                meta = dict(chunk.metadata or {})
                source = meta.get("source") or meta.get("filename") or "__unknown_source__"
                source_map.setdefault(source, []).append((chunk, meta))

            for source, chunk_entries in source_map.items():
                for idx, (chunk, meta) in enumerate(chunk_entries, start=1):
                    new_meta = dict(meta)
                    new_meta.setdefault("chunk_index", idx)
                    new_meta.setdefault("chunk_source", source)
                    new_doc = Document(page_content=chunk.page_content, metadata=new_meta)
                    augmented.append(new_doc)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Failed to augment chunk metadata: %s", exc)
            # Fallback to returning raw chunked documents
            return chunked

        logger.info("Split %d documents into %d chunks", len(docs_list), len(augmented))
        return augmented


__all__ = ["ResumeSplitter"]

