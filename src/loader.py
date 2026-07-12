"""Resume loading utilities.

This module provides a `ResumeLoader` capable of loading one or more PDF
resume files using `PyPDFLoader` from LangChain. Each page of each PDF is
returned as a separate `Document` with metadata containing the original
filename, page number and source path.

The loader is defensive: corrupted or unreadable PDFs are skipped with an
error logged, and non-PDF files are ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Union
import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger("ai_resume_screening.loader")


class ResumeLoader:
    """Load PDF resumes and return LangChain `Document` objects for each page.

    Args:
        paths: A single path (str or Path) or an iterable of paths to PDF files.
        recursive: If True and a path is a directory, all PDFs under it will
            be discovered recursively. (Default: False)
    """

    def __init__(self, paths: Union[str, Path, Iterable[Union[str, Path]]], recursive: bool = False) -> None:
        self._paths_input = paths
        self._recursive = recursive

    def _collect_paths(self) -> List[Path]:
        """Normalize and collect PDF file paths from the provided input.

        Returns:
            A list of existing Path objects pointing to PDF files.
        """
        paths: List[Path] = []

        def add_path(p: Path) -> None:
            if not p.exists():
                logger.warning("Path does not exist, skipping: %s", p)
                return
            if p.is_dir():
                if self._recursive:
                    for child in p.rglob("*.pdf"):
                        paths.append(child)
                else:
                    for child in p.glob("*.pdf"):
                        paths.append(child)
                return
            if p.suffix.lower() != ".pdf":
                logger.info("Not a PDF file, skipping: %s", p)
                return
            paths.append(p)

        if isinstance(self._paths_input, (str, Path)):
            add_path(Path(self._paths_input))
        else:
            for entry in self._paths_input:
                add_path(Path(entry))

        # Deduplicate while preserving order
        seen = set()
        unique: List[Path] = []
        for p in paths:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            unique.append(rp)

        return unique

    def load(self) -> List[Document]:
        """Load documents from the provided paths.

        Returns:
            A list of `Document` objects, one per PDF page across all files.

        Notes:
            - Corrupted PDFs are skipped and logged.
            - Each returned `Document` has metadata keys: `filename`,
              `page_number`, and `source`.
        """
        results: List[Document] = []
        file_paths = self._collect_paths()

        if not file_paths:
            logger.info("No PDF files found to load.")
            return results

        for file_path in file_paths:
            try:
                loader = PyPDFLoader(str(file_path))
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("Failed to initialize PyPDFLoader for %s: %s", file_path, exc)
                continue

            try:
                pages = loader.load()
            except Exception as exc:
                logger.error("Failed to read PDF (skipping): %s — %s", file_path, exc)
                continue

            if not pages:
                logger.warning("No pages extracted from %s", file_path)
                continue

            processed = 0
            for idx, page_doc in enumerate(pages, start=1):
                try:
                    content = getattr(page_doc, "page_content", None) or getattr(page_doc, "content", "")
                    metadata = {
                        "filename": file_path.name,
                        "page_number": idx,
                        "source": str(file_path.resolve()),
                    }
                    doc = Document(page_content=content, metadata=metadata)
                    results.append(doc)
                    processed += 1
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception("Failed to build Document for %s page %s: %s", file_path, idx, exc)

            logger.info("Processed file: %s — pages: %d", file_path, processed)

        return results


__all__ = ["ResumeLoader"]

