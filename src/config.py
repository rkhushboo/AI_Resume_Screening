"""Configuration utilities for the AI Resume Screening Assistant.

Responsibilities:
- Load environment variables from a `.env` file using `python-dotenv`.
- Expose project directory paths using `pathlib`.
- Create required folders automatically if missing.
- Configure application logging (console + rotating file handler).
- Expose reusable constants such as `GOOGLE_API_KEY`.

This module intentionally keeps runtime side-effects minimal and provides a
`Config` class and a module-level `config` singleton for convenience.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Final
import logging
from logging.handlers import RotatingFileHandler
import os

from dotenv import load_dotenv


@dataclass
class Config:
    """Application configuration container.

    Args:
        env_path: Optional path to a .env file. If not provided, the project
            root's `.env` file will be used if present.
    """

    env_path: Optional[Path] = None

    def __post_init__(self) -> None:
        # Determine project root (two levels up from this file: project/src/config.py)
        self._project_root: Final[Path] = Path(__file__).resolve().parent.parent

        # Resolve .env path
        env_file = self.env_path or (self._project_root / ".env")
        try:
            load_dotenv(dotenv_path=env_file)
        except Exception as exc:  # pragma: no cover - defensive
            logging.getLogger(__name__).warning("Failed to load .env from %s: %s", env_file, exc)

        # Environment-backed secrets
        try:
            import streamlit as st
            self.GOOGLE_API_KEY = st.secrets.get(
                "GOOGLE_API_KEY",
                os.getenv("GOOGLE_API_KEY")
            )
        except Exception:
            self.GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

        # Directories
        self.SRC_DIR: Final[Path] = self._project_root / "src"
        self.DATA_DIR: Final[Path] = self._project_root / "data"
        self.RESUMES_DIR: Final[Path] = self.DATA_DIR / "resumes"
        self.VECTORSTORES_DIR: Final[Path] = self._project_root / "vectorstores"
        self.LOG_DIR: Final[Path] = self._project_root / "logs"

        # Ensure directories exist
        for p in (self.SRC_DIR, self.DATA_DIR, self.RESUMES_DIR, self.VECTORSTORES_DIR, self.LOG_DIR):
            try:
                p.mkdir(parents=True, exist_ok=True)
            except Exception as exc:  # pragma: no cover - defensive
                logging.getLogger(__name__).error("Failed to create directory %s: %s", p, exc)

        # Configure logging
        self._configure_logging()

    def _configure_logging(self) -> None:
        """Configure application logging with a stream and rotating file handler."""
        logger = logging.getLogger("ai_resume_screening")
        if logger.handlers:
            # Assume already configured
            return

        logger.setLevel(logging.INFO)

        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        try:
            log_file = self.LOG_DIR / "app.log"
            fh = RotatingFileHandler(str(log_file), maxBytes=5_242_880, backupCount=5, encoding="utf-8")
            fh.setLevel(logging.INFO)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to create file handler for logging: %s", exc)

    @property
    def PROJECT_ROOT(self) -> Path:
        """Return the project root path."""
        return self._project_root

    def require_api_key(self) -> str:
        """Return the `GOOGLE_API_KEY` or raise `RuntimeError` if not set.

        This helper centralizes the decision to fail fast when the API key is
        required for runtime operations.
        """
        if not self.GOOGLE_API_KEY:
            logging.getLogger("ai_resume_screening").error("GOOGLE_API_KEY is not set in the environment")
            raise RuntimeError("GOOGLE_API_KEY is not set in the environment")
        return self.GOOGLE_API_KEY


# Module-level singleton for convenience in other modules
config = Config()

__all__ = ["Config", "config"]
