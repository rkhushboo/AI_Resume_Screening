"""Gemini LLM integration using ChatGoogleGenerativeAI.

Provides `GeminiManager` which wraps `ChatGoogleGenerativeAI` (Gemini
2.5 Flash) and exposes a resilient `invoke` method with retries.
"""

from __future__ import annotations

from typing import Optional
import logging
import time

from langchain_core.messages import HumanMessage

from .config import config

logger = logging.getLogger("ai_resume_screening.llm")


try:
    # langchain-google-genai package integration
    from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore
except Exception:  # pragma: no cover - import-time fallback
    ChatGoogleGenerativeAI = None  # type: ignore


class GeminiManager:
    """Manager for invoking Gemini 2.5 Flash via ChatGoogleGenerativeAI.

    Args:
        temperature: Sampling temperature (default: 0.2).
        model_name: Model id to use (default: "gemini-2.5-flash").
        max_retries: Default number of retries for failed calls.
        backoff_factor: Exponential backoff base in seconds.
    """

    def __init__(
        self,
        temperature: float = 0.2,
        model_name: str = "gemini-2.5-flash",
        max_retries: int = 3,
        backoff_factor: float = 1.0,
    ) -> None:
        if ChatGoogleGenerativeAI is None:
            logger.error("ChatGoogleGenerativeAI is not available. Ensure langchain-google-genai is installed.")
            raise RuntimeError("langchain-google-genai is required but not installed")

        self.temperature = float(temperature)
        self.model_name = model_name
        self.max_retries = int(max_retries)
        self.backoff_factor = float(backoff_factor)

        self._client: Optional[ChatGoogleGenerativeAI] = None

    def _init_client(self) -> ChatGoogleGenerativeAI:
        """Initialize the ChatGoogleGenerativeAI client using the API key from config."""
        if self._client is not None:
            return self._client

        api_key = None
        try:
            api_key = config.require_api_key()
        except Exception as exc:
            logger.exception("Failed to obtain GOOGLE_API_KEY from config: %s", exc)
            raise

        try:
            self._client = ChatGoogleGenerativeAI(
                google_api_key=api_key,
                model=self.model_name,
                temperature=self.temperature,
            )
            logger.info("Initialized Gemini client (model=%s)", self.model_name)
            return self._client
        except TypeError:
            # Fallback argument names
            try:
                self._client = ChatGoogleGenerativeAI(
                    google_api_key=api_key,
                    model=self.model_name,
                    temperature=self.temperature,
                )
                logger.info("Initialized Gemini client (model=%s) via fallback args", self.model_name)
                return self._client
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Failed to initialize ChatGoogleGenerativeAI client: %s", exc)
                raise
        except Exception as exc:
            logger.exception("Failed to initialize ChatGoogleGenerativeAI client: %s", exc)
            raise

    def invoke(self, prompt: str, max_retries: Optional[int] = None, timeout: Optional[float] = None) -> str:
        """Invoke the Gemini model with the provided prompt.

        Args:
            prompt: The text prompt to send to Gemini.
            max_retries: Override default max retries for this call.
            timeout: Optional per-call timeout in seconds (best-effort).

        Returns:
            The model's text response.

        Raises:
            Exception if all retries fail.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")

        client = self._init_client()
        attempts = 0
        max_attempts = int(max_retries) if max_retries is not None else self.max_retries

        last_exc: Optional[Exception] = None
        while attempts <= max_attempts:
            try:
                attempts += 1
                response = client.invoke([HumanMessage(content=prompt)])
                if hasattr(response, "content"):
                    content = response.content
                    if isinstance(content, list):
                        return "\n".join(str(part) for part in content)
                    return str(content)
                return str(response)

            except KeyboardInterrupt:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning("Gemini invocation failed on attempt %d/%d: %s", attempts, max_attempts, exc)
                if attempts > max_attempts:
                    logger.error("Exceeded max retries (%d) for Gemini invocation", max_attempts)
                    break
                backoff = self.backoff_factor * (2 ** (attempts - 1))
                logger.info("Retrying after %.1f seconds...", backoff)
                time.sleep(backoff)

        # If we reach here, all attempts failed
        logger.exception("Gemini invocation failed after %d attempts", attempts)
        if last_exc:
            raise last_exc
        raise RuntimeError("Gemini invocation failed for unknown reasons")


__all__ = ["GeminiManager"]
