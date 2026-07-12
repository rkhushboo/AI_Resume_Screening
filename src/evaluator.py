"""Evaluation pipeline for resume screening.

This module provides `ResumeEvaluator`, which orchestrates the complete
resume evaluation workflow:
  1. Retrieve relevant resume chunks via ResumeRetriever
  2. Build resume context from retrieved documents
  3. Create a LangChain chain: PromptTemplate -> Gemini -> PydanticOutputParser
  4. Invoke the chain to get structured ResumeEvaluation output
  5. Handle errors gracefully with fallback evaluations

The pipeline integrates:
  - Retrieval (FAISS + HuggingFace embeddings)
  - Prompting (LangChain PromptTemplate with format_instructions)
  - LLM invocation (Gemini 2.5 Flash via ChatGoogleGenerativeAI)
  - Output parsing (LangChain PydanticOutputParser with Pydantic v2)

All evaluation steps are logged for debugging and audit trails.
"""

from __future__ import annotations

from typing import List, Optional, Any
import logging

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from .retriever import ResumeRetriever
from .prompts import get_resume_evaluation_prompt
from .llm import GeminiManager
from .parser import parse_evaluation, ResumeEvaluation, Recommendation, get_pydantic_output_parser

logger = logging.getLogger("ai_resume_screening.evaluator")


class ResumeEvaluator:
    """Orchestrates the complete resume evaluation pipeline.

    The evaluation workflow follows these steps:
      1. Retrieve relevant resume chunks via ResumeRetriever
      2. Build resume context string from retrieved documents
      3. Create a LangChain chain: PromptTemplate -> Gemini -> PydanticOutputParser
      4. Invoke the chain with resume context and job description
      5. Return validated ResumeEvaluation (or fallback on error)

    Attributes:
        retriever: ResumeRetriever instance for fetching resume chunks.
        llm: GeminiManager instance for invoking Gemini model.

    Example:
        >>> evaluator = ResumeEvaluator(retriever, gemini)
        >>> evaluation = evaluator.evaluate(
        ...     job_description="Python engineer needed",
        ...     retrieval_query="John Smith",
        ...     top_k=5
        ... )
        >>> print(evaluation.overall_match_score)  # 0-100
    """

    def __init__(self, retriever: ResumeRetriever, llm: GeminiManager) -> None:
        """Initialize the evaluator with a retriever and LLM manager.

        Args:
            retriever: ResumeRetriever instance for semantic search.
            llm: GeminiManager instance wrapping ChatGoogleGenerativeAI.
        """
        self.retriever = retriever
        self.llm = llm

        # Initialize parser and prompt
        self.parser = get_pydantic_output_parser()
        self.prompt_template = get_resume_evaluation_prompt(self.parser)
        logger.info("ResumeEvaluator initialized with prompt and parser")

    def _build_resume_context(self, docs: List[Document]) -> str:
        """Build a formatted resume context string from retrieved documents.

        Preserves document metadata (filename, page number, source) by inserting
        simple separators between chunks. This helps Gemini trace evidence back
        to specific resume sections.

        Args:
            docs: List of Document objects retrieved by the retriever.

        Returns:
            Formatted string combining all document content with metadata headers.
        """
        parts: List[str] = []
        for doc in docs:
            meta = doc.metadata or {}
            header = []

            # Build metadata header
            if meta.get("filename"):
                header.append(f"Filename: {meta.get('filename')}")
            if meta.get("page_number"):
                header.append(f"Page: {meta.get('page_number')}")
            if meta.get("source"):
                header.append(f"Source: {meta.get('source')}")

            # Add header if any metadata exists
            if header:
                parts.append(" | ".join(header))

            # Add document content
            parts.append(doc.page_content or "")

            # Add separator between documents
            parts.append("\n---\n")

        return "\n".join(parts).strip()

    def evaluate(
        self,
        job_description: str,
        retrieval_query: str,
        top_k: int = 5,
    ) -> ResumeEvaluation:
        """Evaluate a candidate's resume against a job description.

        This method:
          1. Retrieves relevant resume chunks using semantic search
          2. Formats retrieved content into resume context
          3. Runs the evaluation chain: Prompt -> Gemini -> Parser
          4. Returns validated ResumeEvaluation or graceful fallback

        Args:
            job_description: The job posting description to match against.
            retrieval_query: Query used to retrieve relevant resume chunks
                           (typically candidate name or identifier).
            top_k: Number of document chunks to retrieve (default: 5).

        Returns:
            Validated ResumeEvaluation object. On error, returns a fallback
            ResumeEvaluation with diagnostic information.

        Example:
            >>> evaluation = evaluator.evaluate(
            ...     job_description="Software Engineer - Python, Django",
            ...     retrieval_query="Alice Johnson",
            ...     top_k=5
            ... )
            >>> print(f"Match: {evaluation.overall_match_score}%")
        """
        logger.info(
            "Starting evaluation for query='%s' (top_k=%d)",
            retrieval_query,
            top_k,
        )

        # Stage 1: Retrieve relevant resume chunks
        try:
            docs = self.retriever.search(retrieval_query, top_k=top_k, search_type="similarity")

            # Normalize retriever output (may return tuples with scores)
            if docs and isinstance(docs[0], tuple):
                docs = [d for (d, _) in docs]  # type: ignore

            logger.info(
                "Retrieved %d document chunks for query '%s'",
                len(docs),
                retrieval_query,
            )
        except Exception as exc:
            logger.exception("Retriever failed for query '%s': %s", retrieval_query, exc)
            return self._fallback_evaluation(
                reason=f"Retriever error: {exc}",
                error_type="retrieval_error",
            )

        if not docs:
            logger.warning("No documents retrieved for query '%s'", retrieval_query)
            return self._fallback_evaluation(
                reason="No documents retrieved for candidate",
                error_type="no_documents",
            )

        # Stage 2: Build resume context from retrieved documents
        try:
            resume_context = self._build_resume_context(docs)
            logger.debug("Built resume context (length=%d)", len(resume_context))
        except Exception as exc:
            logger.exception("Failed to build resume context: %s", exc)
            return self._fallback_evaluation(
                reason=f"Context building error: {exc}",
                error_type="context_error",
            )

        # Stage 3: Create and invoke the evaluation chain
        try:
            # Instantiate the LLM (ChatGoogleGenerativeAI via GeminiManager)
            llm_client = self.llm._init_client()

            # Create the evaluation chain:
            # PromptTemplate -> Gemini -> PydanticOutputParser
            evaluation_chain = self.prompt_template | llm_client | self.parser

            logger.debug("Invoking evaluation chain with Gemini")

            # Invoke the chain with input variables
            evaluation = evaluation_chain.invoke(
                {
                    "resume_context": resume_context,
                    "job_description": job_description,
                }
            )

            if not isinstance(evaluation, ResumeEvaluation):
                logger.error(
                    "Chain returned unexpected type: %s (expected ResumeEvaluation)",
                    type(evaluation).__name__,
                )
                # Attempt to coerce if it's a dict
                if isinstance(evaluation, dict):
                    logger.debug("Attempting to validate dict as ResumeEvaluation")
                    evaluation = ResumeEvaluation.model_validate(evaluation)
                else:
                    raise TypeError(f"Expected ResumeEvaluation, got {type(evaluation).__name__}")

            logger.info(
                "Successfully evaluated resume: overall_match_score=%d",
                evaluation.overall_match_score,
            )
            return evaluation

        except OutputParserException as exc:
            logger.exception("Output parser error: %s", exc)
            return self._fallback_evaluation(
                reason=f"Output parsing error: {exc}",
                error_type="parsing_error",
            )
        except ValidationError as exc:
            logger.exception("Pydantic validation error: %s", exc)
            return self._fallback_evaluation(
                reason=f"Validation error: {exc}",
                error_type="validation_error",
            )
        except Exception as exc:
            logger.exception("Unexpected error during evaluation: %s", exc)
            return self._fallback_evaluation(
                reason=f"Evaluation pipeline error: {exc}",
                error_type="pipeline_error",
            )

    def _fallback_evaluation(
        self,
        reason: str,
        error_type: str = "unknown_error",
    ) -> ResumeEvaluation:
        """Generate a fallback ResumeEvaluation when the pipeline fails.

        This ensures the app always returns a valid ResumeEvaluation even when
        errors occur. The fallback includes diagnostic information and is
        marked as incomplete.

        Args:
            reason: Human-readable error description to include in summary.
            error_type: Machine-readable error category for logging/debugging.

        Returns:
            A minimal but valid ResumeEvaluation with error information.
        """
        logger.warning("Generating fallback evaluation: %s (type=%s)", reason, error_type)

        summary = f"Evaluation could not be completed. {reason}"
        recommendation = Recommendation(
            decision="Maybe",
            rationale="Evaluation incomplete due to error. Please review logs.",
            confidence_score=0,
            reason=reason,
        )

        return ResumeEvaluation(
            overall_match_score=0,
            skill_match_score=0,
            experience_match_score=0,
            education_match_score=0,
            project_relevance_score=0,
            ats_score=0,
            candidate_level="Fresher",
            years_of_experience=0.0,
            matching_skills=[],
            missing_skills=[],
            recommended_skills=[],
            certification_gaps=[],
            resume_strengths=[],
            resume_weaknesses=[],
            resume_summary=summary,
            decision="Maybe",
            confidence_score=0,
            reason=reason,
            suggested_resume_improvements=[],
            risk_flags=["Evaluation incomplete due to error"],
            hiring_recommendation=recommendation,
        )


__all__ = ["ResumeEvaluator"]

