"""Prompt templates for the resume screening assistant.

This module provides factory functions for creating PromptTemplate instances
configured with PydanticOutputParser format instructions. The templates are
designed to instruct Gemini to produce structured JSON outputs without
hallucination, using only the provided resume context and job description.

Key features:
  - Uses {format_instructions} placeholder injected via partial_variables
  - No hardcoded JSON examples (avoiding f-string brace conflicts)
  - Explicit anti-hallucination instructions
  - Follows LangChain 1.3.x and Pydantic v2 best practices
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langchain_core.prompts import PromptTemplate

if TYPE_CHECKING:
    from langchain_core.output_parsers import PydanticOutputParser

logger = logging.getLogger("ai_resume_screening.prompts")


def get_resume_evaluation_prompt(
    parser: "PydanticOutputParser",  # type: ignore
) -> PromptTemplate:
    """Build a PromptTemplate for evaluating resumes against a job description.

    The template uses the provided parser's format_instructions to inject
    structured output guidance into the prompt, avoiding manual JSON schema
    definitions and eliminating f-string brace conflicts.

    Args:
        parser: A LangChain PydanticOutputParser (typically for ResumeEvaluation).
                The parser's get_format_instructions() will be injected into
                the prompt template as {format_instructions}.

    Returns:
        A PromptTemplate with two input variables:
          - resume_context: Retrieved resume content chunks
          - job_description: The job posting description

    Raises:
        Exception: If PromptTemplate initialization fails (e.g., due to
                   malformed template or missing variables).

    Example:
        >>> from src.parser import get_pydantic_output_parser
        >>> parser = get_pydantic_output_parser()
        >>> prompt = get_resume_evaluation_prompt(parser)
        >>> # Use prompt.format() to render with actual resume/job data
    """
    template = """You are an expert resume screener evaluating candidates for a role.

Your task: Compare the provided resume against the job description and produce a structured evaluation.

CRITICAL INSTRUCTIONS:
1. Use ONLY information present in the Resume Context below.
2. NEVER invent, assume, or hallucinate facts about the candidate.
3. If information is missing, explicitly state so in the appropriate field.
4. Base all scores, matches, and recommendations solely on resume evidence.
5. Cite specific resume sections when describing strengths/weaknesses.

Resume Context:
{resume_context}

Job Description:
{job_description}

Required output format:
{format_instructions}

Evaluation guidance:
- match_score: Evidence-based percentage (0-100). Consider skill matches, experience level, and qualifications.
- matching_skills: Only skills explicitly found in resume AND required by job.
- missing_skills: Important skills required by job but NOT found in resume.
- candidate_summary: One-paragraph summary of candidate based solely on resume content.
- strengths: Positive qualities evidenced by the resume (cite sections).
- weaknesses: Gaps or concerns evidenced by the resume (cite sections).
- hiring_recommendation.decision: "Hire", "Maybe", or "No Hire" based on evidence.
- hiring_recommendation.rationale: Brief, evidence-based reasoning (tie to resume).

Important: Respond ONLY with the JSON output in the exact format specified. Include no additional commentary.
"""

    try:
        # Create the base PromptTemplate with input variables and partial_variables
        prompt = PromptTemplate(
            input_variables=["resume_context", "job_description"],
            template=template,
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        logger.debug("Successfully created resume evaluation PromptTemplate")
        return prompt
    except Exception as exc:
        logger.exception("Failed to build resume evaluation PromptTemplate: %s", exc)
        raise


__all__ = ["get_resume_evaluation_prompt"]

