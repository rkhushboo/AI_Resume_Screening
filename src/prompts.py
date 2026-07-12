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
    template = """You are an expert HR and ATS resume screener evaluating candidates for a role.

Your task: Compare the provided resume against the job description and produce a structured evaluation.

CRITICAL INSTRUCTIONS:
1. Use ONLY information present in the Resume Context below.
2. NEVER invent, assume, or hallucinate facts about the candidate.
3. If information is missing, explicitly state that it is missing in the appropriate field.
4. Base all scores, matches, recommendations, and risk flags solely on resume evidence.
5. Do not infer skills, certifications, internships, projects, or achievements that are not explicitly present.
6. If the resume is weak or incomplete, reflect that clearly in the summary, weaknesses, risk flags, and improvements.

Evaluate the following aspects from the resume only:
- Technical Skills: programming languages, frameworks, databases, cloud, data tools, MLOps, etc.
- Programming Languages
- ML Skills
- Deep Learning
- NLP
- LLMs
- Generative AI
- Projects
- Certifications
- Experience
- Education
- Soft Skills: communication, leadership, problem solving
- ATS Keywords
- Resume Completeness
- Formatting Quality (based only on extracted text)
- Keyword Coverage
- Industry Relevance

Resume Context:
{resume_context}

Job Description:
{job_description}

Required output format:
{format_instructions}

Scoring guidance:
- overall_match_score: Overall fit against the role (0-100).
- skill_match_score: Skill alignment to technical requirements (0-100).
- experience_match_score: Relevance and depth of experience in the target domain (0-100).
- education_match_score: Relevance of academic background to the role (0-100).
- project_relevance_score: Relevance of projects and practical work to the role (0-100).
- ats_score: ATS friendliness, keyword coverage, completeness, and formatting quality based only on extracted text (0-100).
- candidate_level: Choose one of Fresher, Junior, Mid, Senior based on experience evidence.
- years_of_experience: Use a numeric value, rounding to one decimal place if needed.
- matching_skills: Only skills explicitly present in the resume and relevant to the job.
- missing_skills: Important job-required skills not found in the resume.
- recommended_skills: Skills that would strengthen the candidate profile for this role.
- certification_gaps: Missing certifications or credentials relevant to the role.
- resume_strengths: Evidence-based strengths from the resume.
- resume_weaknesses: Evidence-based weaknesses or gaps from the resume.
- resume_summary: A concise professional summary of the candidate based solely on the resume.
- decision: "Hire", "Maybe", or "No Hire".
- confidence_score: Confidence in the judgment (0-100).
- reason: Brief explanation of the decision.
- suggested_resume_improvements: Actionable suggestions to improve the resume for this role.
- risk_flags: Specific concerns such as no ML projects, no cloud experience, no SQL mentioned, no internships, no certifications, weak summary, poor formatting, or other evidence-based concerns.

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

