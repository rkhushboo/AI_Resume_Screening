"""Output parsing utilities using Pydantic v2 for structured LLM outputs.

This module defines a `ResumeEvaluation` Pydantic v2 model representing
structured evaluation results from Gemini. It supplies:
  - `get_pydantic_output_parser()`: Returns a LangChain PydanticOutputParser
    configured for ResumeEvaluation. Used to inject format instructions into
    prompts and to parse LLM responses.
  - `parse_evaluation()`: Parses raw LLM text into validated ResumeEvaluation
    objects with robust error handling and JSON extraction fallbacks.

The parser is resilient to slight differences in LLM output (e.g.,
`candidate_summary` vs `summary`, various key case formats) and validates all
fields according to Pydantic v2 type hints and constraints.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

logger = logging.getLogger("ai_resume_screening.parser")


class Recommendation(BaseModel):
    """Structured hiring recommendation based on resume evaluation."""

    decision: str = Field(
        ...,
        description='Hiring decision: must be "Hire", "Maybe", or "No Hire"',
        pattern=r"^(Hire|Maybe|No Hire)$",
    )
    rationale: str = Field(
        ...,
        description="Short rationale for the decision, tied to resume evidence. Never invented.",
        min_length=5,
    )
    confidence_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Confidence in the hiring recommendation (0-100).",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Expanded explanation for the recommendation if available.",
    )

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, v: Any) -> str:
        """Normalize decision strings to standard format."""
        if not isinstance(v, str):
            v = str(v)
        v = v.strip()
        if v in ("Hire", "Maybe", "No Hire"):
            return v
        # Attempt to normalize common variations
        v_lower = v.lower()
        if "hire" in v_lower and "no" not in v_lower:
            return "Hire"
        elif "maybe" in v_lower or "consider" in v_lower:
            return "Maybe"
        elif "no" in v_lower and "hire" in v_lower:
            return "No Hire"
        # Default fallback
        logger.warning("Unrecognized decision value '%s', defaulting to 'Maybe'", v)
        return "Maybe"


class ResumeEvaluation(BaseModel):
    """Pydantic v2 model representing a complete resume evaluation result."""

    model_config = ConfigDict(
        extra="ignore",  # Ignore extra fields from LLM (e.g., typos in response)
        str_strip_whitespace=True,  # Automatically strip whitespace
        validate_default=True,
    )

    overall_match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall evidence-based match percentage (0-100).",
    )
    skill_match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Skill alignment score (0-100).",
    )
    experience_match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Experience fit score (0-100).",
    )
    education_match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Education fit score (0-100).",
    )
    project_relevance_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Project relevance score (0-100).",
    )
    ats_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="ATS keyword and formatting score (0-100).",
    )
    candidate_level: str = Field(
        default="Fresher",
        description="Candidate seniority level: Fresher, Junior, Mid, Senior.",
    )
    years_of_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Years of experience extracted from the resume if available.",
    )
    matching_skills: List[str] = Field(
        default_factory=list,
        description="Resume skills matching job requirements. Never invented.",
    )
    missing_skills: List[str] = Field(
        default_factory=list,
        description="Required job skills not found in resume. Based on gap analysis.",
    )
    recommended_skills: List[str] = Field(
        default_factory=list,
        description="Skills the candidate should add or highlight.",
    )
    certification_gaps: List[str] = Field(
        default_factory=list,
        description="Missing certifications or credentials relevant to the role.",
    )
    resume_strengths: List[str] = Field(
        default_factory=list,
        description="Candidate strengths evidenced by the resume.",
    )
    resume_weaknesses: List[str] = Field(
        default_factory=list,
        description="Candidate gaps or weaknesses evidenced by the resume.",
    )
    resume_summary: str = Field(
        ...,
        description="Professional one-paragraph summary of candidate based exclusively on resume content.",
        min_length=10,
    )
    decision: str = Field(
        default="Maybe",
        description='Final decision: Hire, Maybe, or No Hire.',
    )
    confidence_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Confidence in the overall evaluation (0-100).",
    )
    reason: str = Field(
        default="No detailed reasoning provided.",
        description="Concise explanation of the evaluation outcome.",
    )
    suggested_resume_improvements: List[str] = Field(
        default_factory=list,
        description="Actionable suggestions to improve the resume for this role.",
    )
    risk_flags: List[str] = Field(
        default_factory=list,
        description="Potential concerns or gaps flagged from the resume.",
    )
    hiring_recommendation: Recommendation = Field(
        ...,
        description="Structured hiring recommendation with decision and evidence-based rationale.",
    )

    @field_validator(
        "matching_skills",
        "missing_skills",
        "recommended_skills",
        "certification_gaps",
        "resume_strengths",
        "resume_weaknesses",
        "suggested_resume_improvements",
        "risk_flags",
        mode="before",
    )
    @classmethod
    def ensure_list_of_str(cls, v: Any) -> List[str]:
        """Convert various list formats to List[str]."""
        if v is None:
            return []
        if isinstance(v, str):
            # Try to split bullet-like strings by newlines or commas
            result = [line.strip() for line in v.replace(",", "\n").splitlines() if line.strip()]
            return result if result else []
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if x is not None and str(x).strip()]
        # Fallback: coerce to string and return as single-item list
        s = str(v).strip()
        return [s] if s else []

    @field_validator("resume_summary", mode="before")
    @classmethod
    def ensure_non_empty_summary(cls, v: Any) -> str:
        """Ensure candidate summary is non-empty and meaningful."""
        if not v:
            return "No summary available."
        s = str(v).strip()
        return s if len(s) >= 10 else "Summary too brief; see details above."


def get_pydantic_output_parser() -> PydanticOutputParser[ResumeEvaluation]:
    """Return a LangChain PydanticOutputParser for ResumeEvaluation.

    This parser:
      - Validates Gemini responses against the ResumeEvaluation schema.
      - Can inject format instructions into prompts via get_format_instructions().
      - Can be used as a LangChain runnable in a chain.

    Returns:
        PydanticOutputParser configured for ResumeEvaluation.

    Example:
        >>> parser = get_pydantic_output_parser()
        >>> format_instructions = parser.get_format_instructions()
        >>> prompt = PromptTemplate(..., partial_variables={"format_instructions": format_instructions})
        >>> parsed_result = parser.parse(raw_text)
    """
    return PydanticOutputParser(pydantic_object=ResumeEvaluation)


def _normalize_llm_json(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize common key variants from LLM output to the ResumeEvaluation schema.

    LLMs may use slightly different field names or structures. This function
    maps common variants to the canonical schema:
      - `candidate_summary` / `summary` -> `candidate_summary`
      - `hiring_recommendation` / `hiringRecommendation` -> `hiring_recommendation`
      - Various decision formats -> normalized to "Hire" / "Maybe" / "No Hire"

    Args:
        obj: Dictionary parsed from LLM JSON response.

    Returns:
        Normalized dictionary ready for ResumeEvaluation.model_validate().
    """
    normalized: Dict[str, Any] = dict(obj)

    # Map summary fields
    if "resume_summary" not in normalized:
        if "candidate_summary" in normalized:
            normalized["resume_summary"] = normalized.pop("candidate_summary")
        elif "summary" in normalized:
            normalized["resume_summary"] = normalized.pop("summary")
        elif "candidateSummary" in normalized:
            normalized["resume_summary"] = normalized.pop("candidateSummary")

    # Normalize hiring recommendation field (may arrive as hiring_recommendation,
    # hiringRecommendation, or hiring_rec)
    hr = (
        normalized.pop("hiring_recommendation", None)
        or normalized.pop("hiringRecommendation", None)
        or normalized.pop("hiring_rec", None)
    )
    if hr and "hiring_recommendation" not in normalized:
        if isinstance(hr, dict):
            # Extract decision and rationale from nested dict
            normalized["hiring_recommendation"] = {
                "decision": hr.get("decision") or hr.get("Decision") or "Maybe",
                "rationale": hr.get("rationale")
                or hr.get("Rationale")
                or hr.get("reason")
                or "See evaluation details above.",
                "confidence_score": hr.get("confidence_score")
                or hr.get("confidenceScore")
                or hr.get("confidence")
                or 0,
                "reason": hr.get("reason") or hr.get("Reason") or None,
            }
        else:
            # If it's a string, treat as rationale with default decision
            normalized["hiring_recommendation"] = {"decision": "Maybe", "rationale": str(hr)}

    # Normalize hyphenated/spaced field names
    if "overall_match_score" not in normalized and "overallMatchScore" in normalized:
        normalized["overall_match_score"] = normalized.pop("overallMatchScore")
    if "skill_match_score" not in normalized and "skillMatchScore" in normalized:
        normalized["skill_match_score"] = normalized.pop("skillMatchScore")
    if "experience_match_score" not in normalized and "experienceMatchScore" in normalized:
        normalized["experience_match_score"] = normalized.pop("experienceMatchScore")
    if "education_match_score" not in normalized and "educationMatchScore" in normalized:
        normalized["education_match_score"] = normalized.pop("educationMatchScore")
    if "project_relevance_score" not in normalized and "projectRelevanceScore" in normalized:
        normalized["project_relevance_score"] = normalized.pop("projectRelevanceScore")
    if "ats_score" not in normalized and "atsScore" in normalized:
        normalized["ats_score"] = normalized.pop("atsScore")
    if "years_of_experience" not in normalized and "yearsOfExperience" in normalized:
        normalized["years_of_experience"] = normalized.pop("yearsOfExperience")
    if "confidence_score" not in normalized and "confidenceScore" in normalized:
        normalized["confidence_score"] = normalized.pop("confidenceScore")
    if "suggested_resume_improvements" not in normalized and "suggestedResumeImprovements" in normalized:
        normalized["suggested_resume_improvements"] = normalized.pop("suggestedResumeImprovements")
    if "resume_strengths" not in normalized and "strengths" in normalized:
        normalized["resume_strengths"] = normalized.pop("strengths")
    if "resume_weaknesses" not in normalized and "weaknesses" in normalized:
        normalized["resume_weaknesses"] = normalized.pop("weaknesses")

    # Normalize list fields that may come as comma-separated strings
    for field_name in (
        "matching_skills",
        "missing_skills",
        "recommended_skills",
        "certification_gaps",
        "resume_strengths",
        "resume_weaknesses",
        "suggested_resume_improvements",
        "risk_flags",
    ):
        if field_name in normalized:
            val = normalized[field_name]
            if isinstance(val, str):
                # Split on comma or semicolon and clean up
                normalized[field_name] = [
                    line.strip() for line in val.replace(";", ",").split(",") if line.strip()
                ]

    return normalized


def parse_evaluation(raw_text: str) -> ResumeEvaluation:
    """Parse raw LLM output text into a validated ResumeEvaluation object.

    This function follows a multi-stage parsing strategy:
      1. Attempt to use LangChain's PydanticOutputParser directly.
      2. If that fails, extract JSON from the text and normalize field names.
      3. Validate the normalized JSON against ResumeEvaluation Pydantic v2 schema.

    Args:
        raw_text: Raw text response from Gemini LLM.

    Returns:
        Validated ResumeEvaluation object.

    Raises:
        OutputParserException: If parsing ultimately fails after all attempts.
        ValidationError: If normalized JSON does not match the schema.
        json.JSONDecodeError: If JSON cannot be extracted from response.

    Example:
        >>> raw = '{"match_score": 85, "candidate_summary": "...", ...}'
        >>> evaluation = parse_evaluation(raw)
    """
    parser = get_pydantic_output_parser()

    # Stage 1: Try the LangChain parser directly
    try:
        logger.debug("Attempting PydanticOutputParser.parse() on raw_text (len=%d)", len(raw_text))
        parsed = parser.parse(raw_text)
        if isinstance(parsed, ResumeEvaluation):
            logger.info("Successfully parsed evaluation via PydanticOutputParser")
            return parsed
        # In some LangChain versions, parser.parse may return a dict
        if isinstance(parsed, dict):
            logger.debug("PydanticOutputParser returned dict, validating...")
            return ResumeEvaluation.model_validate(parsed)
    except OutputParserException as exc:
        logger.debug("PydanticOutputParser raised OutputParserException: %s", exc)
    except Exception as exc:
        logger.debug("PydanticOutputParser raised unexpected error: %s", exc)

    # Stage 2: Fallback to JSON extraction and normalization
    logger.info("Falling back to manual JSON extraction and normalization")
    try:
        text = raw_text.strip()

        # Find and extract JSON object from response
        if text.startswith("{"):
            # Response starts with JSON
            obj = json.loads(text)
        else:
            # JSON is embedded in additional commentary; try to extract it
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1:
                raise ValueError(
                    f"No JSON object found in LLM response. Response starts with: {text[:100]}..."
                )
            snippet = text[start : end + 1]
            logger.debug("Extracted JSON snippet from position %d to %d", start, end + 1)
            obj = json.loads(snippet)

        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object (dict), got {type(obj).__name__}")

        # Normalize LLM field variants to canonical schema
        normalized = _normalize_llm_json(obj)
        logger.debug("Normalized JSON keys: %s", list(normalized.keys()))

        # Validate against Pydantic v2 schema
        evaluation = ResumeEvaluation.model_validate(normalized)
        logger.info("Successfully parsed evaluation after normalization")
        return evaluation

    except json.JSONDecodeError as exc:
        logger.exception("Failed to decode JSON from LLM response: %s", exc)
        raise OutputParserException(
            f"Could not parse JSON from LLM response. JSON error: {exc}"
        ) from exc
    except ValidationError as exc:
        logger.exception("Parsed JSON does not validate against ResumeEvaluation schema: %s", exc)
        raise OutputParserException(
            f"Parsed JSON does not match expected schema. Validation errors:\n{exc}"
        ) from exc
    except ValueError as exc:
        logger.exception("Error extracting JSON from response: %s", exc)
        raise OutputParserException(f"Could not extract JSON object from response: {exc}") from exc


__all__ = ["ResumeEvaluation", "get_pydantic_output_parser", "parse_evaluation"]

