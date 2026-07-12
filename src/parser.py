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
    """Structured hiring recommendation based on resume evaluation.

    Attributes:
        decision: The hiring decision. Must be one of "Hire", "Maybe", or "No Hire".
        rationale: A concise rationale for the decision, tied to resume evidence.
    """

    decision: str = Field(
        ...,
        description='Hiring decision: must be "Hire", "Maybe", or "No Hire"',
        pattern=r"^(Hire|Maybe|No Hire)$",
    )
    rationale: str = Field(
        ...,
        description="Short rationale for the decision, tied to resume evidence. Never invented.",
        min_length=10,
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
    """Pydantic v2 model representing a complete resume evaluation result.

    This model is the canonical output of the evaluation pipeline and is
    validated by Gemini's structured output via LangChain's PydanticOutputParser.

    Attributes:
        match_score: Percentage match between resume and job (0-100).
        matching_skills: List of resume skills that match job requirements.
        missing_skills: List of required skills not found in resume.
        candidate_summary: One-paragraph summary of candidate (based on resume only).
        strengths: List of candidate strengths evidenced by resume.
        weaknesses: List of candidate weaknesses or gaps evidenced by resume.
        hiring_recommendation: Structured recommendation with decision and rationale.
    """

    model_config = ConfigDict(
        extra="ignore",  # Ignore extra fields from LLM (e.g., typos in response)
        str_strip_whitespace=True,  # Automatically strip whitespace
        validate_default=True,
    )

    match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Evidence-based match percentage (0-100). Based on resume content only.",
    )
    matching_skills: List[str] = Field(
        default_factory=list,
        description="Resume skills matching job requirements. Never invented.",
    )
    missing_skills: List[str] = Field(
        default_factory=list,
        description="Required job skills not found in resume. Based on gap analysis.",
    )
    candidate_summary: str = Field(
        ...,
        description="Concise one-paragraph summary of candidate based exclusively on resume content. No hallucinations.",
        min_length=10,
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Candidate strengths evidenced by resume. Must cite resume sections.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Candidate gaps or weaknesses evidenced by resume. Must be factual.",
    )
    hiring_recommendation: Recommendation = Field(
        ...,
        description="Structured hiring recommendation with decision and evidence-based rationale.",
    )

    @field_validator("matching_skills", "missing_skills", "strengths", "weaknesses", mode="before")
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

    @field_validator("candidate_summary", mode="before")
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

    # Map candidate_summary and summary fields
    if "candidate_summary" not in normalized:
        if "summary" in normalized:
            normalized["candidate_summary"] = normalized.pop("summary")
        elif "candidateSummary" in normalized:
            normalized["candidate_summary"] = normalized.pop("candidateSummary")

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
            }
        else:
            # If it's a string, treat as rationale with default decision
            normalized["hiring_recommendation"] = {"decision": "Maybe", "rationale": str(hr)}

    # Normalize hyphenated/spaced field names
    if "match score" in normalized and "match_score" not in normalized:
        normalized["match_score"] = normalized.pop("match score")
    if "matchScore" in normalized and "match_score" not in normalized:
        normalized["match_score"] = normalized.pop("matchScore")

    # Normalize list fields that may come as comma-separated strings
    for field_name in ("matching_skills", "missing_skills", "strengths", "weaknesses"):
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

