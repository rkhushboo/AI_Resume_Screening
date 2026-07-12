"""Reporting and export helpers for the ATS-style resume dashboard.

This module keeps export and formatting logic separate from the Streamlit UI so
that the application remains modular while enabling JSON, CSV, and PDF output.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

from .parser import ResumeEvaluation

logger = logging.getLogger("ai_resume_screening.reporting")


def build_export_payload(
    candidate_name: str,
    evaluation: ResumeEvaluation,
    job_description: str,
) -> Dict[str, Any]:
    """Build a serializable payload for a single candidate report."""
    return {
        "candidate_name": candidate_name,
        "job_description": job_description,
        "overall_match_score": evaluation.overall_match_score,
        "skill_match_score": evaluation.skill_match_score,
        "experience_match_score": evaluation.experience_match_score,
        "education_match_score": evaluation.education_match_score,
        "project_relevance_score": evaluation.project_relevance_score,
        "ats_score": evaluation.ats_score,
        "candidate_level": evaluation.candidate_level,
        "years_of_experience": evaluation.years_of_experience,
        "matching_skills": evaluation.matching_skills,
        "missing_skills": evaluation.missing_skills,
        "recommended_skills": evaluation.recommended_skills,
        "certification_gaps": evaluation.certification_gaps,
        "resume_strengths": evaluation.resume_strengths,
        "resume_weaknesses": evaluation.resume_weaknesses,
        "resume_summary": evaluation.resume_summary,
        "hiring_recommendation": {
            "decision": evaluation.hiring_recommendation.decision,
            "confidence_score": evaluation.hiring_recommendation.confidence_score,
            "reason": evaluation.hiring_recommendation.reason or evaluation.hiring_recommendation.rationale,
        },
        "decision": evaluation.decision,
        "confidence_score": evaluation.confidence_score,
        "reason": evaluation.reason,
        "suggested_resume_improvements": evaluation.suggested_resume_improvements,
        "risk_flags": evaluation.risk_flags,
    }


def build_comparison_dataframe(results: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Create a comparison frame for multiple candidates."""
    rows: List[Dict[str, Any]] = []
    for item in results:
        evaluation = item["evaluation"]
        rows.append(
            {
                "Candidate": item["candidate_name"],
                "Overall Match": evaluation.overall_match_score,
                "ATS Score": evaluation.ats_score,
                "Experience": evaluation.years_of_experience,
                "Recommendation": evaluation.decision,
                "Confidence": evaluation.confidence_score,
                "Candidate Level": evaluation.candidate_level,
            }
        )
    return pd.DataFrame(rows)


def export_json(payload: Dict[str, Any]) -> bytes:
    """Return a JSON export for a single candidate report."""
    return json.dumps(payload, indent=2).encode("utf-8")


def export_csv(payloads: Iterable[Dict[str, Any]]) -> bytes:
    """Return a CSV export for one or more candidate reports."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "candidate_name",
            "overall_match_score",
            "ats_score",
            "candidate_level",
            "years_of_experience",
            "decision",
            "confidence_score",
            "matching_skills",
            "missing_skills",
            "recommended_skills",
            "suggested_resume_improvements",
            "risk_flags",
        ],
    )
    writer.writeheader()
    for payload in payloads:
        writer.writerow(
            {
                "candidate_name": payload.get("candidate_name", ""),
                "overall_match_score": payload.get("overall_match_score", 0),
                "ats_score": payload.get("ats_score", 0),
                "candidate_level": payload.get("candidate_level", ""),
                "years_of_experience": payload.get("years_of_experience", 0.0),
                "decision": payload.get("decision", ""),
                "confidence_score": payload.get("confidence_score", 0.0),
                "matching_skills": "; ".join(payload.get("matching_skills", [])),
                "missing_skills": "; ".join(payload.get("missing_skills", [])),
                "recommended_skills": "; ".join(payload.get("recommended_skills", [])),
                "suggested_resume_improvements": "; ".join(payload.get("suggested_resume_improvements", [])),
                "risk_flags": "; ".join(payload.get("risk_flags", [])),
            }
        )
    return buffer.getvalue().encode("utf-8")


def export_pdf(payload: Dict[str, Any], candidate_name: str) -> bytes:
    """Create a simple PDF report with summary, scores, and recommendations."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except Exception as exc:  # pragma: no cover - guarded for runtime environment
        logger.exception("reportlab is unavailable: %s", exc)
        raise RuntimeError("reportlab is required for PDF export") from exc

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title=f"Resume Report - {candidate_name}")
    styles = getSampleStyleSheet()
    story: List[Any] = []

    story.append(Paragraph(f"Resume Screening Report - {candidate_name}", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Candidate Summary", styles["Heading2"]))
    story.append(Paragraph(payload.get("resume_summary", "No summary available."), styles["BodyText"]))
    story.append(Spacer(1, 12))

    score_rows = [
        ["Category", "Score"],
        ["Overall Match", str(payload.get("overall_match_score", 0))],
        ["Skill Match", str(payload.get("skill_match_score", 0))],
        ["Experience Match", str(payload.get("experience_match_score", 0))],
        ["Education Match", str(payload.get("education_match_score", 0))],
        ["Project Match", str(payload.get("project_relevance_score", 0))],
        ["ATS Score", str(payload.get("ats_score", 0))],
    ]
    table = Table(score_rows, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(Paragraph("Scores", styles["Heading2"]))
    story.append(table)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Hiring Recommendation", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Decision: {payload.get('decision', 'Maybe')} | Confidence: {payload.get('confidence_score', 0)}%",
            styles["BodyText"],
        )
    )
    story.append(Paragraph(payload.get("reason", "No detailed reason provided."), styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Recommended Resume Improvements", styles["Heading2"]))
    improvements = payload.get("suggested_resume_improvements") or ["No improvements suggested."]
    for item in improvements:
        story.append(Paragraph(f"• {item}", styles["BodyText"]))

    doc.build(story)
    return buffer.getvalue()
