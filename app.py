"""Streamlit application for the AI Resume Screening Assistant.

This app preserves the existing retrieval and evaluation architecture while
presenting results through a modern ATS-style dashboard for multiple resumes.
"""

from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
import streamlit as st

from src.config import config
from src.evaluator import ResumeEvaluator
from src.embeddings import EmbeddingManager
from src.llm import GeminiManager
from src.loader import ResumeLoader
from src.parser import ResumeEvaluation
from src.reporting import build_comparison_dataframe, build_export_payload, export_csv, export_json, export_pdf
from src.retriever import ResumeRetriever
from src.splitter import ResumeSplitter
from src.ui import render_bar_chart, render_comparison_table, render_metric_card, render_radar_chart, render_score_progress, render_status_badge, render_tags
from src.vectorstore import VectorStoreManager

logger = logging.getLogger("ai_resume_streamlit")


def _safe_index_name(filename: str) -> str:
    """Sanitize a filename to a simple index name."""
    stem = Path(filename).stem
    clean = "".join([c if c.isalnum() or c in {"_", "-"} else "_" for c in stem])
    return f"{clean}_{uuid.uuid4().hex[:8]}"


def save_uploaded_files(uploaded_files: Sequence[st.runtime.uploaded_file_manager.UploadedFile]) -> List[Path]:
    """Persist uploaded PDFs to the local resumes directory."""
    saved_paths: List[Path] = []
    for uf in uploaded_files:
        try:
            dest = config.RESUMES_DIR / uf.name
            if dest.exists():
                dest = config.RESUMES_DIR / f"{Path(uf.name).stem}_{uuid.uuid4().hex[:6]}{Path(uf.name).suffix}"
            with dest.open("wb") as f:
                f.write(uf.getbuffer())
            saved_paths.append(dest)
        except Exception as exc:
            logger.exception("Failed to save uploaded file %s: %s", getattr(uf, "name", "<unknown>"), exc)
    return saved_paths


def _build_index_for_resume(uploaded_name: str, doclist: Sequence[Any], vsm: VectorStoreManager) -> str:
    """Create a vectorstore index for a resume document group."""
    idx_name = _safe_index_name(uploaded_name)
    vsm.create_vectorstore(list(doclist), name=idx_name)
    return idx_name


def _render_candidate_dashboard(candidate_name: str, evaluation: ResumeEvaluation) -> None:
    """Render the ATS-style summary dashboard for one candidate."""
    st.markdown(f"### {candidate_name}")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_metric_card("Overall Match", f"{evaluation.overall_match_score}%", "🎯")
    with col2:
        render_metric_card("ATS Score", f"{evaluation.ats_score}%", "🧠")
    with col3:
        render_metric_card("Hiring Recommendation", evaluation.decision, "✅")
    with col4:
        render_metric_card("Candidate Level", evaluation.candidate_level, "🏆")
    with col5:
        render_metric_card("Experience", f"{evaluation.years_of_experience:.1f} yrs", "⏳")

    st.markdown("---")

    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("Score Breakdown")
        render_score_progress("Overall Match", evaluation.overall_match_score)
        render_score_progress("ATS Score", evaluation.ats_score)
        render_score_progress("Skill Match", evaluation.skill_match_score)
        render_score_progress("Experience Match", evaluation.experience_match_score)
        render_score_progress("Education Match", evaluation.education_match_score)
        render_score_progress("Project Match", evaluation.project_relevance_score)

        st.subheader("Radar Overview")
        st.plotly_chart(
            render_radar_chart(
                {
                    "skill": evaluation.skill_match_score,
                    "experience": evaluation.experience_match_score,
                    "education": evaluation.education_match_score,
                    "projects": evaluation.project_relevance_score,
                    "ats": evaluation.ats_score,
                }
            ),
            use_container_width=True,
        )

    with right:
        st.subheader("Skills")
        st.markdown("**Matched Skills**")
        render_tags(evaluation.matching_skills, tone="success")
        st.markdown("**Missing Skills**")
        render_tags(evaluation.missing_skills, tone="danger")
        st.markdown("**Recommended Skills**")
        render_tags(evaluation.recommended_skills, tone="info")

        st.subheader("Candidate Summary")
        st.info(evaluation.resume_summary)

        st.subheader("Hiring Recommendation")
        decision_tone = "success" if evaluation.decision == "Hire" else "warning" if evaluation.decision == "Maybe" else "danger"
        st.markdown(f"<div style='background:#111827;padding:16px;border-radius:12px;border:1px solid #374151;'>" + render_status_badge(evaluation.decision, decision_tone) + f"<div style='margin-top:8px;color:#f9fafb;font-weight:600;'>Confidence: {evaluation.confidence_score}%</div><div style='margin-top:4px;color:#9ca3af;'>{evaluation.reason}</div></div>", unsafe_allow_html=True)

    st.subheader("Resume Strengths & Weaknesses")
    s_col, w_col = st.columns(2)
    with s_col:
        st.markdown("**Strengths**")
        render_tags(evaluation.resume_strengths, tone="success")
    with w_col:
        st.markdown("**Weaknesses**")
        render_tags(evaluation.resume_weaknesses, tone="danger")

    st.subheader("Resume Improvements")
    if evaluation.suggested_resume_improvements:
        for improvement in evaluation.suggested_resume_improvements:
            st.markdown(f"- {improvement}")
    else:
        st.caption("No specific improvements suggested.")

    st.subheader("ATS Analysis")
    ats_col1, ats_col2 = st.columns(2)
    with ats_col1:
        st.write(f"**ATS Score:** {evaluation.ats_score}%")
        st.write(f"**Keyword Coverage:** {min(100, max(0, evaluation.ats_score))}%")
        st.write("**Formatting Issues:** Based on extracted text quality and structure.")
    with ats_col2:
        st.write(f"**Missing Keywords:** {', '.join(evaluation.missing_skills) if evaluation.missing_skills else 'None identified'}")
        st.write(f"**Risk Flags:** {', '.join(evaluation.risk_flags) if evaluation.risk_flags else 'None'}")

    st.subheader("Score Comparison")
    st.plotly_chart(
        render_bar_chart(
            ["Skill", "Experience", "Education", "Projects", "ATS"],
            [evaluation.skill_match_score, evaluation.experience_match_score, evaluation.education_match_score, evaluation.project_relevance_score, evaluation.ats_score],
        ),
        use_container_width=True,
    )


def _build_downloads(candidate_name: str, evaluation: ResumeEvaluation, job_description: str) -> None:
    """Render download buttons for reports in multiple formats."""
    payload = build_export_payload(candidate_name, evaluation, job_description)
    st.download_button("Download Evaluation Report (JSON)", data=export_json(payload), file_name=f"{candidate_name}_report.json", mime="application/json")
    st.download_button("Download CSV Summary", data=export_csv([payload]), file_name=f"{candidate_name}_summary.csv", mime="text/csv")
    try:
        pdf_bytes = export_pdf(payload, candidate_name)
        st.download_button("Download PDF Report", data=pdf_bytes, file_name=f"{candidate_name}_report.pdf", mime="application/pdf")
    except Exception as exc:
        st.warning(f"PDF export unavailable: {exc}")


def main() -> None:
    st.set_page_config(page_title="AI Resume Screening Dashboard", layout="wide")

    st.sidebar.title("AI Resume Screening Dashboard")
    st.sidebar.markdown("Enterprise-style resume screening and ATS analysis")

    uploaded = st.sidebar.file_uploader("Upload resume PDFs", type=["pdf"], accept_multiple_files=True)
    job_description = st.sidebar.text_area("Paste job description", height=220)
    build_kb = st.sidebar.button("Build Knowledge Base")
    evaluate_btn = st.sidebar.button("Evaluate Resumes")
    st.sidebar.markdown("---")
    st.sidebar.caption("Powered by LangChain + Gemini + FAISS")

    if "indexes" not in st.session_state:
        st.session_state.indexes = {}
    if "results" not in st.session_state:
        st.session_state.results = []

    st.title("AI Resume Screening Dashboard")
    st.caption("Professional candidate evaluation with ATS scoring, skill gap analysis, and export-ready reporting.")

    if build_kb:
        if not uploaded:
            st.warning("Please upload at least one PDF before building the knowledge base.")
        else:
            with st.spinner("Building knowledge base..."):
                try:
                    saved = save_uploaded_files(uploaded)
                    loader = ResumeLoader(paths=[str(p) for p in saved])
                    docs = loader.load()
                    splitter = ResumeSplitter()
                    chunks = splitter.split_documents(docs)
                    embedder = EmbeddingManager()
                    vsm = VectorStoreManager(embeddings=embedder)

                    groups: Dict[str, List[Any]] = {}
                    for chunk in chunks:
                        fn = chunk.metadata.get("filename") if chunk.metadata else None
                        if not fn:
                            fn = "unknown"
                        groups.setdefault(fn, []).append(chunk)

                    created: List[str] = []
                    for fn, doclist in groups.items():
                        idx_name = _build_index_for_resume(fn, doclist, vsm)
                        st.session_state.indexes[fn] = idx_name
                        created.append(fn)
                    st.success(f"Knowledge base built for: {', '.join(created)}")
                except Exception as exc:
                    logger.exception("Failed to build knowledge base: %s", exc)
                    st.error(f"Failed to build knowledge base: {exc}")

    if evaluate_btn:
        if not job_description:
            st.warning("Please paste the job description before evaluating.")
        elif not st.session_state.get("indexes"):
            st.warning("No knowledge base found. Please build the knowledge base first.")
        else:
            results: List[Dict[str, Any]] = []
            for candidate_name, idx_name in st.session_state.indexes.items():
                try:
                    embedder = EmbeddingManager()
                    vsm = VectorStoreManager(embeddings=embedder)
                    retriever = ResumeRetriever(vsm, index_name=idx_name)
                    gemini = GeminiManager()
                    evaluator = ResumeEvaluator(retriever, gemini)
                    with st.spinner(f"Evaluating {candidate_name}..."):
                        evaluation = evaluator.evaluate(job_description=job_description, retrieval_query=job_description, top_k=5)
                    results.append({"candidate_name": candidate_name, "evaluation": evaluation})
                except Exception as exc:
                    logger.exception("Evaluation failed for %s: %s", candidate_name, exc)
                    st.error(f"Evaluation failed for {candidate_name}: {exc}")

            st.session_state.results = results

            if results:
                comparison_df = build_comparison_dataframe(results)
                st.subheader("Candidate Comparison")
                render_comparison_table(
                    [
                        {
                            "Candidate": item["candidate_name"],
                            "Overall Match": item["evaluation"].overall_match_score,
                            "ATS Score": item["evaluation"].ats_score,
                            "Experience": item["evaluation"].years_of_experience,
                            "Recommendation": item["evaluation"].decision,
                            "Confidence": item["evaluation"].confidence_score,
                        }
                        for item in results
                    ]
                )

                st.subheader("Detailed Candidate Dashboards")
                for item in results:
                    with st.expander(item["candidate_name"], expanded=True):
                        _render_candidate_dashboard(item["candidate_name"], item["evaluation"])
                        _build_downloads(item["candidate_name"], item["evaluation"], job_description)

                st.download_button(
                    "Download Comparison CSV",
                    data=export_csv([build_export_payload(item["candidate_name"], item["evaluation"], job_description) for item in results]),
                    file_name="candidate_comparison.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
