"""Streamlit application for the AI Resume Screening Assistant.

This app allows uploading multiple resume PDFs, building a local knowledge
base (FAISS vectorstores per resume), and evaluating each candidate against a
job description using Gemini. The UI is focused on clarity and professionalism.
"""

from __future__ import annotations

import uuid
import logging
from pathlib import Path
from typing import List

import streamlit as st

from src.config import config
from src.loader import ResumeLoader
from src.splitter import ResumeSplitter
from src.embeddings import EmbeddingManager
from src.vectorstore import VectorStoreManager
from src.retriever import ResumeRetriever
from src.llm import GeminiManager
from src.evaluator import ResumeEvaluator

logger = logging.getLogger("ai_resume_streamlit")


def _safe_index_name(filename: str) -> str:
    """Sanitize a filename to a simple index name.

    Removes path separators and uses the stem with a uuid suffix to avoid
    collisions.
    """
    stem = Path(filename).stem
    # Replace spaces with underscores and keep alphanumerics
    clean = "".join([c if c.isalnum() or c in {"_", "-"} else "_" for c in stem])
    return f"{clean}_{uuid.uuid4().hex[:8]}"


def save_uploaded_files(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> List[Path]:
    saved_paths: List[Path] = []
    for uf in uploaded_files:
        try:
            dest = config.RESUMES_DIR / uf.name
            # Ensure unique filename by appending a short suffix if exists
            if dest.exists():
                dest = config.RESUMES_DIR / f"{Path(uf.name).stem}_{uuid.uuid4().hex[:6]}{Path(uf.name).suffix}"
            with dest.open("wb") as f:
                f.write(uf.getbuffer())
            saved_paths.append(dest)
        except Exception as exc:
            logger.exception("Failed to save uploaded file %s: %s", getattr(uf, "name", "<unknown>"), exc)
    return saved_paths


def main() -> None:
    st.set_page_config(page_title="AI Resume Screening Assistant", layout="wide")

    st.sidebar.title("AI Resume Screening Assistant")

    uploaded = st.sidebar.file_uploader("Upload resume PDFs", type=["pdf"], accept_multiple_files=True)
    job_description = st.sidebar.text_area("Paste job description", height=200)

    build_kb = st.sidebar.button("Build Knowledge Base")
    evaluate_btn = st.sidebar.button("Evaluate")

    st.sidebar.markdown("---")
    st.sidebar.markdown("Powered by LangChain + Gemini (Gemini 2.5 Flash)")

    # Show status area
    status_placeholder = st.sidebar.empty()

    # Main column layout
    st.title("AI Resume Screening Assistant")
    st.markdown("Upload resumes in the sidebar, build the knowledge base, then evaluate candidates against the job description.")

    # Keep track of created indexes for uploaded files
    if "indexes" not in st.session_state:
        st.session_state.indexes = {}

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

                    # Group chunks by filename
                    groups = {}
                    for c in chunks:
                        fn = c.metadata.get("filename") if c.metadata else None
                        if not fn:
                            fn = "unknown"
                        groups.setdefault(fn, []).append(c)

                    created = []
                    for fn, doclist in groups.items():
                        idx_name = _safe_index_name(fn)
                        vsm.create_vectorstore(doclist, name=idx_name)
                        st.session_state.indexes[fn] = idx_name
                        created.append(fn)

                    status_placeholder.success(f"Knowledge base built for: {', '.join(created)}")
                except Exception as exc:
                    logger.exception("Failed to build knowledge base: %s", exc)
                    st.error(f"Failed to build knowledge base: {exc}")

    if evaluate_btn:
        if not job_description:
            st.warning("Please paste the job description before evaluating.")
        elif not st.session_state.get("indexes"):
            st.warning("No knowledge base found. Please build the knowledge base first.")
        else:
            results = {}
            cols = st.columns([1, 3])
            with cols[0]:
                st.header("Candidates")
                for fn in st.session_state.indexes.keys():
                    st.write(fn)

            with cols[1]:
                tabs = st.tabs(list(st.session_state.indexes.keys()))
                for tab_label, tab in zip(st.session_state.indexes.keys(), tabs):
                    with tab:
                        st.subheader(tab_label)
                        idx_name = st.session_state.indexes[tab_label]

                        # Instantiate components per candidate
                        try:
                            embedder = EmbeddingManager()
                            vsm = VectorStoreManager(embeddings=embedder)
                            retriever = ResumeRetriever(vsm, index_name=idx_name)
                            gemini = GeminiManager()
                            evaluator = ResumeEvaluator(retriever, gemini)

                            with st.spinner(f"Evaluating {tab_label}..."):
                                evaluation = evaluator.evaluate(job_description=job_description, retrieval_query=job_description, top_k=5)

                            # Display results
                            st.metric("Match Score", f"{evaluation.match_score}%")
                            st.progress(min(max(int(evaluation.match_score), 0), 100))

                            st.markdown("**Candidate Summary**")
                            st.write(evaluation.candidate_summary)

                            st.markdown("**Matching Skills**")
                            if evaluation.matching_skills:
                                for s in evaluation.matching_skills:
                                    st.write(f"- {s}")
                            else:
                                st.write("- None identified")

                            st.markdown("**Missing Skills**")
                            if evaluation.missing_skills:
                                for s in evaluation.missing_skills:
                                    st.write(f"- {s}")
                            else:
                                st.write("- None identified")

                            st.markdown("**Strengths**")
                            if evaluation.strengths:
                                for s in evaluation.strengths:
                                    st.write(f"- {s}")
                            else:
                                st.write("- None identified")

                            st.markdown("**Weaknesses**")
                            if evaluation.weaknesses:
                                for s in evaluation.weaknesses:
                                    st.write(f"- {s}")
                            else:
                                st.write("- None identified")

                            st.markdown("**Hiring Recommendation**")
                            decision = evaluation.hiring_recommendation.decision
                            rationale = evaluation.hiring_recommendation.rationale
                            st.success(decision)
                            st.write(rationale)

                        except Exception as exc:
                            logger.exception("Evaluation failed for %s: %s", tab_label, exc)
                            st.error(f"Evaluation failed for {tab_label}: {exc}")


if __name__ == "__main__":
    main()
