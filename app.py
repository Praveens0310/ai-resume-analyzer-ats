"""AI Resume Analyzer — Streamlit UI.

Upload a resume PDF, paste a job description, get an ATS score,
matched/missing keywords and actionable suggestions. Works fully offline
with no API key; an optional LLM adds written feedback when
OPENAI_API_KEY or GOOGLE_API_KEY is set.
"""

import os

import streamlit as st
from dotenv import load_dotenv

from analyzer import analyze_resume, extract_text_from_pdf, llm_feedback

load_dotenv()

st.set_page_config(page_title="AI Resume Analyzer — ATS", page_icon="📄", layout="wide")
st.title("📄 AI Resume Analyzer — ATS Score")
st.caption(
    "Upload your resume and paste a job description. "
    "You get an ATS-style score, matched vs missing keywords, "
    "and concrete suggestions — no API key needed."
)

with st.sidebar:
    st.header("How scoring works")
    st.markdown(
        """
        **Overall score =**
        - 50% keyword match (JD keywords found in the resume)
        - 30% TF-IDF cosine similarity (wording overlap)
        - 20% section completeness (contact, experience, education, skills)

        ⚠️ This is an **estimate**. No tool can see an employer's real ATS
        scorer — use it to tailor, not as a guarantee.
        """
    )
    llm_ready = bool(os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    if llm_ready:
        st.success("🤖 AI feedback enabled (API key detected).")
    else:
        st.info(
            "🤖 AI feedback off — no API key set. "
            "Set `OPENAI_API_KEY` or `GOOGLE_API_KEY` in a `.env` file "
            "to enable it. Scoring works fully without one."
        )
    if st.button("Load sample data"):
        st.session_state["use_sample"] = True

# --- Inputs -----------------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. Your resume (PDF)")
    uploaded = st.file_uploader("Upload resume PDF", type=["pdf"])
    resume_text = ""
    if uploaded is not None:
        try:
            resume_text = extract_text_from_pdf(uploaded.read())
            st.success(f"Extracted {len(resume_text.split())} words from your resume.")
            with st.expander("Preview extracted text"):
                st.text(resume_text[:3000])
        except ValueError as exc:
            st.error(str(exc))

with col_right:
    st.subheader("2. Job description")
    default_jd = ""
    if st.session_state.get("use_sample"):
        try:
            default_jd = open("sample_data/sample_job_description.txt").read()
        except FileNotFoundError:
            st.warning("Sample JD not found in sample_data/.")
    jd_text = st.text_area(
        "Paste the job description here",
        value=default_jd,
        height=300,
        placeholder="Paste the full job description…",
    )
    if st.session_state.get("use_sample") and not uploaded:
        try:
            with open("sample_data/sample_resume.pdf", "rb") as fh:
                resume_text = extract_text_from_pdf(fh.read())
            st.info("Sample resume loaded.")
        except FileNotFoundError:
            st.warning("Sample resume not found in sample_data/.")

# --- Analyse ----------------------------------------------------------------
if st.button("🔍 Analyse resume", type="primary", use_container_width=True):
    if not resume_text.strip():
        st.warning("Please upload a resume PDF first (or load the sample data).")
    elif not jd_text.strip():
        st.warning("Please paste a job description first.")
    else:
        result = analyze_resume(resume_text, jd_text)

        st.divider()
        st.subheader("Results")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ATS score", f"{result.score}/100")
        c2.metric("Keyword match", f"{result.keyword_match_pct}%")
        c3.metric("TF-IDF similarity", f"{result.tfidf_similarity:.2f}")
        c4.metric("Sections", f"{result.section_score_pct}%")
        st.info(f"**Verdict:** {result.verdict}")

        st.progress(min(result.score, 100.0) / 100.0)

        k1, k2 = st.columns(2)
        with k1:
            st.subheader(f"✅ Matched ({len(result.matched_keywords)})")
            st.write(", ".join(result.matched_keywords) or "None")
        with k2:
            st.subheader(f"❌ Missing ({len(result.missing_keywords)})")
            st.write(", ".join(result.missing_keywords) or "None — great coverage!")

        st.subheader("Resume sections")
        sec_cols = st.columns(len(result.sections))
        for col, (name, present) in zip(sec_cols, result.sections.items()):
            col.write(("✅ " if present else "❌ ") + name.capitalize())

        st.subheader("💡 Suggestions")
        for tip in result.suggestions:
            st.markdown(f"- {tip}")

        with st.spinner("Generating AI feedback…" if llm_ready else ""):
            feedback = llm_feedback(resume_text, jd_text, result) if llm_ready else None
        if feedback:
            st.subheader("🤖 AI feedback")
            st.markdown(feedback)
        elif llm_ready:
            st.warning("AI feedback is enabled but the LLM call failed — scoring above is unaffected.")
