"""
AI Resume Analyzer — pure scoring logic (no Streamlit, no API keys required).

Scores a resume against a job description using:
  1. TF-IDF cosine similarity between resume and JD text.
  2. Keyword matching against a curated skill/keyword vocabulary extracted
     from the JD (matched vs missing keywords, skill-match %).
  3. Resume-section checks (contact info, experience, education, skills).

The overall ATS score is a weighted blend of the three components.
This is an *estimate* — no keyword check can see an employer's real ATS.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - sklearn missing in minimal installs
    _SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Keyword vocabulary
# ---------------------------------------------------------------------------
# Multi-word skills / tools / concepts commonly found in data, analytics,
# software and business job descriptions. Longer phrases are checked first
# so "power bi" is not double-counted as "power" + "bi".
SKILL_KEYWORDS = [
    # Data & BI
    "power bi", "tableau", "looker studio", "looker", "google sheets",
    "microsoft excel", "excel", "sql", "mysql", "postgresql", "postgres",
    "sqlite", "oracle", "snowflake", "bigquery", "redshift", "databricks",
    "data analysis", "data analytics", "data visualisation", "data visualization",
    "dashboard", "dashboards", "dax", "power query", "etl", "data cleaning",
    "data wrangling", "pivot table", "pivot tables", "vlookup", "xlookup",
    "statistics", "statistical analysis", "a/b testing", "hypothesis testing",
    "regression", "forecasting", "predictive modelling", "predictive modeling",
    # Programming
    "python", "r programming", "pandas", "numpy", "matplotlib", "seaborn",
    "scikit-learn", "scikit learn", "tensorflow", "pytorch", "keras",
    "java", "javascript", "typescript", "html", "css", "react", "node.js",
    "node js", "git", "github", "docker", "kubernetes", "aws", "azure",
    "google cloud", "gcp", "linux", "bash", "rest api", "api",
    # AI / ML / GenAI
    "machine learning", "deep learning", "natural language processing", "nlp",
    "large language model", "llm", "generative ai", "genai", "prompt engineering",
    "langchain", "openai", "hugging face", "transformers", "computer vision",
    "chatbot", "rag", "retrieval augmented generation", "fine-tuning",
    "model evaluation", "data labelling", "data labeling", "annotation",
    # Business / PM / ops
    "project management", "agile", "scrum", "kanban", "jira", "confluence",
    "stakeholder management", "requirements gathering", "user stories",
    "product management", "roadmap", "sprint planning", "kpi", "kpis",
    "business analysis", "business analyst", "stakeholder", "documentation",
    "communication", "presentation", "problem solving", "critical thinking",
    "teamwork", "collaboration", "time management", "attention to detail",
    "customer support", "quality assurance", "qa", "testing", "test cases",
    "crm", "salesforce", "hubspot", "zendesk", "servicenow", "freshdesk",
    # Domain
    "finance", "banking", "payments", "fraud detection", "risk analysis",
    "marketing", "digital marketing", "seo", "content writing",
]

STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "our", "are", "will", "can",
    "have", "has", "this", "that", "from", "into", "work", "role", "team",
    "about", "per", "year", "years", "experience", "good", "strong", "able",
    "also", "using", "use", "used", "including", "such", "more", "than",
    "their", "they", "them", "who", "what", "when", "where", "which", "all",
    "any", "its", "our", "not", "but", "etc", "via", "within", "across",
    "between", "through", "under", "over", "both", "each", "one", "two",
    "first", "new", "join", "help", "support", "ensure", "looking", "ideal",
    "candidate", "candidates", "responsibilities", "requirements",
    "qualifications", "skills", "knowledge", "ability", "based", "high",
    "level", "end", "key", "must", "should", "would", "may", "well", "basic",
    "related", "field", "hands", "hands-on", "working", "familiarity",
}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lower-case, collapse whitespace, strip non-alphanumeric (keep + . #)."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s/-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return [t for t in normalize_text(text).split(" ") if t and len(t) > 1]


def extract_keywords(text: str) -> list[str]:
    """
    Extract the JD's keywords: curated skill phrases found in the text,
    plus the most frequent meaningful single words (top 15).
    Returns a de-duplicated list, longest phrases first.
    """
    norm = normalize_text(text)
    padded = f" {norm} "
    found: list[str] = []

    for phrase in sorted(SKILL_KEYWORDS, key=len, reverse=True):
        if f" {phrase} " in padded:
            found.append(phrase)

    # Frequent content words as extra keywords
    counts: dict[str, int] = {}
    for tok in tokenize(text):
        if tok not in STOPWORDS and not tok.isdigit():
            counts[tok] = counts.get(tok, 0) + 1
    frequent = sorted(counts, key=lambda w: (-counts[w], w))
    for word in frequent[:15]:
        if word not in found and not any(word in f for f in found):
            found.append(word)

    return found


def keyword_match(resume_text: str, keywords: list[str]) -> tuple[list[str], list[str]]:
    """Split keywords into matched / missing against the resume text."""
    norm = f" {normalize_text(resume_text)} "
    matched, missing = [], []
    for kw in keywords:
        if f" {kw} " in norm or norm.strip().startswith(kw + " "):
            matched.append(kw)
        else:
            missing.append(kw)
    return matched, missing


# ---------------------------------------------------------------------------
# Section checks
# ---------------------------------------------------------------------------

SECTION_PATTERNS = {
    "contact": [r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", r"\+?\d[\d\s-]{7,}\d", r"linkedin\.com"],
    "experience": [r"\bexperience\b", r"\bintern\b", r"\bworked\b", r"\brole\b"],
    "education": [r"\beducation\b", r"\bb\.?tech\b", r"\bbachelor", r"\bdegree\b", r"\buniversity\b", r"\bcgpa\b", r"\bcollege\b"],
    "skills": [r"\bskills\b", r"\btools\b", r"\btechnologies\b"],
    "projects": [r"\bprojects?\b", r"\bgithub\b"],
    "certifications": [r"\bcertif", r"\bcourse\b"],
}


def check_sections(resume_text: str) -> dict[str, bool]:
    norm = normalize_text(resume_text)
    return {
        name: any(re.search(p, norm) for p in patterns)
        for name, patterns in SECTION_PATTERNS.items()
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@dataclass
class ATSResult:
    score: float                      # 0-100 overall
    tfidf_similarity: float           # 0-1 cosine similarity
    keyword_match_pct: float          # 0-100
    section_score_pct: float          # 0-100
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    jd_keywords: list[str] = field(default_factory=list)
    sections: dict[str, bool] = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)
    verdict: str = ""


def _tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Cosine similarity of TF-IDF vectors; falls back to token overlap."""
    if _SKLEARN_AVAILABLE:
        try:
            vec = TfidfVectorizer(stop_words="english")
            matrix = vec.fit_transform([resume_text, jd_text])
            return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        except ValueError:
            return 0.0
    # Fallback: Jaccard-style token overlap
    a, b = set(tokenize(resume_text)), set(tokenize(jd_text))
    return len(a & b) / len(a | b) if a | b else 0.0


def _verdict(score: float) -> str:
    if score >= 80:
        return "Strong match — ready to submit."
    if score >= 65:
        return "Good match — fix the top missing keywords first."
    if score >= 50:
        return "Partial match — needs targeted tailoring."
    return "Weak match — major tailoring needed."


def analyze_resume(resume_text: str, jd_text: str) -> ATSResult:
    """
    Score a resume against a job description.

    Overall score = 50% keyword match + 30% TF-IDF similarity
                    + 20% resume-section completeness.
    """
    if not resume_text.strip():
        raise ValueError("Resume text is empty.")
    if not jd_text.strip():
        raise ValueError("Job description is empty.")

    jd_keywords = extract_keywords(jd_text)
    matched, missing = keyword_match(resume_text, jd_keywords)
    keyword_pct = (len(matched) / len(jd_keywords) * 100) if jd_keywords else 0.0

    similarity = _tfidf_similarity(resume_text, jd_text)
    similarity_pct = similarity * 100

    sections = check_sections(resume_text)
    # Core sections weigh more than nice-to-haves.
    core = ["contact", "experience", "education", "skills"]
    core_hits = sum(1 for s in core if sections.get(s))
    section_pct = (core_hits / len(core)) * 80 + (
        sum(1 for s in ("projects", "certifications") if sections.get(s)) / 2
    ) * 20

    score = round(
        0.50 * keyword_pct + 0.30 * similarity_pct + 0.20 * section_pct, 1
    )
    score = max(0.0, min(100.0, score))

    suggestions: list[str] = []
    if missing:
        top = ", ".join(missing[:5])
        suggestions.append(
            f"Add these missing JD keywords where honestly true: {top}."
        )
    for name in ("contact", "experience", "education", "skills"):
        if not sections.get(name):
            suggestions.append(f"Add a clear '{name}' section to your resume.")
    if similarity < 0.25:
        suggestions.append(
            "Reword your bullet points to mirror the JD's language — "
            "the wording overlap with the JD is low."
        )
    if len(resume_text.split()) < 150:
        suggestions.append(
            "Your resume looks very short — add quantified achievements "
            "(numbers, % improvements, volumes handled)."
        )
    if not suggestions:
        suggestions.append(
            "Strong coverage — keep the resume to one page and tailor the "
            "top bullet to this exact role before submitting."
        )

    return ATSResult(
        score=score,
        tfidf_similarity=round(similarity, 3),
        keyword_match_pct=round(keyword_pct, 1),
        section_score_pct=round(section_pct, 1),
        matched_keywords=matched,
        missing_keywords=missing,
        jd_keywords=jd_keywords,
        sections=sections,
        suggestions=suggestions,
        verdict=_verdict(score),
    )


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from PDF bytes. Tries pypdf first, falls back to pdfplumber.
    Raises ValueError if nothing readable is found.
    """
    import io

    text_parts: list[str] = []

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            text_parts.append(page.extract_text() or "")
    except Exception:
        pass

    if not "".join(text_parts).strip():
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                text_parts = [(p.extract_text() or "") for p in pdf.pages]
        except Exception:
            pass

    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError(
            "Could not extract any text from this PDF. "
            "It may be a scanned image — try a text-based PDF."
        )
    return text


# ---------------------------------------------------------------------------
# Optional LLM feedback (only when an API key is configured)
# ---------------------------------------------------------------------------

def llm_feedback(resume_text: str, jd_text: str, result: ATSResult) -> str | None:
    """
    Return AI-written improvement suggestions, or None when no LLM is
    configured / the call fails. Never raises — the app works without it.
    """
    import os

    prompt = (
        "You are a resume coach. A fresher's resume scored "
        f"{result.score}/100 against a job description. "
        f"Matched keywords: {', '.join(result.matched_keywords) or 'none'}. "
        f"Missing keywords: {', '.join(result.missing_keywords) or 'none'}. "
        "Give 4-6 short, concrete, honest suggestions to improve the resume "
        "for this JD. Never invent experience or skills the candidate "
        "does not have — flag gaps as things to learn or build instead.\n\n"
        f"RESUME:\n{resume_text[:4000]}\n\nJOB DESCRIPTION:\n{jd_text[:4000]}"
    )

    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
            return llm.invoke(prompt).content  # type: ignore[return-value]
        except Exception:
            return None

    if os.getenv("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
            return llm.invoke(prompt).content  # type: ignore[return-value]
        except Exception:
            return None

    return None
