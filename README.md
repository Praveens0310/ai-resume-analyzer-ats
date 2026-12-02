# AI Resume Analyzer — ATS Score

Upload a resume PDF, paste a job description, and get an **ATS-style score**,
matched vs missing keywords, and concrete suggestions to tailor the resume —
**with no API key required**.

Inspired by tutorial: https://youtu.be/iYOz165wGkQ

## What it does

- 📄 Extracts text from a resume PDF (`pypdf`, with `pdfplumber` fallback)
- 🎯 Scores the resume against a job description:
  - **Keyword match** — curated skill vocabulary + frequent JD terms, split into matched vs missing
  - **TF-IDF cosine similarity** — how closely the resume's wording mirrors the JD
  - **Section checks** — contact, experience, education, skills, projects, certifications
- 💡 Gives actionable suggestions (top missing keywords, missing sections, wording overlap)
- 🤖 Optional AI feedback via LangChain (OpenAI or Google Gemini) when an API key is set — the app works fully without one

## How scoring works

```
Overall ATS score (0–100) =
    50% × keyword-match %        (JD keywords found in the resume)
  + 30% × TF-IDF similarity × 100
  + 20% × section completeness % (contact / experience / education / skills = 80%,
                                  projects / certifications = 20%)
```

Verdicts: ≥ 80 Strong match · 65–79 Good match · 50–64 Partial match · < 50 Weak match.

## Verified sample run

Sample fresher Data Analyst resume vs sample Data Analyst JD (both in `sample_data/`):

| Metric | Value |
|---|---|
| **ATS score** | **68.5 / 100** |
| TF-IDF similarity | 0.507 |
| Keyword match | 66.7% (22 of 33 JD keywords) |
| Section completeness | 100% (all 6 sections present) |
| Verdict | Good match — fix the top missing keywords first |

Matched (22): attention to detail, data visualisation, microsoft excel, google sheets, data analysis, data cleaning, communication, pivot tables, power query, dashboards, statistics, dashboard, power bi, tableau, python, pandas, excel, numpy, sql, dax, analyst, reports

Missing (11): stakeholder management, statistical analysis, data wrangling, looker studio, a/b testing, forecasting, stakeholder, regression, testing, looker, etl

## Tech stack

- **Python 3.10+**, **Streamlit** (UI)
- **pypdf / pdfplumber** (PDF text extraction)
- **scikit-learn** (TF-IDF + cosine similarity)
- **LangChain + langchain-openai / langchain-google-genai** (optional AI feedback)
- **python-dotenv** (API keys from `.env`)

## Setup

```bash
git clone https://github.com/Praveens0310/ai-resume-analyzer-ats.git
cd ai-resume-analyzer-ats
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional — enable AI-written feedback:

```bash
cp .env.example .env
# then add your key: OPENAI_API_KEY=...  or  GOOGLE_API_KEY=...
```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints, upload a resume PDF, paste a job
description, and click **Analyse resume**. Or click **Load sample data** in the
sidebar to try it with the included sample resume + JD.

## Tests

```bash
pytest test_analyzer.py -v
# 5 tests: keyword extraction, matched/missing split, section checks,
# full-analysis score range, empty-input errors
```

## Honest limits

- **Keyword ATS is an estimate, not an employer's real scorer.** No tool can
  see how a company's actual ATS ranks resumes; use this to tailor, not as
  a guarantee.
- Keyword matching is literal: synonyms ("ML" vs "machine learning") and
  skills shown only in images are missed.
- Scanned/image-only PDFs extract no text — use a text-based PDF.
- The AI feedback (when enabled) must never invent experience or skills —
  it is prompted to flag gaps as things to learn or build instead.

## Project structure

```
app.py                  Streamlit UI (upload PDF + paste JD → results)
analyzer.py             Pure scoring logic (no Streamlit, unit-testable)
test_analyzer.py        pytest tests for analyzer.py
requirements.txt        Pinned dependencies
.env.example            Optional API keys (never commit a real .env)
sample_data/
  sample_resume.pdf         Sample fresher Data Analyst resume (placeholder details)
  sample_job_description.txt
  generate_sample_resume.py Script that builds the sample PDF
```

## License

MIT — free to use and adapt.
