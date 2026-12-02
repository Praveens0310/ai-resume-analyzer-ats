"""Tests for analyzer.py — run with:  pytest test_analyzer.py -v
(or: python -m pytest test_analyzer.py)
"""

from analyzer import (
    analyze_resume,
    check_sections,
    extract_keywords,
    keyword_match,
)


RESUME = """
Aarav Sharma
Data Analyst | aarav.sharma@example.com | +91 98765 43210 | linkedin.com/in/aaravsharma
SUMMARY
B.Tech Graduate with hands-on experience in data analysis, dashboards and SQL.
EXPERIENCE
Data Analyst & IT Support — ABC Skills University | Apr-May 2025
- Cleaned and analysed placement data using Microsoft Excel and SQL.
- Built a Power BI dashboard and pivot tables for stakeholders.
PROJECTS
Customer Support Ticket Analytics | Python, Pandas, Power BI
SKILLS
Python, Pandas, NumPy, SQL, MySQL, Microsoft Excel, Power BI, Tableau, DAX,
Power Query, Google Sheets, data cleaning, data visualisation, statistics,
Git, GitHub, communication, attention to detail
EDUCATION
B.Tech, Computer Science & Engineering — ABC Institute of Technology | CGPA 7.50
CERTIFICATIONS
Data Analytics Certificate — Coding Academy
"""

JD = """
Data Analyst (Fresher)
Requirements: Strong SQL skills, Microsoft Excel, Power BI, Tableau,
Python with Pandas, data visualisation, dashboard design, data cleaning,
communication, attention to detail, ETL, A/B testing, statistical analysis.
Bachelor's degree required.
"""


def test_keyword_extraction_finds_jd_skills():
    kws = extract_keywords(JD)
    for expected in ("sql", "power bi", "python", "pandas", "tableau"):
        assert expected in kws, f"{expected} missing from {kws}"


def test_keyword_match_splits_matched_and_missing():
    matched, missing = keyword_match(RESUME, ["sql", "power bi", "snowflake", "rust"])
    assert "sql" in matched and "power bi" in matched
    assert "snowflake" in missing and "rust" in missing


def test_section_checks_detect_all_core_sections():
    sections = check_sections(RESUME)
    assert sections["contact"] is True
    assert sections["experience"] is True
    assert sections["education"] is True
    assert sections["skills"] is True


def test_full_analysis_scores_strong_match():
    result = analyze_resume(RESUME, JD)
    assert 0.0 <= result.score <= 100.0
    assert result.score >= 65, f"expected a good match, got {result.score}"
    assert result.keyword_match_pct > 50
    assert result.matched_keywords, "expected some matched keywords"
    assert result.missing_keywords, "expected some missing keywords (ETL etc.)"
    assert result.suggestions, "expected at least one suggestion"


def test_empty_inputs_raise_value_error():
    import pytest

    with pytest.raises(ValueError):
        analyze_resume("", JD)
    with pytest.raises(ValueError):
        analyze_resume(RESUME, "   ")
