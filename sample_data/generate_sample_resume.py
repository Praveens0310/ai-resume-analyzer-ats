"""Generate sample_data/sample_resume.pdf — a realistic fresher
Data Analyst resume with placeholder personal details (not a real person).
Run: python generate_sample_resume.py
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

OUT = "sample_data/sample_resume.pdf"

LINES = [
    ("Aarav Sharma", 16, True),
    ("Data Analyst | aarav.sharma@example.com | +91 98765 43210 | linkedin.com/in/aaravsharma", 9, False),
    ("", 9, False),
    ("SUMMARY", 11, True),
    ("B.Tech Graduate with hands-on experience in data analysis, dashboards and SQL. "
     "Built analytics projects using Python, Power BI and Excel, and looking for a "
     "fresher Data Analyst role.", 9, False),
    ("", 9, False),
    ("EXPERIENCE", 11, True),
    ("Data Analyst & IT Support — ABC Skills University (Placement Cell) | Apr–May 2025", 9, True),
    ("- Cleaned and analysed placement data for 500+ students using Microsoft Excel and SQL.", 9, False),
    ("- Built a Power BI dashboard tracking placement rates, improving reporting time by 40%.", 9, False),
    ("- Created pivot tables and weekly reports for stakeholders.", 9, False),
    ("", 9, False),
    ("PROJECTS", 11, True),
    ("Customer Support Ticket Analytics | Python, Pandas, Power BI", 9, True),
    ("- Analysed 8,200 support tickets; found SLA compliance of 84.9% and the top failure drivers.", 9, False),
    ("- Built 27 DAX measures and a star-schema data model for the dashboard.", 9, False),
    ("E-commerce Sales & Inventory Analysis | SQL, Excel", 9, True),
    ("- Wrote SQL queries for customer lifetime value and stockout-risk inventory logic.", 9, False),
    ("", 9, False),
    ("SKILLS", 11, True),
    ("Python, Pandas, NumPy, SQL, MySQL, Microsoft Excel, Power BI, Tableau, DAX, "
     "Power Query, Google Sheets, data cleaning, data visualisation, dashboard design, "
     "statistics, Git, GitHub, HTML, CSS, communication, problem solving, attention to detail", 9, False),
    ("", 9, False),
    ("EDUCATION", 11, True),
    ("B.Tech, Computer Science & Engineering — ABC Institute of Technology | 2022–2026 | CGPA 7.50", 9, False),
    ("Class XII — 81.0% | Class X — 87.0%", 9, False),
    ("", 9, False),
    ("CERTIFICATIONS", 11, True),
    ("Data Analytics Certificate — Coding Academy (Mar–May 2025)", 9, False),
    ("Data Analytics Job Simulation — Forage (Oct–Nov 2025)", 9, False),
]


def main() -> None:
    c = canvas.Canvas(OUT, pagesize=A4)
    width, height = A4
    y = height - 20 * mm
    for text, size, bold in LINES:
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        # Simple word wrap at ~105 characters
        while len(text) > 105:
            cut = text[:105].rfind(" ")
            c.drawString(15 * mm, y, text[:cut])
            text = text[cut + 1:]
            y -= (size + 2)
        c.drawString(15 * mm, y, text)
        y -= (size + 4)
    c.save()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
