import io

import pytest

from resume_assistant.parsing import ResumeParseError, clean_text, match_heading, parse_resume


def test_sample_pdf_sections(sample_doc):
    canon = [s.canonical for s in sample_doc.sections]
    assert sample_doc.name == "Saurabh Gupta"
    assert sample_doc.pages == 3
    for expected in ["Header", "Education", "Summary", "Projects", "Skills", "Achievements", "References"]:
        assert expected in canon
    headings = [s.heading for s in sample_doc.sections]
    assert "Major Projects" in headings and "Other Projects" in headings


def test_text_is_cleaned(sample_doc):
    assert "classifiers" in sample_doc.text  # ligature "ﬁ" normalised
    assert "previously" in sample_doc.text  # hyphenated line break re-joined
    assert "ﬁ" not in sample_doc.text


def test_every_word_survives_sectioning(sample_doc):
    joined = "\n".join(s.text for s in sample_doc.sections)
    for needle in ["Topcoder", "9.938", "Kalpana Chawla", "MySQL", "Funny Cell", "Captcha Reader"]:
        assert needle in joined


@pytest.mark.parametrize("line,expected", [
    ("EXPERIENCE", "Experience"),
    ("Work Experience:", "Experience"),
    ("Technical Skills", "Skills"),
    ("Awards & Honors", "Achievements"),
    ("• Built a parser for experience data", None),
    ("I have experience with many tools and stuff", None),
])
def test_match_heading(line, expected):
    assert match_heading(line) == expected


def test_clean_text_bullets():
    assert clean_text("●   Led a team\n•\nShipped it") == "• Led a team\n• Shipped it"


def test_txt_resume(text_doc):
    assert text_doc.name == "Priya Sharma"
    assert [s.canonical for s in text_doc.sections] == ["Header", "Summary", "Experience", "Education", "Skills"]
    assert text_doc.sections[2].heading == "Experience"  # ALL CAPS heading is title-cased


def test_docx_resume():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    for line in ["Alex Kim", "alex@example.com", "Education", "MSc Data Science, 2022",
                 "Skills", "Python, pandas, scikit-learn, Tableau and SQL for analytics work",
                 "Projects", "Churn model that predicted customer churn with 0.87 AUC on 50k customers"]:
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    doc = parse_resume(buf.getvalue(), "alex.docx")
    assert doc.name == "Alex Kim"
    assert {"Education", "Skills", "Projects"} <= {s.canonical for s in doc.sections}


def test_rejects_empty_and_unknown():
    with pytest.raises(ResumeParseError):
        parse_resume(b"", "x.pdf")
    with pytest.raises(ResumeParseError):
        parse_resume(b"hello", "x.png")
    with pytest.raises(ResumeParseError):
        parse_resume(b"too short", "x.txt")
    with pytest.raises(ResumeParseError):
        parse_resume(b"%PDF-broken", "x.pdf")
