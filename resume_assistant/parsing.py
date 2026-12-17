"""Turn a PDF / DOCX / TXT resume into clean text split into labelled sections."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass, field


class ResumeParseError(ValueError):
    """Raised when a file can't be read or contains no text."""


# Canonical section -> headings that mean it (compared after normalising case,
# punctuation and "&"). Order matters only for readability.
SECTION_ALIASES: dict[str, list[str]] = {
    "Summary": [
        "summary", "professional summary", "career summary", "profile",
        "professional profile", "objective", "career objective", "about me",
        "about", "personal statement",
    ],
    "Experience": [
        "experience", "work experience", "professional experience",
        "employment", "employment history", "work history", "internships",
        "internship", "internship experience", "industry experience",
        "relevant experience", "research experience",
    ],
    "Education": [
        "education", "academic details", "academics", "academic background",
        "educational qualifications", "educational background",
        "qualifications", "academic qualifications", "education and training",
    ],
    "Skills": [
        "skills", "technical skills", "computer skills", "core competencies",
        "key skills", "technologies", "tech stack", "tools and technologies",
        "skills and tools", "technical proficiency", "competencies",
        "skills and interests", "programming skills",
    ],
    "Projects": [
        "projects", "major projects", "other projects", "academic projects",
        "personal projects", "key projects", "selected projects",
        "project experience", "research projects",
    ],
    "Certifications": [
        "certifications", "certificates", "certification", "licenses",
        "licenses and certifications", "certifications and courses",
        "courses and certifications", "online courses", "trainings",
        "training",
    ],
    "Coursework": ["relevant courses", "coursework", "relevant coursework", "courses"],
    "Achievements": [
        "achievements", "awards", "honors", "honours", "scholastic achievements",
        "accomplishments", "awards and achievements", "honors and awards",
        "awards and honors", "key achievements",
    ],
    "Publications": ["publications", "papers", "research papers", "patents"],
    "Activities": [
        "extra curricular activities", "extracurricular activities",
        "extra curricular", "activities", "volunteering", "volunteer experience",
        "leadership", "leadership experience", "position of responsibility",
        "positions of responsibility",
    ],
    "Conferences": ["conferences", "conferences workshops attended", "workshops", "talks"],
    "Languages": ["languages", "languages known", "spoken languages"],
    "Interests": ["interests", "hobbies", "hobbies and interests"],
    "References": ["references", "referees"],
}

_HEADING_LOOKUP = {
    alias: canonical for canonical, aliases in SECTION_ALIASES.items() for alias in aliases
}

BULLET_CHARS = "•●▪■◦‣∙·*–➢➤►✓✔"


@dataclass
class Section:
    canonical: str  # "Projects"
    heading: str  # as written, e.g. "Major Projects"
    text: str
    page: int  # 1-based page where the section starts

    @property
    def label(self) -> str:
        return self.heading


@dataclass
class ResumeDoc:
    filename: str
    text: str
    sections: list[Section]
    pages: int
    name: str
    sha: str
    doc_id: str = "R1"  # reassigned by the app when several resumes are loaded
    source: str = "upload"
    meta: dict = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.name or self.filename

    def section(self, canonical: str) -> list[Section]:
        return [s for s in self.sections if s.canonical == canonical]

    def has_section(self, canonical: str) -> bool:
        return any(s.canonical == canonical for s in self.sections)

    def word_count(self) -> int:
        return len(self.text.split())


# ---------------------------------------------------------------- extraction


def _pdf_pages(data: bytes) -> list[str]:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt / not a PDF
        raise ResumeParseError(f"Could not open the PDF ({exc}).") from exc
    if doc.needs_pass:
        raise ResumeParseError("The PDF is password-protected.")
    # sort=True reads top-to-bottom, left-to-right, which keeps table rows
    # (dates | degree | school | grade) on one line.
    return [page.get_text("text", sort=True) for page in doc]


def _docx_pages(data: bytes) -> list[str]:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ResumeParseError(f"Could not open the Word file ({exc}).") from exc
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append("  ".join(dict.fromkeys(cells)))
    return ["\n".join(lines)]


def extract_pages(data: bytes, filename: str) -> list[str]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return _pdf_pages(data)
    if name.endswith(".docx"):
        return _docx_pages(data)
    if name.endswith((".txt", ".md")):
        return [data.decode("utf-8", errors="replace")]
    raise ResumeParseError("Unsupported file type. Upload a PDF, DOCX or TXT file.")


# ---------------------------------------------------------------- cleaning


def clean_text(text: str) -> str:
    # NFKC turns ligatures such as "ﬁ" into "fi"; without it "classiﬁers"
    # never matches a search for "classifiers".
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[​‌‍﻿]", "", text)
    # Re-join words hyphenated across a line break: "previ-\nously".
    text = re.sub(r"([a-z])-\n\s*([a-z])", r"\1\2", text)
    lines = []
    for raw in text.split("\n"):
        line = raw.strip()
        line = re.sub(rf"^([{re.escape(BULLET_CHARS)}])\s+", r"\1 ", line)
        # Wide gaps come from table columns; keep them as a visible separator.
        line = re.sub(r"(?<=\S) {3,}(?=\S)", "  |  ", line)
        line = re.sub(r"[ \t]{2,}(?!\|)", " ", line)
        lines.append(line)
    # A bullet glyph alone on a line belongs to the next line.
    merged: list[str] = []
    for line in lines:
        if merged and merged[-1] in tuple(BULLET_CHARS) and line:
            merged[-1] = f"• {line}"
        else:
            merged.append(line)
    out = "\n".join(merged)
    out = re.sub(rf"^[{re.escape(BULLET_CHARS)}]\s*", "• ", out, flags=re.M)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------------------------------------------------------------- sections


def _norm_heading(line: str) -> str:
    s = line.strip().lower().replace("&", " and ")
    s = re.sub(r"[^a-z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_heading(line: str) -> str | None:
    """Return the canonical section for a heading line, or None."""
    stripped = line.strip()
    if not stripped or len(stripped) > 45 or stripped.startswith("•"):
        return None
    if "|" in stripped or len(stripped.split()) > 5:
        return None
    return _HEADING_LOOKUP.get(_norm_heading(stripped))


def split_sections(pages: list[str]) -> list[Section]:
    sections: list[Section] = []
    current = Section("Header", "Header", "", 1)
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            current.text = body
            sections.append(current)

    for page_no, page in enumerate(pages, start=1):
        for line in page.split("\n"):
            canonical = match_heading(line)
            if canonical:
                flush()
                current = Section(canonical, line.strip().rstrip(":").strip().title()
                                  if line.strip().isupper() else line.strip().rstrip(":").strip(),
                                  "", page_no)
                buffer = []
            else:
                buffer.append(line)
    flush()

    # Make labels unique so citations like [Projects] point at one block.
    seen: dict[str, int] = {}
    for s in sections:
        seen[s.heading] = seen.get(s.heading, 0) + 1
        if seen[s.heading] > 1:
            s.heading = f"{s.heading} ({seen[s.heading]})"
    return sections


_NAME_STOP = re.compile(r"resume|curriculum|vitae|\bcv\b|@|http|www\.|\d", re.I)


def guess_name(sections: list[Section], filename: str) -> str:
    header = next((s for s in sections if s.canonical == "Header"), None)
    candidates = header.text.split("\n")[:6] if header else []
    for line in candidates:
        first = line.split("|")[0].strip()
        words = first.split()
        if 2 <= len(words) <= 4 and not _NAME_STOP.search(first) and all(
            w[0].isupper() and w.replace(".", "").replace("-", "").replace("'", "").isalpha()
            for w in words
        ):
            return first
    stem = re.sub(r"\.(pdf|docx|txt|md)$", "", filename, flags=re.I)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\b(resume|cv|final|new|updated|\d+)\b", "", stem, flags=re.I)
    return re.sub(r"\s+", " ", stem).strip().title()


# ---------------------------------------------------------------- entry point


def parse_resume(data: bytes, filename: str, source: str = "upload") -> ResumeDoc:
    if not data:
        raise ResumeParseError("The file is empty.")
    raw_pages = extract_pages(data, filename)
    pages = [clean_text(p) for p in raw_pages]
    full = "\n\n".join(p for p in pages if p)
    if len(full.split()) < 20:
        raise ResumeParseError(
            "No readable text found. If this is a scanned PDF, export it as a "
            "text-based PDF or DOCX and upload again."
        )
    sections = split_sections(pages)
    return ResumeDoc(
        filename=filename,
        text=full,
        sections=sections,
        pages=len(raw_pages),
        name=guess_name(sections, filename),
        sha=hashlib.sha256(data).hexdigest()[:16],
        source=source,
    )
