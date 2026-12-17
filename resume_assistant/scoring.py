"""Deterministic resume checks (ATS-readiness) and job-description keyword match.

These scores are rule-based and explainable, so they don't change between runs
and each point can be traced to a check. The AI review in analysis.py adds
judgement on top of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parsing import ResumeDoc
from .skills import find_skills

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE = re.compile(r"(\+?\d[\d\s().-]{8,}\d)")
LINKEDIN = re.compile(r"linkedin\.com/\S+", re.I)
GITHUB = re.compile(r"github\.com/\S+|gitlab\.com/\S+", re.I)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
DATE = re.compile(
    r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+(19|20)?\d{2}\b",
    re.I,
)
NUMBER = re.compile(r"\d+(\.\d+)?\s*(%|x\b|k\b|m\b|\+)|\$\s?\d|\b\d{2,}\b")

ACTION_VERBS = set(
    """achieved analyzed architected automated built collaborated conceptualized
    created debugged delivered deployed designed developed drove engineered
    enhanced established evaluated executed expanded founded generated grew
    implemented improved increased initiated integrated introduced investigated
    launched led maintained managed mentored migrated modeled optimized
    orchestrated organized owned pioneered planned presented processed produced
    published reduced refactored researched resolved restructured revamped scaled
    secured shipped simplified spearheaded streamlined supervised taught tested
    trained transformed upgraded won wrote""".split()
)

WEAK_PHRASES = [
    "responsible for", "worked on", "helped with", "involved in", "duties included",
    "various", "etc.", "hardworking", "hard working", "team player", "go-getter",
    "detail oriented", "detail-oriented", "self-motivated", "quick learner",
    "fast learner", "passionate", "synergy", "think outside the box",
]


@dataclass
class Check:
    name: str
    points: float
    max_points: float
    status: str  # "good", "warn", "bad"
    detail: str
    tip: str = ""


@dataclass
class ResumeReport:
    score: int
    checks: list[Check]
    skills: list[str]
    stats: dict = field(default_factory=dict)

    @property
    def grade(self) -> str:
        if self.score >= 85:
            return "Excellent"
        if self.score >= 70:
            return "Good"
        if self.score >= 50:
            return "Needs work"
        return "Weak"


def _bullets(doc: ResumeDoc) -> list[str]:
    """Bullet-like lines from experience/project style sections."""
    lines = []
    for s in doc.sections:
        if s.canonical in {"Experience", "Projects", "Activities", "Achievements", "Summary"}:
            for line in s.text.split("\n"):
                line = line.strip().lstrip("• ").strip()
                if len(line.split()) >= 6:
                    lines.append(line)
    return lines


def _status(ratio: float, good: float, ok: float) -> str:
    return "good" if ratio >= good else "warn" if ratio >= ok else "bad"


def score_resume(doc: ResumeDoc) -> ResumeReport:
    text = doc.text
    checks: list[Check] = []

    # 1. Contact info (15)
    found = {
        "email": bool(EMAIL.search(text)),
        "phone": bool(PHONE.search(text)),
        "LinkedIn": bool(LINKEDIN.search(text)),
        "GitHub/portfolio": bool(GITHUB.search(text) or URL.search(text)),
    }
    pts = 5 * found["email"] + 4 * found["phone"] + 3 * found["LinkedIn"] + 3 * found["GitHub/portfolio"]
    missing = [k for k, v in found.items() if not v]
    checks.append(Check(
        "Contact details", pts, 15,
        "good" if pts >= 12 else "warn" if pts >= 8 else "bad",
        "Found: " + ", ".join(k for k, v in found.items() if v) if any(found.values()) else "No contact details found.",
        f"Add {', '.join(missing)} near the top." if missing else "",
    ))

    # 2. Core sections (20)
    has_work = doc.has_section("Experience")
    has_proj = doc.has_section("Projects")
    core = {
        "Experience or Projects": has_work or has_proj,
        "Education": doc.has_section("Education"),
        "Skills": doc.has_section("Skills"),
        "Summary/Objective": doc.has_section("Summary"),
    }
    weights = {"Experience or Projects": 8, "Education": 5, "Skills": 5, "Summary/Objective": 2}
    pts = sum(weights[k] for k, v in core.items() if v)
    missing = [k for k, v in core.items() if not v]
    checks.append(Check(
        "Standard sections", pts, 20,
        "good" if pts >= 18 else "warn" if pts >= 12 else "bad",
        f"Detected {len(doc.sections)} sections: " + ", ".join(s.heading for s in doc.sections if s.canonical != "Header"),
        f"Add a clearly titled {', '.join(missing)} section; ATS parsers look for standard headings." if missing else "",
    ))

    # 3. Length (10)
    words = doc.word_count()
    if 350 <= words <= 900 and doc.pages <= 2:
        pts, status, tip = 10, "good", ""
    elif words < 250:
        pts, status, tip = 4, "bad", "The resume is thin. Add detail on what you built and the results."
    elif words > 1100 or doc.pages > 2:
        pts, status, tip = 6, "warn", "Aim for 1 page (students) or 2 pages (experienced). Cut older or less relevant items."
    else:
        pts, status, tip = 8, "warn", "Length is acceptable; tighten wording where you can."
    checks.append(Check("Length", pts, 10, status, f"{words} words across {doc.pages} page(s).", tip))

    # 4. Quantified impact (20)
    bullets = _bullets(doc)
    quantified = [b for b in bullets if NUMBER.search(b)]
    ratio = len(quantified) / len(bullets) if bullets else 0.0
    checks.append(Check(
        "Quantified impact", round(20 * min(ratio / 0.5, 1.0), 1), 20, _status(ratio, 0.4, 0.2),
        f"{len(quantified)} of {len(bullets)} description lines contain a number or metric ({ratio:.0%}).",
        "Add numbers: users, % improvement, time saved, dataset size, accuracy, revenue." if ratio < 0.4 else "",
    ))

    # 5. Action verbs (10)
    starts = [b.split()[0].lower().strip(",.:;") for b in bullets if b.split()]
    strong = [w for w in starts if w in ACTION_VERBS]
    ratio_v = len(strong) / len(starts) if starts else 0.0
    checks.append(Check(
        "Strong action verbs", round(10 * min(ratio_v / 0.6, 1.0), 1), 10, _status(ratio_v, 0.5, 0.25),
        f"{len(strong)} of {len(starts)} lines start with an action verb ({ratio_v:.0%}).",
        "Start bullets with verbs like Built, Led, Reduced, Automated, Shipped." if ratio_v < 0.5 else "",
    ))

    # 6. Weak phrases & pronouns (10)
    lower = text.lower()
    weak = [p for p in WEAK_PHRASES if p in lower]
    pronouns = len(re.findall(r"\b(i|me|my)\b", lower))
    pts = max(0, 10 - 2 * len(weak) - (2 if pronouns > 3 else 0))
    detail = []
    if weak:
        detail.append("Weak phrases: " + ", ".join(f'"{w}"' for w in weak))
    if pronouns:
        detail.append(f"{pronouns} first-person pronoun(s)")
    checks.append(Check(
        "Concise, active wording", pts, 10, "good" if pts >= 8 else "warn" if pts >= 5 else "bad",
        "; ".join(detail) or "No clichés or filler phrases found.",
        "Replace filler with concrete outcomes and drop 'I/my'." if pts < 10 else "",
    ))

    # 7. Skills coverage (10)
    skills = find_skills(text)
    pts = min(10, round(len(skills) / 12 * 10, 1))
    checks.append(Check(
        "Recognisable skills", pts, 10, _status(len(skills), 10, 5),
        f"{len(skills)} recognised skills.",
        "List tools and technologies explicitly in a Skills section; ATS keyword filters match exact names." if len(skills) < 10 else "",
    ))

    # 8. Dates (5)
    dated = [s for s in doc.sections if s.canonical in {"Experience", "Projects", "Education"}]
    with_dates = [s for s in dated if DATE.search(s.text)]
    pts = 5 if dated and len(with_dates) == len(dated) else 2 if with_dates else 0
    checks.append(Check(
        "Dates on entries", pts, 5, "good" if pts == 5 else "warn" if pts else "bad",
        f"{len(with_dates)} of {len(dated)} experience/project/education sections include dates.",
        "Add month + year ranges to every role and project." if pts < 5 else "",
    ))

    score = round(sum(c.points for c in checks) / sum(c.max_points for c in checks) * 100)
    stats = {"words": words, "pages": doc.pages, "bullets": len(bullets), "sections": len(doc.sections)}
    return ResumeReport(score, checks, skills, stats)


# ---------------------------------------------------------------- JD match

YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|to)?\s*(?:\d{1,2}\s*)?years?", re.I)


@dataclass
class KeywordMatch:
    score: int  # 0-100
    required: list[str]
    matched: list[str]
    missing: list[str]
    extra: list[str]
    years_required: int | None


def keyword_match(doc: ResumeDoc, jd_text: str) -> KeywordMatch:
    jd_skills = find_skills(jd_text)
    resume_skills = set(find_skills(doc.text, expand=True))
    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    extra = [s for s in find_skills(doc.text) if s not in jd_skills]
    score = round(100 * len(matched) / len(jd_skills)) if jd_skills else 0
    years = [int(m.group(1)) for m in YEARS.finditer(jd_text) if int(m.group(1)) <= 20]
    return KeywordMatch(score, jd_skills, matched, missing, extra, min(years) if years else None)
