"""Decide what resume text the model sees for a question.

Strategy:
1. If all loaded resumes fit in the character budget, send *everything*,
   labelled by section. A typical resume is 3-8k characters, so this is the
   normal path, and the model can never miss a project or skill the way
   top-k chunk retrieval did in v1.
2. Otherwise (many or very long resumes), split each section into chunks and
   rank them with BM25 plus a small boost for the section the question is
   about. BM25 is a good fit for resumes: questions name exact terms
   ("MySQL", "IIT Delhi", "Kubernetes") that lexical search matches reliably,
   and it needs no model download.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .config import CHUNK_CHARS, FULL_CONTEXT_CHAR_BUDGET, RETRIEVAL_TOP_K
from .parsing import ResumeDoc, Section

# ---------------------------------------------------------------- data


@dataclass
class Chunk:
    doc_id: str
    canonical: str
    heading: str
    text: str
    page: int

    def label(self, multi: bool) -> str:
        return f"{self.doc_id} · {self.heading}" if multi else self.heading


@dataclass
class ContextBlock:
    label: str
    doc_id: str
    heading: str
    text: str
    page: int


@dataclass
class Context:
    blocks: list[ContextBlock]
    mode: str  # "full" or "retrieved"

    @property
    def labels(self) -> dict[str, ContextBlock]:
        return {b.label: b for b in self.blocks}

    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


# ---------------------------------------------------------------- chunking


def chunk_section(doc_id: str, section: Section, max_chars: int = CHUNK_CHARS) -> list[Chunk]:
    """Split a section on bullet / paragraph boundaries, never mid-sentence."""
    if len(section.text) <= max_chars:
        return [Chunk(doc_id, section.canonical, section.heading, section.text, section.page)]
    units = re.split(r"\n(?=• )|\n\n", section.text)
    chunks, buf = [], ""
    for unit in units:
        if buf and len(buf) + len(unit) + 1 > max_chars:
            chunks.append(buf.strip())
            buf = ""
        buf += unit + "\n"
    if buf.strip():
        chunks.append(buf.strip())
    return [Chunk(doc_id, section.canonical, section.heading, c, section.page) for c in chunks]


def chunk_docs(docs: list[ResumeDoc]) -> list[Chunk]:
    return [c for d in docs for s in d.sections for c in chunk_section(d.doc_id, s)]


# ---------------------------------------------------------------- BM25

_STOP = set(
    "a an and are as at be by did do does for from has have he her his how i in is it its "
    "me my of on or she that the their them they this to was were what when where which who "
    "why will with you your candidate resume about any all list tell give show please".split()
)


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9+#.]*", text.lower())
    return [t.rstrip(".") for t in toks if t.rstrip(".") not in _STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / len(docs)) if docs else 0.0
        self.tf = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.lens):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    )
            out.append(s)
        return out


# Words in a question that point at a section. Used only to boost scores,
# never to rewrite the question the model sees.
SECTION_INTENT = {
    "Skills": ["skill", "language", "technolog", "tool", "stack", "framework", "know", "proficien", "database", "software"],
    "Experience": ["experience", "work", "job", "intern", "role", "company", "employ", "responsib", "career"],
    "Education": ["educat", "degree", "college", "university", "school", "cgpa", "gpa", "grade", "studied", "graduat", "marks", "percentage"],
    "Projects": ["project", "built", "developed", "implement"],
    "Achievements": ["award", "achievement", "rank", "scholarship", "honor", "prize", "won"],
    "Certifications": ["certif", "course", "training", "license"],
    "Coursework": ["course", "subject", "studied"],
    "Summary": ["objective", "goal", "summary", "about", "interest", "career"],
    "Activities": ["extracurricular", "extra curricular", "activit", "volunteer", "leadership", "responsibility", "club"],
    "Publications": ["publication", "paper", "patent", "published"],
    "Conferences": ["conference", "workshop", "attended"],
    "References": ["reference", "referee", "recommend"],
    "Header": ["contact", "email", "phone", "linkedin", "github", "name", "address", "website"],
}


def section_boost(question: str) -> dict[str, float]:
    q = question.lower()
    return {
        sec: 1.0
        for sec, cues in SECTION_INTENT.items()
        if any(c in q for c in cues)
    }


def rank_chunks(chunks: list[Chunk], question: str) -> list[tuple[float, Chunk]]:
    if not chunks:
        return []
    index = BM25([tokenize(f"{c.heading} {c.text}") for c in chunks])
    base = index.scores(tokenize(question))
    top = max(base) or 1.0
    boosts = section_boost(question)
    # Normalise so the section boost is worth about half the best lexical hit.
    scored = [
        (b / top + 0.5 * boosts.get(c.canonical, 0.0), c) for b, c in zip(base, chunks)
    ]
    return sorted(scored, key=lambda x: x[0], reverse=True)


# ---------------------------------------------------------------- context


def _merge(chunks: list[Chunk], multi: bool) -> list[ContextBlock]:
    """Merge chunks of the same section, keeping document order."""
    blocks: dict[str, ContextBlock] = {}
    for c in chunks:
        label = c.label(multi)
        if label in blocks:
            blocks[label].text += "\n" + c.text
        else:
            blocks[label] = ContextBlock(label, c.doc_id, c.heading, c.text, c.page)
    return list(blocks.values())


def build_context(
    docs: list[ResumeDoc],
    question: str,
    budget: int = FULL_CONTEXT_CHAR_BUDGET,
    top_k: int = RETRIEVAL_TOP_K,
) -> Context:
    multi = len(docs) > 1
    chunks = chunk_docs(docs)
    total = sum(len(c.text) for c in chunks)
    if total <= budget:
        return Context(_merge(chunks, multi), "full")

    ranked = rank_chunks(chunks, question)
    chosen: list[Chunk] = []
    used = 0

    def take(c: Chunk) -> None:
        nonlocal used
        if c not in chosen and used + len(c.text) <= budget:
            chosen.append(c)
            used += len(c.text)

    # Always keep each resume's header (name and contact) so answers can name people.
    for c in chunks:
        if c.canonical == "Header":
            take(c)
    # With several resumes, make sure every candidate is represented.
    if multi:
        for d in docs:
            for _, c in [x for x in ranked if x[1].doc_id == d.doc_id][:2]:
                take(c)
    for score, c in ranked[: top_k * 2]:
        if score <= 0 or len(chosen) >= top_k + (len(docs) if multi else 1):
            break
        take(c)

    order = {id(c): i for i, c in enumerate(chunks)}
    chosen.sort(key=lambda c: order[id(c)])
    return Context(_merge(chosen, multi), "retrieved")


def format_context(docs: list[ResumeDoc], ctx: Context) -> str:
    """Render the context as tagged text for the prompt."""
    parts = ["<resumes>"]
    for d in docs:
        blocks = [b for b in ctx.blocks if b.doc_id == d.doc_id]
        if not blocks:
            continue
        parts.append(f'<resume id="{d.doc_id}" candidate="{d.display_name}" file="{d.filename}">')
        for b in blocks:
            parts.append(f"### [{b.label}]\n{b.text}\n")
        parts.append("</resume>")
    parts.append("</resumes>")
    return "\n".join(parts)
