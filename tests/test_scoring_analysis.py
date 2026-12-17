import json

import pytest

from resume_assistant.analysis import interview_questions, job_fit, review_resume, to_markdown
from resume_assistant.llm import FakeLLM
from resume_assistant.scoring import keyword_match, score_resume
from resume_assistant.skills import find_skills


@pytest.mark.parametrize("text,expected,unexpected", [
    ("Java, C/C++, Python", {"Java", "C++", "Python"}, {"JavaScript"}),
    ("Node.js, .NET and C#", {"Node.js", ".NET", "C#"}, {"JavaScript"}),
    ("Go-to-market plan for the rest of the year in Spring 2011", set(), {"Go", "REST APIs", "Spring Boot"}),
    ("APIs in Golang with RESTful design", {"Go", "REST APIs"}, set()),
])
def test_find_skills(text, expected, unexpected):
    found = set(find_skills(text))
    assert expected <= found
    assert not (unexpected & found)


def test_implied_skills():
    assert "SQL" in find_skills("MySQL", expand=True)
    assert "SQL" not in find_skills("MySQL")


def test_score_is_deterministic_and_bounded(sample_doc, text_doc):
    a, b = score_resume(sample_doc), score_resume(sample_doc)
    assert a.score == b.score and 0 <= a.score <= 100
    strong = score_resume(text_doc)
    # The short modern resume has metrics, verbs and full contact info.
    names = {c.name: c for c in strong.checks}
    assert names["Contact details"].points == 15
    assert names["Quantified impact"].status == "good"
    assert names["Strong action verbs"].status == "good"


def test_keyword_match(text_doc):
    jd = "Senior backend engineer: 5+ years with Python, SQL, Kubernetes, Kafka and AWS."
    km = keyword_match(text_doc, jd)
    assert set(km.matched) == {"Python", "SQL", "Kubernetes", "AWS"}
    assert km.missing == ["Kafka"]
    assert km.score == 80
    assert km.years_required == 5


def test_keyword_match_without_skills(text_doc):
    km = keyword_match(text_doc, "We want a kind and curious person.")
    assert km.score == 0 and km.required == []


def test_job_fit_clamps_score(text_doc):
    reply = json.dumps({"fit_score": 140, "verdict": "Strong fit", "summary": "s", "strengths": [],
                        "gaps": [], "tailoring_tips": [], "screening_questions": []})
    llm = FakeLLM([reply])
    data = job_fit(llm, text_doc, "Python job", keyword_match(text_doc, "Python job"))
    assert data["fit_score"] == 100
    prompt = llm.calls[0][1]["content"]
    assert "<job_description>" in prompt and "Priya Sharma" in prompt


def test_review_and_interview_use_json(text_doc):
    llm = FakeLLM(['{"headline": "Solid", "strengths": ["a"], "improvements": [], "rewrites": [], "missing_keywords": []}',
                   '{"questions": [{"question": "Why FastAPI?", "category": "Technical", "based_on": "x", "good_answer": "y"}]}'])
    review = review_resume(llm, text_doc, score_resume(text_doc), "Backend Engineer")
    assert review["headline"] == "Solid"
    qs = interview_questions(llm, text_doc, n=1)
    assert qs["questions"][0]["question"] == "Why FastAPI?"
    md = to_markdown("Q", qs)
    assert "Why FastAPI?" in md
