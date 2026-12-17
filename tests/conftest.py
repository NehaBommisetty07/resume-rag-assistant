import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from resume_assistant.parsing import parse_resume  # noqa: E402

SAMPLE = ROOT / "assets" / "sample_resume.pdf"


@pytest.fixture(scope="session")
def sample_doc():
    return parse_resume(SAMPLE.read_bytes(), SAMPLE.name)


TEXT_RESUME = """Priya Sharma
priya.sharma@example.com | +1 415 555 0134 | linkedin.com/in/priyasharma | github.com/priyas

SUMMARY
Backend engineer with 4 years of experience building data-heavy APIs.

EXPERIENCE
Software Engineer, Acme Corp | Jan 2021 - Present
• Built a FastAPI service handling 2M requests/day on AWS with Docker and Kubernetes
• Reduced PostgreSQL query latency by 45% by redesigning indexes
• Led a team of 3 engineers to migrate billing to microservices

EDUCATION
B.S. Computer Science, State University | 2016 - 2020 | GPA 3.8

SKILLS
Python, Go (Golang), SQL, PostgreSQL, Redis, Docker, Kubernetes, AWS, Git, Linux
"""


@pytest.fixture()
def text_doc():
    return parse_resume(TEXT_RESUME.encode(), "priya_resume.txt")
