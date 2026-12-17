"""A small skills vocabulary and a matcher that understands aliases.

Matching is deterministic on purpose: the job-match keyword score must be
explainable ("these 7 of 10 required skills appear in the resume"), and the
same input must always give the same number.
"""

from __future__ import annotations

import re
from functools import lru_cache

# canonical name -> extra spellings. The canonical name itself is always matched.
# An alias starting with "=" is matched case-sensitively (for short words that
# are also ordinary English, such as "Go" or "Spark").
SKILLS: dict[str, dict[str, list[str]]] = {
    "Languages": {
        "Python": [], "Java": [], "JavaScript": ["js", "ecmascript"],
        "TypeScript": [], "C++": ["cpp", "c/c++"], "C#": ["c sharp", "csharp"],
        "Go": ["golang"], "Rust": [], "Kotlin": [], "Swift": [],
        "Scala": [], "Ruby": [], "PHP": [], "Perl": [], "MATLAB": [],
        "R": ["=R programming", "=R,", "=R/"], "SQL": [], "Bash": ["shell scripting", "bash scripting"],
        "PowerShell": [], "Dart": [], "Haskell": [], "Prolog": [], "SML": [],
        "VHDL": [], "Verilog": [], "Assembly": ["assembly language", "mips32"],
        "HTML": ["html5"], "CSS": ["css3"], "Solidity": [],
    },
    "Data & ML": {
        "Machine Learning": ["ml"], "Deep Learning": [], "NLP": ["natural language processing"],
        "Computer Vision": [], "Generative AI": ["genai", "gen ai"], "LLMs": ["llm", "large language models", "large language model"],
        "RAG": ["retrieval augmented generation", "retrieval-augmented generation"],
        "Prompt Engineering": [], "LangChain": [], "LlamaIndex": [],
        "Hugging Face": ["huggingface"], "PyTorch": [], "TensorFlow": [],
        "Keras": [], "scikit-learn": ["sklearn", "scikit learn"], "XGBoost": [],
        "LightGBM": [], "pandas": [], "NumPy": [], "SciPy": [], "OpenCV": [],
        "Matplotlib": [], "Seaborn": [], "Plotly": [], "Statistics": ["statistical analysis", "statistical methods"],
        "A/B Testing": ["ab testing", "a/b tests", "experimentation"],
        "Data Analysis": ["data analytics"], "Data Visualization": ["data viz"],
        "Feature Engineering": [], "Time Series": ["forecasting"],
        "Recommender Systems": ["recommendation systems"], "Reinforcement Learning": [],
        "SVM": ["support vector machines", "support vector machine"],
        "MLOps": [], "MLflow": [], "Vector Databases": ["vector database", "vector db", "faiss", "pinecone", "chromadb", "weaviate", "qdrant"],
        "Embeddings": [], "Fine-tuning": ["fine tuning", "finetuning", "lora"],
    },
    "Data Engineering & BI": {
        "Spark": ["pyspark", "apache spark", "=Spark"], "Hadoop": [], "Kafka": ["apache kafka"],
        "Airflow": ["apache airflow"], "dbt": ["=dbt"], "ETL": ["elt", "data pipelines", "data pipeline"],
        "Snowflake": [], "BigQuery": [], "Redshift": [], "Databricks": [],
        "Data Warehousing": ["data warehouse"], "Power BI": ["powerbi"], "Tableau": [],
        "Looker": [], "Excel": ["ms excel", "microsoft excel", "advanced excel"], "DAX": [],
    },
    "Databases": {
        "MySQL": [], "PostgreSQL": ["postgres"], "SQLite": [], "Oracle": [],
        "SQL Server": ["mssql", "ms sql"], "MongoDB": ["mongo"], "Redis": [],
        "Cassandra": [], "DynamoDB": [], "Elasticsearch": ["elastic search", "opensearch"],
        "Neo4j": [], "Firebase": ["firestore"],
    },
    "Web & Backend": {
        "React": ["react.js", "reactjs"], "Next.js": ["nextjs"], "Angular": [],
        "Vue": ["vue.js", "vuejs"], "Node.js": ["nodejs"], "Express": ["express.js", "expressjs"],
        "Django": [], "Flask": [], "FastAPI": [], "Spring Boot": ["spring framework", "spring mvc"],
        ".NET": ["asp.net", "dotnet"], "REST APIs": ["restful", "rest api", "rest apis", "restful apis"],
        "GraphQL": [], "gRPC": [], "Microservices": ["microservice"], "Streamlit": [],
        "Tailwind CSS": ["tailwind"], "Redux": [], "jQuery": [], "Drupal": [],
        "WebSockets": ["websocket"],
    },
    "Cloud & DevOps": {
        "AWS": ["amazon web services", "ec2", "aws lambda", "sagemaker"],
        "Azure": ["microsoft azure"], "GCP": ["google cloud", "google cloud platform"],
        "Docker": [], "Kubernetes": ["k8s"], "Terraform": [], "CI/CD": ["ci cd", "continuous integration", "github actions", "jenkins", "gitlab ci"],
        "Linux": ["unix"], "Git": ["github", "gitlab", "version control"],
        "Ansible": [], "Nginx": [], "Serverless": [], "Monitoring": ["prometheus", "grafana", "datadog"],
        "LDAP": [], "Kerberos": [],
    },
    "Mobile": {"Android": [], "iOS": [], "Flutter": [], "React Native": []},
    "Practices & Tools": {
        "Agile": ["scrum", "kanban"], "Jira": [], "Unit Testing": ["pytest", "junit", "unit tests", "tdd"],
        "System Design": [], "Data Structures": [], "Algorithms": [],
        "Object-Oriented Programming": ["oop", "object oriented"], "LaTeX": ["latex"],
        "Figma": [], "Distributed Systems": [], "Parallel Programming": ["parallel computing", "mpi", "cuda"],
        "Networking": ["computer networks", "tcp/ip"], "Operating Systems": [],
        "Security": ["cybersecurity", "cyber security", "information security"],
        "Optimization": ["numerical optimization"], "Xilinx": [], "Doxygen": [],
    },
    "Business & Soft skills": {
        "Communication": ["communication skills", "written and verbal communication", "verbal communication"], "Leadership": ["team lead", "led a team"],
        "Stakeholder Management": ["stakeholders"], "Project Management": [],
        "Product Management": [], "Mentoring": ["mentor", "mentored"],
        "Problem Solving": ["problem-solving"], "Research": [],
        "Teamwork": ["team player", "cross-functional teams", "cross functional teams"],
    },
}

SKILL_CATEGORY = {skill: cat for cat, group in SKILLS.items() for skill in group}

# Words that are also ordinary English or too short; matched only via aliases.
_CANONICAL_NOT_MATCHED = {"R", "Go", "Communication"}


def _pattern(term: str) -> re.Pattern[str]:
    case_sensitive = term.startswith("=")
    term = term.lstrip("=")
    body = re.escape(term).replace(r"\ ", r"[\s\-]+")
    # Boundaries that work for "C++", "C#", ".NET" and "Node.js".
    pat = rf"(?<![A-Za-z0-9+#.]){body}(?![A-Za-z0-9+#]|\.[A-Za-z])"
    return re.compile(pat, 0 if case_sensitive else re.IGNORECASE)


@lru_cache(maxsize=1)
def _compiled() -> list[tuple[str, re.Pattern[str]]]:
    out = []
    for group in SKILLS.values():
        for canonical, aliases in group.items():
            terms = list(aliases)
            if canonical not in _CANONICAL_NOT_MATCHED:
                terms.insert(0, canonical)
            for term in terms:
                out.append((canonical, _pattern(term)))
    return out


# Knowing the left-hand skill demonstrates the right-hand one.
IMPLIES = {
    "MySQL": ["SQL"], "PostgreSQL": ["SQL"], "SQLite": ["SQL"], "SQL Server": ["SQL"],
    "Oracle": ["SQL"], "Snowflake": ["SQL"], "BigQuery": ["SQL"],
    "Django": ["Python"], "Flask": ["Python"], "FastAPI": ["Python"], "pandas": ["Python"],
    "Next.js": ["React"], "React Native": ["React"], "Express": ["Node.js"],
    "PyTorch": ["Deep Learning"], "TensorFlow": ["Deep Learning"], "Keras": ["Deep Learning"],
    "Kubernetes": ["Docker"],
}


def find_skills(text: str, expand: bool = False) -> list[str]:
    """Return canonical skills mentioned in text, in vocabulary order.

    With expand=True, also add skills implied by the ones found (MySQL -> SQL).
    """
    found: dict[str, None] = {}
    for canonical, pattern in _compiled():
        if canonical not in found and pattern.search(text):
            found[canonical] = None
    if expand:
        for skill in list(found):
            for implied in IMPLIES.get(skill, []):
                found.setdefault(implied, None)
    return list(found)


def group_by_category(skills: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for s in skills:
        grouped.setdefault(SKILL_CATEGORY.get(s, "Other"), []).append(s)
    return grouped
