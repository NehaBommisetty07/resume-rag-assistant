import json

from resume_assistant.agent import MAX_STEPS, TOOLS, ResumeAgent, run_agent
from resume_assistant.chat import cited_labels
from resume_assistant.llm import FakeLLM


def call(name, args, cid="c1"):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def test_agent_runs_tools_then_answers(sample_doc):
    sample_doc.doc_id = "R1"
    llm = FakeLLM([
        {"content": "", "tool_calls": [call("read_sections", {"candidate_id": "R1", "sections": ["Skills"]}),
                                       call("search_resumes", {"query": "Topcoder rating"}, "c2")]},
        "He knows MySQL [Computer Skills] and is rated 1496 [Extra Curricular Activities].",
    ])
    seen = []
    res = run_agent(llm, [sample_doc], "skills and rating?", on_step=seen.append)
    assert [s.tool for s in res.steps] == ["read_sections", "search_resumes"]
    assert seen == res.steps
    assert cited_labels(res.answer, res.context) == ["Computer Skills", "Extra Curricular Activities"]
    # Tool results were fed back with matching ids.
    second_call = llm.calls[1]
    tool_msgs = [m for m in second_call if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert "MySQL" in tool_msgs[0]["content"]


def test_system_prompt_lists_candidates(sample_doc, text_doc):
    sample_doc.doc_id, text_doc.doc_id = "R1", "R2"
    llm = FakeLLM(["ok"])
    run_agent(llm, [sample_doc, text_doc], "hi there, who is loaded?", job_description="Python role")
    system = llm.calls[0][0]["content"]
    assert "R1: Saurabh Gupta" in system and "R2: Priya Sharma" in system
    assert "job description has been pasted" in system


def test_agent_stops_after_max_steps(sample_doc):
    sample_doc.doc_id = "R1"
    loop = {"tool_calls": [call("list_candidates", {})]}
    llm = FakeLLM([loop] * MAX_STEPS + ["final"])
    res = run_agent(llm, [sample_doc], "q")
    assert res.answer == "final"
    assert len(res.steps) == MAX_STEPS


def test_tools_directly(sample_doc, text_doc):
    sample_doc.doc_id, text_doc.doc_id = "R1", "R2"
    agent = ResumeAgent([sample_doc, text_doc], job_description="Python, Kubernetes, Kafka and AWS")

    read = agent.read_sections("R2", ["experience"])
    assert read["blocks"][0]["label"] == "R2 · Experience"

    hits = agent.search_resumes("Kubernetes")
    assert hits["results"][0]["candidate"] == "Priya Sharma"

    score = agent.score_resume("R1")
    assert 0 <= score["score"] <= 100 and score["checks"]

    match = agent.match_job()
    assert match["ranking"][0]["name"] == "Priya Sharma"
    assert "Kafka" in match["ranking"][0]["missing"]

    cmp = agent.compare_skills(["MySQL", "Kubernetes"])["comparison"]
    by_name = {r["name"]: r["skills"] for r in cmp}
    assert by_name["Saurabh Gupta"]["MySQL"]["present"] is True
    assert by_name["Saurabh Gupta"]["Kubernetes"]["present"] is False
    assert by_name["Priya Sharma"]["Kubernetes"]["present"] is True

    # Every block a tool returned, including computed reports, is citable.
    assert "R2 · Experience" in agent.blocks
    assert score["label"] == "R1 · ATS Score" and score["label"] in agent.blocks
    assert match["label"] == "Job Match" and "Kafka" in agent.blocks["Job Match"].text


def test_tool_errors_are_returned_not_raised(sample_doc):
    sample_doc.doc_id = "R1"
    agent = ResumeAgent([sample_doc])
    assert "error" in agent.call("read_sections", '{"candidate_id": "R9"}')[1]
    assert "error" in agent.call("delete_everything", "{}")[1]
    assert "error" in agent.call("search_resumes", "not json")[1]
    assert "error" in agent.match_job()  # no job description pasted


def test_tool_schemas_are_valid():
    names = [t["function"]["name"] for t in TOOLS]
    assert len(names) == len(set(names))
    for t in TOOLS:
        assert t["type"] == "function"
        assert t["function"]["parameters"]["type"] == "object"
        assert hasattr(ResumeAgent, t["function"]["name"])
