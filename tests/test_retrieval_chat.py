from resume_assistant.chat import answer, cited_labels, is_small_talk, prepare
from resume_assistant.llm import FakeLLM, LLMError, parse_json
from resume_assistant.retrieval import build_context, chunk_docs, format_context, tokenize

import pytest


def test_small_resume_uses_full_context(sample_doc):
    ctx = build_context([sample_doc], "anything")
    assert ctx.mode == "full"
    # The v1 bug: only 5 of ~10 chunks reached the model. Now every section does.
    assert {b.heading for b in ctx.blocks} == {s.heading for s in sample_doc.sections}


@pytest.mark.parametrize("question,expected_section", [
    ("What is his Topcoder rating?", "Extra Curricular Activities"),
    ("What is the CGPA?", "Academic Details"),
    ("Which databases does he know?", "Computer Skills"),
    ("Tell me about the captcha project", "Other Projects"),
    ("Who are the references?", "References"),
])
def test_retrieval_mode_finds_right_section(sample_doc, question, expected_section):
    ctx = build_context([sample_doc], question, budget=2500)
    assert ctx.mode == "retrieved"
    assert expected_section in [b.heading for b in ctx.blocks]
    assert ctx.char_count() <= 2500


def test_retrieval_keeps_every_candidate(sample_doc, text_doc):
    sample_doc.doc_id, text_doc.doc_id = "R1", "R2"
    ctx = build_context([sample_doc, text_doc], "Who knows Kubernetes?", budget=3000)
    assert {b.doc_id for b in ctx.blocks} == {"R1", "R2"}
    assert any("Kubernetes" in b.text and b.doc_id == "R2" for b in ctx.blocks)


def test_chunks_respect_size(sample_doc):
    for c in chunk_docs([sample_doc]):
        assert len(c.text) <= 1400


def test_tokenize_keeps_tech_terms():
    assert {"c++", "c#", "node.js"} <= set(tokenize("C++, C# and Node.js."))


def test_prepare_builds_grounded_prompt(sample_doc):
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    p = prepare([sample_doc], "What skills?", history)
    system = p.messages[0]["content"]
    assert p.messages[0]["role"] == "system"
    assert "### [Computer Skills]" in system and "Topcoder" in system
    assert p.messages[1:] == [*history, {"role": "user", "content": "What skills?"}]
    # The question is sent unchanged (v1 appended keywords to it).
    assert p.messages[-1]["content"] == "What skills?"


def test_history_is_trimmed(sample_doc):
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(30)]
    p = prepare([sample_doc], "q", history)
    assert len(p.messages) == 1 + 8 + 1


def test_answer_and_citations(sample_doc):
    llm = FakeLLM(["He knows Java and Python [Computer Skills]. Rated 1496 [Extra Curricular Activities; Made Up]."])
    text, ctx = answer(llm, [sample_doc], "skills?")
    assert cited_labels(text, ctx) == ["Computer Skills", "Extra Curricular Activities"]
    assert len(llm.calls) == 1


def test_small_talk_skips_llm(sample_doc):
    llm = FakeLLM()
    assert is_small_talk("Hello!")
    text, _ = answer(llm, [sample_doc], "hi")
    assert "Ask me" in text and llm.calls == []


def test_format_context_multi(sample_doc, text_doc):
    sample_doc.doc_id, text_doc.doc_id = "R1", "R2"
    ctx = build_context([sample_doc, text_doc], "x")
    out = format_context([sample_doc, text_doc], ctx)
    assert '<resume id="R2" candidate="Priya Sharma"' in out
    assert "### [R1 · Computer Skills]" in out


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_filter_chat_models_prefers_and_drops_non_chat():
    from resume_assistant.llm import filter_chat_models, model_params

    ids = ["whisper-large-v3", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "meta-llama/llama-prompt-guard-2-22m",
           "openai/gpt-oss-120b", "canopylabs/orpheus-v1-english", "some/new-model"]
    out = filter_chat_models(ids, ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    # A retired preferred model is skipped, available preferred ones come first.
    assert out == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "some/new-model"]
    assert model_params("openai/gpt-oss-120b") == {"reasoning_effort": "low"}
    assert model_params("qwen/qwen3.8-27b") == {"reasoning_format": "hidden"}


def test_native_citation_brackets_are_normalised(sample_doc):
    llm = FakeLLM(["Rated 1496【Extra Curricular Activities】."])
    text, ctx = answer(llm, [sample_doc], "Topcoder rating?")
    assert text == "Rated 1496 [Extra Curricular Activities]."
    assert cited_labels(text, ctx) == ["Extra Curricular Activities"]


def test_groq_falls_back_when_rate_limited():
    import groq
    import httpx

    from resume_assistant.llm import GroqLLM

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    limited = groq.RateLimitError("rate limited", response=httpx.Response(429, request=req), body=None)

    class Msg:
        content, tool_calls = "fallback answer", None

    class Choice:
        message, finish_reason = Msg(), "stop"

    class Completions:
        def __init__(self):
            self.models = []

        def create(self, model, **kwargs):
            self.models.append(model)
            if model == "big":
                raise limited
            return type("R", (), {"choices": [Choice()]})()

    llm = GroqLLM("key", "big", fallbacks=("big", "small"))
    llm.client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
    assert llm.complete([{"role": "user", "content": "hi"}]) == "fallback answer"
    assert llm.client.chat.completions.models == ["big", "small"]
    assert llm.used_model == "small"
