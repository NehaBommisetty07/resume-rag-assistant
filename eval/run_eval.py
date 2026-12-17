"""Evaluate answer quality on the sample resume.

Two modes:
  python eval/run_eval.py --retrieval   # no API key needed: does the context
                                        # given to the model contain the answer?
  python eval/run_eval.py               # full run with Groq: are the expected
                                        # facts in the answer, and is it cited?
  python eval/run_eval.py --agent       # same, for agent (tool-calling) mode

Each question lists facts that must appear (case-insensitive). The "not found"
question checks that the model admits the resume doesn't say, instead of
inventing an answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from resume_assistant.agent import run_agent  # noqa: E402
from resume_assistant.chat import answer, cited_labels, normalize_citations  # noqa: E402
from resume_assistant.config import DEFAULT_MODEL, get_api_key  # noqa: E402
from resume_assistant.parsing import parse_resume  # noqa: E402
from resume_assistant.retrieval import build_context  # noqa: E402

NOT_FOUND = re.compile(r"(doesn't|does not|no|not) (mention|list|include|contain|find|appear|state)|no (aws )?certification|not mentioned|isn't mentioned|is not mentioned", re.I)


_DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def norm(text: str) -> str:
    """Lower-case and unify dash / space variants so "Photo\u2011realistic" matches."""
    return re.sub(r"\s+", " ", _DASHES.sub("-", text.replace("\u00a0", " "))).lower()


def load():
    pdf = ROOT / "assets" / "sample_resume.pdf"
    doc = parse_resume(pdf.read_bytes(), pdf.name)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    return doc, questions


def retrieval_eval(budget: int) -> None:
    doc, questions = load()
    rows, hits = [], 0
    for item in questions:
        if item.get("expect_not_found"):
            continue
        ctx = build_context([doc], item["q"], budget=budget)
        text = "\n".join(b.text for b in ctx.blocks).lower()
        found = [e for e in item["expect"] if e.lower() in text]
        ok = len(found) == len(item["expect"])
        hits += ok
        rows.append((ok, f"{len(found)}/{len(item['expect'])}", ctx.mode, item["q"]))
    print(f"\nContext recall at budget={budget} chars")
    for ok, frac, mode, q in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {frac:>5}  {mode:9}  {q}")
    print(f"Score: {hits}/{len(rows)}")


def answer_eval(model: str, agent: bool = False) -> int:
    from resume_assistant.llm import GroqLLM

    key = get_api_key()
    if not key:
        print("GROQ_API_KEY not set. Use --retrieval for the offline check.")
        return 2
    llm = GroqLLM(key, model)
    doc, questions = load()
    passed = 0
    print(f"\nAnswer accuracy with {model} ({'agent' if agent else 'quick'} mode)")
    for item in questions:
        if agent:
            doc.doc_id = "R1"
            res = run_agent(llm, [doc], item["q"])
            text, ctx = normalize_citations(res.answer), res.context
        else:
            text, ctx = answer(llm, [doc], item["q"])
        if item.get("expect_not_found"):
            ok = bool(NOT_FOUND.search(text))
            detail = "admits not found" if ok else "may have invented an answer"
        else:
            missing = [e for e in item["expect"] if norm(e) not in norm(text)]
            ok = not missing
            detail = "all facts present" if ok else f"missing: {', '.join(missing)}\n        answer: {text[:300]!r}"
        cites = cited_labels(text, ctx)
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {item['q']}\n        {detail}; cites: {', '.join(cites) or 'none'}")
        time.sleep(1.5)  # stay under free-tier rate limits
    print(f"\nScore: {passed}/{len(questions)}")
    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true", help="offline context-recall check")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--agent", action="store_true", help="evaluate agent (tool-calling) mode")
    args = ap.parse_args()
    if args.retrieval:
        for budget in (24000, 4000, 2500):
            retrieval_eval(budget)
    else:
        sys.exit(answer_eval(args.model, agent=args.agent))
