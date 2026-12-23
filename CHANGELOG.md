# Changelog

## v2.0.0: agentic resume assistant

v1 was a single-resume Q&A demo. v2 turns it into a working tool for candidates and recruiters, and fixes the reasons v1 broke or gave wrong answers.

### Why v1 stopped working

Groq retired `llama-3.3-70b-versatile`. v1 had that model hard-coded, so every question failed with `Error code: 404 … model_not_found`. v2 asks Groq which models are available, defaults to `openai/gpt-oss-120b`, and switches to the next model automatically if one is retired or rate-limited.

### Side by side

| Area | v1 | v2 |
|---|---|---|
| **Chat** | One answer per question, no tools | **Agent mode** (default): the AI plans, calls 6 tools (read sections, search, ATS score, job match, compare skills, list candidates) and shows each step. **Quick mode** for one fast streamed answer |
| **Answer accuracy** | Only ~5 of ~10 chunks reached the model, so "list all" questions missed items | Whole resume sent when it fits (almost always); BM25 retrieval only for very large uploads. **12/12** on the eval in both modes |
| **Your question** | Keywords appended to it before the model saw it | Sent exactly as typed |
| **Citations** | None | Every fact cites its section, e.g. `[Major Projects]`; cited text is one click away |
| **Follow-up questions** | Not supported (history not sent to the model) | Last 8 messages sent with each question |
| **Answer length** | Cut off at 512 tokens | Up to 3,000 tokens |
| **Resumes** | 1 PDF at a time, "Process Resume" button | Several PDF / DOCX / TXT files, processed on upload |
| **PDF reading** | Plain text; ligatures (`ﬁ`) and broken hyphenation left in | Layout-aware extraction, text cleanup, 14 section types detected |
| **Resume score** | None | Rule-based ATS-readiness score (8 checks with tips) + AI review with bullet rewrites |
| **Job matching** | None | Paste a job description: matched / missing skills, keyword score, AI fit verdict, candidate ranking |
| **Interview prep** | None | Questions based on the candidate's own projects, optionally tailored to the job |
| **Model** | Hard-coded Llama 3.3 70B (now retired) | Auto-discovered; GPT-OSS 120B default; automatic fallback; picker in the sidebar |
| **API key** | Only from `.env` / secrets | Same, or visitors can paste their own key |
| **Errors** | Raw API errors shown to users | Plain messages ("rate limit reached, wait a minute") |
| **Downloads** | None | Chat, review, job-fit analysis and interview questions as Markdown |
| **Dependencies** | 115 pinned packages incl. torch, sentence-transformers, LangChain, FAISS | 5: streamlit, groq, pymupdf, python-docx, python-dotenv |
| **Code** | 2 files (`app.py`, `rag_utils.py`) | `resume_assistant/` package with 9 modules |
| **Tests** | None | 47 pytest tests, no API key needed |
| **Evaluation** | None | `eval/run_eval.py`: 12 questions incl. a "not in resume" trap |
| **Deployment** | Streamlit Cloud only | Streamlit Cloud, Docker, GitHub Actions CI |

### Removed

- `rag_utils.py` (replaced by the `resume_assistant/` package)
- LangChain, FAISS, Hugging Face embeddings and torch: not needed once the whole resume fits in the model's context
