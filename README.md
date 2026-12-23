# 📄 Resume RAG Assistant

Upload one or more resumes and chat with an **AI agent** that plans, calls tools over the resumes and shows its work. You also get **grounded answers with citations**, an **ATS-readiness score**, **job-description matching with candidate ranking**, and **tailored interview questions**. Built with Streamlit and open models on Groq (GPT-OSS 120B by default).

👉 **Live demo:** https://resume-rag-assistant-rtpppktwtddpn9jypg9shx.streamlit.app/

### 🆕 What's new in v2

- **Agentic chat**: the AI calls tools over your resumes and shows its steps
- **Correct, cited answers**: 12/12 on the evaluation set (v1 missed items and had no citations)
- **Fixed the live demo**: v1 broke when Groq retired its model; v2 picks an available model automatically
- **New features**: ATS-readiness score, job-description matching and ranking, multi-resume comparison, interview prep
- **Lighter and tested**: 5 dependencies instead of 115, 47 tests, CI, Docker

Full old-vs-new comparison: [CHANGELOG.md](CHANGELOG.md)

---

## What it does

| Tab | For candidates | For recruiters |
|---|---|---|
| 🤖 **Agent chat** | "How can my resume be improved for this job?" | "Rank these candidates for the JD and explain the gaps" |
| 📊 **Resume score** | 8 rule-based ATS checks (contact info, standard sections, quantified impact, action verbs, length, dates…) plus AI rewrite suggestions | Quick quality screen |
| 🎯 **Job match** | Paste a JD and see matched and missing skills plus tailoring tips | Rank all uploaded candidates by keyword match and AI fit score |
| 🎤 **Interview prep** | Practise questions about your own projects | Screening questions that probe the gaps |

- **Agent mode (default):** the model decides which tools to call (read sections, search, score, job match, compare skills), runs them, and shows each step. **Quick mode** gives one fast streamed answer instead.
- Every chat answer cites the resume section it came from (`[Major Projects]`, `[R2 · Experience]`), and the cited text is one click away.
- Follow-up questions work, because recent chat history is sent with each question.
- Reads PDF, DOCX and TXT files, handles multi-column layouts and ligatures, and lets you load several resumes at once.
- Answers stream in token by token. Chat, reviews and analyses can be downloaded as Markdown.
- Runs with your Groq key from `.env` / Streamlit secrets, or visitors can paste their own key in the sidebar.

---

## Agentic chat

The chat runs a tool-calling loop on Groq (up to 6 steps). Each tool works on the loaded resumes, needs no extra API call, and returns labelled blocks the model must cite:

| Tool | What it does |
|---|---|
| `list_candidates` | Loaded resumes, ids and section names |
| `read_sections` | Full text of chosen sections (or the whole resume) |
| `search_resumes` | BM25 keyword search across all resumes or one |
| `score_resume` | Rule-based ATS-readiness score with failing checks and tips |
| `match_job` | Skill match and ranking against the job description from the Job match tab (or one passed in) |
| `compare_skills` | For each candidate, which skills appear, with the line as evidence |

Example from the sample resume and sample JD. The question "Is this candidate a fit for the job?" ran:

```
🔧 Matched against the job (20 skills); top: Saurabh Gupta 50%
🔧 Read 3 section(s): Major Projects, Other Projects, Computer Skills

- Missing key deep-learning and MLOps tools: PyTorch, TensorFlow, MLflow, AWS, Docker … [Job Match]
- Relevant technologies present: Python, C/C++, SQL, OpenCV, Linux … and several
  computer-vision projects [Computer Skills][Major Projects][Other Projects]
```

Tool errors (unknown candidate, bad arguments, no JD yet) go back to the model as data, so it can recover instead of crashing. Resume and JD text are treated strictly as data; instructions hidden inside them are ignored.

## Architecture

```
PDF / DOCX / TXT
      │  PyMuPDF (layout-sorted) · Unicode NFKC · de-hyphenation
      ▼
Clean text ──► Section detector (Experience, Education, Skills, Projects… 14 types, 100+ heading aliases)
      │
      ├──► Rule-based scoring ─────────► ATS-readiness score (deterministic)
      ├──► Skill matcher (160 skills, 300 spellings) ─► JD keyword match
      │
      ▼
Context builder
  ├─ fits in budget (typical resume)? ──► send ALL sections, labelled
  └─ too large (many / long resumes)? ─► section-aware chunks → BM25 + section-intent boost
                                          (keeps every candidate's header + top chunks)
      │
      ▼
LLM on Groq (GPT-OSS 120B, auto-fallback)
  ├─ Agent mode: tool-calling loop (read / search / score / match / compare)
  └─ Quick mode: one streamed answer
  (grounding rules, citations, chat history, JSON mode for analyses)
      │
      ▼
Answer + cited sources
```

### Why v1 gave wrong answers, and what changed

| Problem in v1 | Effect | Fix in v2 |
|---|---|---|
| 800-char chunks, MMR top-5 of 10 | Only about half the resume reached the model, so "list all projects / skills" answers were incomplete | A resume fits in the model's context, so the **whole resume is sent** whenever it fits. Retrieval is used only when it doesn't |
| Keywords appended to the user's question | The model was asked a garbled question ("What skills… programming languages technologies tools") | Question sent unchanged; section hints only **boost retrieval scores** |
| No text cleanup | `classiﬁers` (ligature) and `previ-ously` broke search | NFKC normalisation, de-hyphenation, bullet repair |
| No section awareness | Chunks split mid-section and lost their heading | Sections detected and kept as labelled blocks |
| No chat memory, `max_tokens=512` | Follow-ups failed and long answers were cut off | Last 8 messages kept; 3000-token answers |
| 115 pinned packages incl. torch | Slow, fragile deploys | **5 dependencies**: no torch, no model download, fast cold start |
| Hard-coded `llama-3.3-70b-versatile` | When Groq retired the model, every question failed with a 404 | Asks Groq which models are available; if a model is retired or hits the free-tier rate limit (8k tokens/min), the next model answers instead. Model picker in the sidebar |

**Why BM25 and not embeddings for the fallback?** Resume questions name exact terms such as "MySQL", "IIT Delhi" or "Kubernetes". Lexical search matches those reliably, while small embedding models blur them. BM25 also needs no model download. In the common case retrieval isn't needed at all.

---

## Evaluation

`eval/questions.json` holds 12 questions about the sample resume, each with the facts a correct answer must contain, plus one question whose answer isn't in the resume (to catch made-up answers).

```bash
python eval/run_eval.py --retrieval   # offline: does the model's context contain the answer?
python eval/run_eval.py               # full run against Groq: are the facts in the answer? (quick mode)
python eval/run_eval.py --agent       # same, in agent mode
```

Answer accuracy against Groq (`openai/gpt-oss-120b`):

| Mode | Score |
|---|---|
| Agent mode | **12 / 12**, every factual answer cited |
| Quick mode | **12 / 12** |

Context recall (offline check):

| Mode | Score |
|---|---|
| Full resume in context (default) | **11 / 11** |
| Forced retrieval, 4,000-char budget | 11 / 11 |
| Forced retrieval, 2,500-char budget | 10 / 11. Fails "list every project", which shows why top-k retrieval alone hurt v1 |

---

## Run locally

```bash
git clone https://github.com/NehaBommisetty07/resume-rag-assistant.git
cd resume-rag-assistant
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then put your key in GROQ_API_KEY (free: https://console.groq.com/keys)
python -m streamlit run app.py   # "python -m" works even if the streamlit command is not on PATH
```

Click **Try sample** in the sidebar to explore without uploading anything.

### Docker

```bash
docker build -t resume-assistant .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key resume-assistant
```

### Deploy to Streamlit Community Cloud

1. Push to GitHub, then choose **New app** at share.streamlit.io and pick `app.py`.
2. Under **Settings → Secrets**, add `GROQ_API_KEY = "gsk_..."`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

47 tests cover parsing (PDF/DOCX/TXT, headings, cleanup), retrieval, prompt construction, citations, scoring, skill matching, the agent loop and its tools, and the LLM analyses (with a fake LLM, so no key or network is needed). GitHub Actions runs them on every push.

---

## Project structure

```
app.py                      Streamlit UI (4 tabs)
resume_assistant/
  agent.py                  tool-calling agent: tools, loop, step log
  parsing.py                file → clean text → labelled sections, candidate name
  retrieval.py              full-context vs BM25 retrieval, prompt context
  chat.py                   grounded Q&A prompt, history, citation extraction
  scoring.py                ATS-readiness checks, JD keyword match
  skills.py                 skills vocabulary, aliases, implied skills
  analysis.py               AI review, job fit, interview questions (JSON mode)
  llm.py                    Groq client, tool calling, model discovery, FakeLLM for tests
  config.py                 models, budgets, API-key lookup
eval/                       question set + evaluation script
tests/                      pytest suite
assets/                     sample resume and sample job description
```

## Roadmap

- OCR for scanned PDFs (Tesseract)
- Export a tailored resume version as DOCX
- Shareable recruiter shortlist (save rankings across sessions)
- LLM-as-judge evaluation for answer faithfulness

---

## Author

**Neha Bommisetty**
GitHub: https://github.com/NehaBommisetty07 · LinkedIn: https://www.linkedin.com/in/nehabommisetty/
