"""Resume RAG Assistant: Streamlit UI."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import streamlit as st

from resume_assistant import __version__
from resume_assistant.agent import run_agent
from resume_assistant.analysis import interview_questions, job_fit, review_resume, to_markdown
from resume_assistant.chat import (
    cited_labels, is_small_talk, normalize_citations, prepare, small_talk_reply, stream_answer,
)
from resume_assistant.config import DEFAULT_MODEL, MODELS, get_api_key
from resume_assistant.llm import GroqLLM, LLMError, list_chat_models
from resume_assistant.parsing import ResumeDoc, ResumeParseError, parse_resume
from resume_assistant.scoring import keyword_match, score_resume
from resume_assistant.skills import group_by_category

ROOT = Path(__file__).parent
SAMPLE_RESUME = ROOT / "assets" / "sample_resume.pdf"
SAMPLE_JD = (ROOT / "assets" / "sample_job_description.txt").read_text(encoding="utf-8")

st.set_page_config(page_title="Resume RAG Assistant", page_icon="📄", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; max-width: 1150px;}
.badge {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
        font-size:0.82rem; border:1px solid transparent;}
.badge.ok   {background:#e7f6ec; color:#1b6b34; border-color:#bfe5cb;}
.badge.miss {background:#fdecec; color:#9b1c1c; border-color:#f5c2c2;}
.badge.neu  {background:#eef1f6; color:#334155; border-color:#d9dee8;}
.small-muted {color:#6b7280; font-size:0.85rem;}
.feature {border:1px solid #e5e7eb; border-radius:12px; padding:1rem 1.1rem; height:100%;}
.feature h4 {margin:0 0 .35rem 0;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- state & helpers

def init_state() -> None:
    defaults = {
        "docs": {},  # sha -> ResumeDoc, in load order
        "messages": [],
        "uploader_key": 0,
        "reviews": {},
        "fits": {},
        "interviews": {},
        "jd": "",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


@st.cache_data(show_spinner=False, max_entries=50)
def parse_cached(data: bytes, filename: str, source: str) -> ResumeDoc:
    return parse_resume(data, filename, source)


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str, model: str, fallbacks: tuple[str, ...] = ()) -> GroqLLM:
    return GroqLLM(api_key, model, fallbacks)


@st.cache_data(show_spinner=False, ttl=3600)
def available_models(api_key: str) -> list[str]:
    """Models this key can use right now, preferred first (falls back to the static list)."""
    preferred = [DEFAULT_MODEL, *[m for m in MODELS if m != DEFAULT_MODEL]]
    return list_chat_models(api_key, preferred) or preferred


def badges(items: list[str], kind: str = "neu") -> str:
    return "".join(f'<span class="badge {kind}">{html.escape(i)}</span>' for i in items)


def docs_list() -> list[ResumeDoc]:
    docs = list(st.session_state.docs.values())
    for i, d in enumerate(docs, start=1):
        d.doc_id = f"R{i}"
    return docs


def add_doc(data: bytes, filename: str, source: str) -> str | None:
    """Parse and register a resume. Returns its hash, or None if it failed."""
    try:
        doc = parse_cached(data, filename, source)
    except ResumeParseError as exc:
        st.sidebar.error(f"**{filename}**: {exc}")
        return None
    if doc.sha not in st.session_state.docs:
        st.session_state.docs[doc.sha] = doc
        st.session_state.messages = []  # context changed; start a fresh chat
    return doc.sha


def sync_uploads(files) -> None:
    current = {sha for f in files or [] if (sha := add_doc(f.getvalue(), f.name, "upload"))}
    # Drop uploaded resumes that were removed from the uploader.
    for sha in [s for s, d in st.session_state.docs.items() if d.source == "upload" and s not in current]:
        del st.session_state.docs[sha]
        st.session_state.messages = []


def pick_doc(docs: list[ResumeDoc], key: str) -> ResumeDoc:
    if len(docs) == 1:
        return docs[0]
    return st.selectbox(
        "Resume", docs, key=key, format_func=lambda d: f"{d.doc_id} · {d.display_name}"
    )


def need_llm(llm) -> bool:
    if llm is None:
        st.info("🔑 Add a Groq API key in the sidebar to use AI features. Free keys: console.groq.com/keys")
        return True
    return False


init_state()

# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("### 📄 Resume Assistant")
    files = st.file_uploader(
        "Upload resumes (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        help="Upload one resume to chat with it, or several to compare and rank candidates.",
    )
    sync_uploads(files)

    c1, c2 = st.columns(2)
    if c1.button("Try sample", use_container_width=True, help="Load a sample resume"):
        add_doc(SAMPLE_RESUME.read_bytes(), SAMPLE_RESUME.name, "sample")
    if c2.button("Clear all", use_container_width=True):
        st.session_state.docs = {}
        st.session_state.messages = []
        st.session_state.uploader_key += 1
        st.rerun()

    docs = docs_list()
    if docs:
        st.markdown("**Loaded resumes**")
        for d in docs:
            st.markdown(
                f"`{d.doc_id}` **{html.escape(d.display_name)}**  \n"
                f"<span class='small-muted'>{html.escape(d.filename)} · {d.pages} page(s) · "
                f"{len(d.sections)} sections</span>",
                unsafe_allow_html=True,
            )

    st.divider()
    configured_key = get_api_key()
    with st.expander("⚙️ Model & API key", expanded=not configured_key):
        if configured_key:
            st.caption("✅ Using the Groq key from secrets / environment.")
            api_key = configured_key
        else:
            api_key = st.text_input(
                "Groq API key", type="password", placeholder="gsk_...",
                help="Get a free key at https://console.groq.com/keys. It is kept only in this browser session.",
            )
        options = available_models(api_key) if api_key else list(MODELS)
        model = st.selectbox("Model", options, format_func=lambda m: MODELS.get(m, m))
    llm = get_llm(api_key, model, tuple(options)) if api_key else None

    if st.session_state.messages and st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"v{__version__} · Groq · Streamlit")

# ---------------------------------------------------------------- landing

st.title("📄 Resume RAG Assistant")

if not docs:
    st.markdown(
        "Upload one or more resumes and get **grounded answers with citations**, an "
        "**ATS-readiness score**, **job-description matching** and **interview prep**."
    )
    features = [
        ("💬 Chat", "Ask anything. Every answer cites the resume section it came from."),
        ("📊 Resume score", "Rule-based ATS checks plus AI rewrite suggestions."),
        ("🎯 Job match", "Paste a JD to see matched / missing skills and rank candidates."),
        ("🎤 Interview prep", "Questions tailored to the candidate's actual projects."),
    ]
    for row in (features[:2], features[2:]):
        for col, (title, body) in zip(st.columns(2), row):
            col.markdown(f"<div class='feature'><h4>{title}</h4>{body}</div>", unsafe_allow_html=True)
    st.write("")
    if st.button("▶ Try it with a sample resume", type="primary"):
        add_doc(SAMPLE_RESUME.read_bytes(), SAMPLE_RESUME.name, "sample")
        st.rerun()
    st.caption("Or upload your own resume from the sidebar. Files are processed in memory and not stored.")
    st.stop()

multi = len(docs) > 1
tab_chat, tab_score, tab_match, tab_prep = st.tabs(
    ["💬 Chat", "📊 Resume score", "🎯 Job match", "🎤 Interview prep"]
)

# ---------------------------------------------------------------- chat

MODE_NOTE = {"full": "full resume was read", "retrieved": "most relevant sections were retrieved",
             "agent": "sections the agent looked up"}


def render_sources(sources: list[dict], mode: str) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)}) · {MODE_NOTE.get(mode, '')}"):
        for s in sources:
            where = f"page {s['page']}" if s["page"] else "computed by a tool"
            st.markdown(f"**[{html.escape(s['label'])}]** <span class='small-muted'>{where}</span>",
                        unsafe_allow_html=True)
            st.text(s["text"][:1500])


def render_steps(steps: list[str]) -> None:
    if steps:
        with st.expander(f"🧠 Agent steps ({len(steps)})"):
            for i, s in enumerate(steps, start=1):
                st.markdown(f"{i}. {html.escape(s)}")


def sources_for(reply: str, ctx) -> list[dict]:
    blocks = ctx.labels
    return [{"label": lb, "text": blocks[lb].text, "page": blocks[lb].page} for lb in cited_labels(reply, ctx)]


with tab_chat:
    head = st.columns([3, 2])
    agent_mode = head[1].toggle(
        "🤖 Agent mode", value=True, key="agent_mode",
        help="On: the AI plans, calls tools (read sections, search, score, job match, compare skills) and "
             "shows its steps. Off: one fast answer with the full resume in context.",
    )
    if multi:
        head[0].caption(f"Chatting across {len(docs)} resumes: " + ", ".join(d.display_name for d in docs))
    else:
        head[0].caption("Agent mode: the AI uses tools and shows its work." if agent_mode
                        else "Quick mode: a single fast answer.")

    # Messages go in this container so the input box always stays below them.
    convo = st.container()
    with convo:
        for m in st.session_state.messages:
            with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
                if m["role"] == "assistant":
                    render_steps(m.get("steps", []))
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    render_sources(m.get("sources", []), m.get("mode", "full"))
                    if m.get("note"):
                        st.caption(m["note"])

        suggestion = None
        if not st.session_state.messages:
            st.markdown("**Try asking**")
            prompts = (
                ["Rank the candidates for the job in the Job match tab", "Who has the most research experience?",
                 "Compare their Python, SQL and machine learning skills", "Summarise each candidate in two lines"]
                if multi else
                ["Summarise this candidate in 3 bullets", "List every project with the tech used",
                 "How can this resume be improved?", "Is this candidate a fit for the job in the Job match tab?"]
            )
            cols = st.columns(2)
            for i, p in enumerate(prompts):
                if cols[i % 2].button(p, key=f"sugg_{i}", use_container_width=True, disabled=llm is None):
                    suggestion = p

    typed = st.chat_input(
        "Ask about the resume…" if llm else "Add a Groq API key in the sidebar to chat",
        disabled=llm is None,
    )
    question = suggestion or typed

    if question:
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": question})
        with convo:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="🤖"):
                steps: list[str] = []
                try:
                    if is_small_talk(question):
                        reply, sources, mode = small_talk_reply(question), [], "none"
                        st.markdown(reply)
                    elif agent_mode:
                        with st.status("Thinking…", expanded=True) as status:
                            def show(step):
                                steps.append(step.summary)
                                st.write(f"🔧 {step.summary}")
                            result = run_agent(llm, docs, question, history,
                                               job_description=st.session_state.jd, on_step=show)
                            status.update(label=f"Done · {len(steps)} tool call(s)", state="complete",
                                          expanded=False)
                        reply = normalize_citations(result.answer)
                        st.markdown(reply)
                        sources, mode = sources_for(reply, result.context), "agent"
                    else:
                        prepared = prepare(docs, question, history)
                        reply = normalize_citations(st.write_stream(stream_answer(llm, prepared)))
                        sources, mode = sources_for(reply, prepared.context), prepared.context.mode
                except LLMError as exc:
                    st.error(str(exc))
                    st.session_state.messages.pop()
                    st.stop()
        used = getattr(llm, "used_model", model)
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources, "mode": mode, "steps": steps,
             "note": f"⚡ Answered by {MODELS.get(used, used)}: {MODELS.get(model, model)} hit its rate limit."
                     if mode != "none" and used != model else ""}
        )
        st.rerun()

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"**{'You' if m['role'] == 'user' else 'Assistant'}:** {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            "⬇ Download chat", transcript, file_name=f"resume-chat-{datetime.now():%Y%m%d-%H%M}.md",
            mime="text/markdown",
        )

# ---------------------------------------------------------------- resume score

STATUS_ICON = {"good": "✅", "warn": "⚠️", "bad": "❌"}

with tab_score:
    doc = pick_doc(docs, "score_doc")
    report = score_resume(doc)

    left, right = st.columns([1, 2])
    with left:
        st.metric("ATS-readiness score", f"{report.score}/100")
        st.markdown(f"**{report.grade}**")
        st.progress(report.score / 100)
        s = report.stats
        st.caption(f"{s['words']} words · {s['pages']} page(s) · {s['sections']} sections · "
                   f"{len(report.skills)} recognised skills")
        st.caption("Rule-based checks: the same resume always gets the same score.")
    with right:
        for c in report.checks:
            with st.container(border=True):
                a, b = st.columns([4, 1])
                a.markdown(f"{STATUS_ICON[c.status]} **{c.name}**  \n<span class='small-muted'>{html.escape(c.detail)}</span>",
                           unsafe_allow_html=True)
                b.markdown(f"**{c.points:g}** / {c.max_points:g}")
                if c.tip:
                    st.caption(f"💡 {c.tip}")

    st.subheader("Skills found")
    for cat, items in group_by_category(report.skills).items():
        st.markdown(f"<span class='small-muted'>{cat}</span><br>{badges(items)}", unsafe_allow_html=True)

    with st.expander("Detected sections"):
        for sec in doc.sections:
            st.markdown(f"- **{sec.heading}** → `{sec.canonical}` (page {sec.page}, {len(sec.text.split())} words)")

    st.subheader("🤖 AI review")
    role = st.text_input("Target role (optional)", placeholder="e.g. Machine Learning Engineer", key="review_role")
    if not need_llm(llm):
        rkey = f"{doc.sha}|{role.strip().lower()}|{model}"
        if st.button("Get AI feedback", type="primary"):
            with st.spinner("Reviewing the resume…"):
                try:
                    st.session_state.reviews[rkey] = review_resume(llm, doc, report, role.strip())
                except LLMError as exc:
                    st.error(str(exc))
        review = st.session_state.reviews.get(rkey)
        if review:
            st.success(review.get("headline", ""))
            a, b = st.columns(2)
            with a:
                st.markdown("**Strengths**")
                for x in review.get("strengths", []):
                    st.markdown(f"- {x}")
            with b:
                st.markdown("**Improve**")
                for x in review.get("improvements", []):
                    st.markdown(f"- **{x.get('issue', '')}** → {x.get('fix', '')}")
            if review.get("rewrites"):
                st.markdown("**Bullet rewrites**")
                for x in review["rewrites"]:
                    with st.container(border=True):
                        st.markdown(f"<span class='small-muted'>Before</span><br>{html.escape(x.get('before', ''))}",
                                    unsafe_allow_html=True)
                        st.markdown(f"<span class='small-muted'>After</span><br><b>{html.escape(x.get('after', ''))}</b>",
                                    unsafe_allow_html=True)
            if review.get("missing_keywords"):
                st.markdown("**Keywords to consider**  \n" + badges(review["missing_keywords"], "miss"),
                            unsafe_allow_html=True)
            st.download_button("⬇ Download review", to_markdown(f"Resume review: {doc.display_name}", review),
                               file_name="resume-review.md", mime="text/markdown")

# ---------------------------------------------------------------- job match

def use_sample_jd() -> None:
    st.session_state.jd = SAMPLE_JD


with tab_match:
    top = st.columns([5, 1])
    top[0].markdown("Paste a job description to check skill coverage" + (" and rank candidates." if multi else "."))
    top[1].button("Use sample JD", use_container_width=True, on_click=use_sample_jd)
    jd = st.text_area("Job description", key="jd", height=200, placeholder="Paste the full job description here…")

    if jd.strip():
        matches = {d.sha: keyword_match(d, jd) for d in docs}
        first = next(iter(matches.values()))
        if not first.required:
            st.warning("No recognisable skills found in this job description, so the keyword score can't be computed. "
                       "The AI analysis below still works.")
        else:
            years = f" · asks for {first.years_required}+ years" if first.years_required else ""
            st.caption(f"{len(first.required)} skills detected in the job description{years}.")

        jd_key = str(hash(jd.strip()))
        if multi:
            rows = []
            for d in docs:
                km = matches[d.sha]
                fit = st.session_state.fits.get(f"{d.sha}|{jd_key}|{model}")
                rows.append({
                    "Candidate": f"{d.doc_id} · {d.display_name}",
                    "Keyword match %": km.score,
                    "AI fit score": fit["fit_score"] if fit else None,
                    "Matched": len(km.matched),
                    "Missing": ", ".join(km.missing[:6]) + ("…" if len(km.missing) > 6 else ""),
                })
            rows.sort(key=lambda r: (r["AI fit score"] or -1, r["Keyword match %"]), reverse=True)
            st.subheader("🏆 Candidate ranking")
            st.dataframe(
                rows, hide_index=True, use_container_width=True,
                column_config={
                    "Keyword match %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
                    "AI fit score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                },
            )

        if not need_llm(llm):
            label = "Run AI fit analysis" + (" for all candidates" if multi else "")
            if st.button(label, type="primary"):
                bar = st.progress(0.0, "Analysing…")
                for i, d in enumerate(docs, start=1):
                    try:
                        st.session_state.fits[f"{d.sha}|{jd_key}|{model}"] = job_fit(llm, d, jd, matches[d.sha])
                    except LLMError as exc:
                        st.error(f"{d.display_name}: {exc}")
                        break
                    bar.progress(i / len(docs), f"Analysed {i}/{len(docs)}")
                bar.empty()

        for d in docs:
            km = matches[d.sha]
            fit = st.session_state.fits.get(f"{d.sha}|{jd_key}|{model}")
            with st.expander(f"{d.doc_id} · {d.display_name} · keyword match {km.score}%"
                             + (f" · AI fit {fit['fit_score']}" if fit else ""), expanded=not multi):
                a, b = st.columns(2)
                a.markdown(f"**Matched ({len(km.matched)})**<br>{badges(km.matched, 'ok') or '—'}", unsafe_allow_html=True)
                b.markdown(f"**Missing ({len(km.missing)})**<br>{badges(km.missing, 'miss') or '—'}", unsafe_allow_html=True)
                if fit:
                    st.divider()
                    st.markdown(f"### {fit.get('verdict', '')} · {fit['fit_score']}/100")
                    st.write(fit.get("summary", ""))
                    a, b = st.columns(2)
                    with a:
                        st.markdown("**Evidence of fit**")
                        for x in fit.get("strengths", []):
                            st.markdown(f"- **{x.get('requirement', '')}**: {x.get('evidence', '')}")
                    with b:
                        st.markdown("**Gaps**")
                        for x in fit.get("gaps", []):
                            st.markdown(f"- **{x.get('requirement', '')}**: {x.get('note', '')}")
                    if fit.get("tailoring_tips"):
                        st.markdown("**Tailor the resume**")
                        for x in fit["tailoring_tips"]:
                            st.markdown(f"- {x}")
                    if fit.get("screening_questions"):
                        st.markdown("**Screening questions**")
                        for x in fit["screening_questions"]:
                            st.markdown(f"- {x}")
                    st.download_button("⬇ Download analysis", to_markdown(f"Job fit: {d.display_name}", fit),
                                       file_name=f"job-fit-{d.doc_id}.md", mime="text/markdown",
                                       key=f"dl_fit_{d.sha}")
    else:
        st.info("Paste a job description above, or click **Use sample JD**.")

# ---------------------------------------------------------------- interview prep

with tab_prep:
    doc = pick_doc(docs, "prep_doc")
    a, b = st.columns([3, 1])
    has_jd = bool(st.session_state.jd.strip())
    use_jd = a.checkbox("Tailor to the job description from the Job match tab", value=has_jd, disabled=not has_jd)
    n = b.slider("Questions", 4, 12, 8)
    if not need_llm(llm):
        jd_used = st.session_state.jd if use_jd and has_jd else ""
        pkey = f"{doc.sha}|{hash(jd_used)}|{n}|{model}"
        if st.button("Generate interview questions", type="primary"):
            with st.spinner("Writing questions…"):
                try:
                    st.session_state.interviews[pkey] = interview_questions(llm, doc, jd_used, n)
                except LLMError as exc:
                    st.error(str(exc))
        data = st.session_state.interviews.get(pkey)
        if data:
            for i, q in enumerate(data.get("questions", []), start=1):
                with st.expander(f"{i}. {q.get('question', '')}"):
                    st.markdown(f"**Category:** {q.get('category', '')}")
                    st.markdown(f"**Based on:** {q.get('based_on', '')}")
                    st.markdown(f"**A strong answer covers:** {q.get('good_answer', '')}")
            st.download_button("⬇ Download questions", to_markdown(f"Interview questions: {doc.display_name}", data),
                               file_name="interview-questions.md", mime="text/markdown")
