"""Note AI: a NotebookLM-style research notebook built on Streamlit + Groq (openai/gpt-oss-20b)."""

import hashlib
import html
import io
import json
import re
import uuid
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import groq
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:  # the app still runs; only YouTube sources are disabled
    YouTubeTranscriptApi = None

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
APP_NAME = "Note AI"
MODEL = "openai/gpt-oss-20b"
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_SOURCE_CHARS = 500_000
MAX_SOURCES = 50
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
KIND_ICON = {"pdf": "📕", "docx": "📘", "txt": "📄", "url": "🌐",
             "youtube": "▶️", "text": "📝", "notes": "🗒️"}

st.set_page_config(page_title=APP_NAME, page_icon="📓", layout="wide")

# Theme-adaptive styling: accents only, so it reads well in light and dark Streamlit themes.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,500;7..72,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --pine:#2F6B5E; --pine-soft:rgba(47,107,94,.12); --rule:rgba(127,127,127,.28); --mark:#F2C14E; }
html, body, .stMarkdown, p, li, label, input, textarea, button { font-family:'IBM Plex Sans', system-ui, sans-serif; }
h1, h2, h3 { font-family:'Literata', Georgia, serif !important; letter-spacing:-0.01em; }
.block-container { padding-top:1.6rem; max-width:1280px; }
.nai-head { display:flex; align-items:baseline; gap:1rem; flex-wrap:wrap; border-bottom:2px solid var(--pine); padding-bottom:.5rem; margin-bottom:.8rem; }
.nai-head h1 { margin:0; padding:0; font-size:2.3rem; }
.nai-head p { margin:0; opacity:.7; }
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding:.45rem 1rem; border-radius:8px 8px 0 0; font-weight:500; }
.stTabs [aria-selected="true"] { background:var(--pine-soft); }
.nai-source { border:1px solid var(--rule); border-left:4px solid var(--pine); border-radius:6px; padding:.6rem .8rem; margin:.4rem 0; }
.nai-scene { border:1px solid var(--rule); border-radius:8px; padding:.8rem .9rem; margin-bottom:.8rem; font-size:.92rem; }
.nai-scene-top { display:flex; align-items:baseline; gap:.6rem; border-bottom:1px solid var(--rule); padding-bottom:.4rem; margin-bottom:.5rem; }
.nai-scene-top .n { font-family:'Literata', serif; font-size:1.7rem; color:var(--pine); line-height:1; }
.nai-scene-top .dur { margin-left:auto; opacity:.7; }
.nai-scene p { margin:.35rem 0; }
.nai-scene .meta { opacity:.75; font-size:.85rem; }
.stButton > button { border-radius:6px; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
def init_state():
    defaults = {
        "sources": [], "messages": [], "guide": None, "studio": {}, "notes": [],
        "video": None, "pending_q": None, "uploader_key": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


init_state()


# ----------------------------------------------------------------------------
# Groq client and LLM helpers
# ----------------------------------------------------------------------------
def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_client(key: str) -> Groq:
    return Groq(api_key=key)


def llm(messages, max_tokens, temperature=0.4, json_mode=False, stream=False):
    key = get_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit secrets.")
    kwargs = dict(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        stream=stream,
        extra_body={"reasoning_effort": st.session_state.get("effort", "low")},
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return get_client(key).chat.completions.create(**kwargs)


def stream_text(resp):
    for chunk in resp:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def parse_json(raw: str):
    raw = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        raise ValueError("The model did not return valid JSON. Try again.")


def llm_json(system, user, max_tokens):
    resp = llm([{"role": "system", "content": system}, {"role": "user", "content": user}],
               max_tokens, temperature=0.3, json_mode=True)
    return parse_json(resp.choices[0].message.content)


def llm_text(system, user, max_tokens):
    resp = llm([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)
    return (resp.choices[0].message.content or "").strip()


def friendly_error(e: Exception) -> str:
    if isinstance(e, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in your Streamlit secrets."
    if isinstance(e, groq.RateLimitError):
        return "Groq rate limit reached. Wait about a minute, or lower the context budget in the sidebar."
    if isinstance(e, groq.APIStatusError) and e.status_code == 413:
        return "Request too large for your Groq plan. Lower the context budget or response length in the sidebar."
    if isinstance(e, groq.APIConnectionError):
        return "Could not reach Groq. Check your connection and try again."
    if isinstance(e, groq.APIStatusError):
        return f"Groq returned an error ({e.status_code}). Try again; if it repeats, lower the context budget."
    return f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------
def clean_text(t: str) -> str:
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def chunk_text(text: str, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # prefer to break on a paragraph or sentence boundary
            cut = text.rfind("\n", start + size // 2, end)
            if cut == -1:
                cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def read_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"[Page {i}]\n{txt}")
    if not pages:
        raise ValueError("No selectable text found. This PDF is probably scanned images; run OCR on it first.")
    return "\n\n".join(pages)


def read_docx(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def read_txt(data: bytes) -> str:
    for enc in ("utf-8", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="ignore")


def read_url(url: str):
    r = requests.get(url, headers=HTTP_HEADERS, timeout=20)
    r.raise_for_status()
    if "pdf" in r.headers.get("content-type", "").lower():
        return url, read_pdf(r.content)
    soup = BeautifulSoup(r.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = main.get_text("\n", strip=True)
    if len(text) < 200:
        raise ValueError("The page returned too little readable text. It may need JavaScript or block bots.")
    return title or url, text


def youtube_id(url: str):
    url = url.strip()
    if re.fullmatch(r"[\w-]{11}", url):
        return url
    u = urlparse(url if "://" in url else "https://" + url)
    host = u.netloc.lower().replace("www.", "").replace("m.", "")
    if host == "youtu.be":
        return u.path.lstrip("/").split("/")[0] or None
    if host.endswith("youtube.com"):
        if u.path == "/watch":
            return parse_qs(u.query).get("v", [None])[0]
        m = re.match(r"^/(shorts|embed|live|v)/([\w-]{11})", u.path)
        if m:
            return m.group(2)
    return None


def read_youtube(url: str):
    if YouTubeTranscriptApi is None:
        raise RuntimeError("youtube-transcript-api is not installed.")
    vid = youtube_id(url)
    if not vid:
        raise ValueError("Could not find a video ID in that link.")
    api = YouTubeTranscriptApi()
    try:
        try:
            fetched = api.fetch(vid, languages=["en", "en-US", "en-GB"])
        except Exception:
            fetched = next(iter(api.list(vid))).fetch()  # any available language
        text = " ".join(s.text for s in fetched)
    except Exception as e:
        raise RuntimeError(
            f"No transcript could be fetched ({type(e).__name__}). The video may have captions turned off, "
            "or YouTube is blocking this server's IP, which is common on cloud hosts."
        ) from e
    title = f"YouTube {vid}"
    try:
        meta = requests.get("https://www.youtube.com/oembed",
                            params={"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"},
                            timeout=10).json()
        title = meta.get("title") or title
    except Exception:
        pass
    return title, text


def add_source(name, kind, text, origin=""):
    if len(st.session_state.sources) >= MAX_SOURCES:
        raise ValueError(f"A notebook holds up to {MAX_SOURCES} sources. Remove one first.")
    text = clean_text(text)
    if len(text) < 30:
        raise ValueError("The source has no usable text.")
    truncated = len(text) > MAX_SOURCE_CHARS
    text = text[:MAX_SOURCE_CHARS]
    digest = hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()
    if any(s["hash"] == digest for s in st.session_state.sources):
        raise ValueError("This source is already in the notebook.")
    st.session_state.sources.append({
        "id": uuid.uuid4().hex[:8], "name": (name or "Untitled")[:140], "kind": kind,
        "origin": origin, "text": text, "chunks": chunk_text(text), "enabled": True,
        "hash": digest, "words": len(text.split()), "truncated": truncated,
        "added": datetime.now().strftime("%d %b %H:%M"), "summary": None,
    })


# ----------------------------------------------------------------------------
# Retrieval (TF-IDF, no embedding API needed)
# ----------------------------------------------------------------------------
def active_sources():
    return [s for s in st.session_state.sources if s["enabled"]]


def corpus(sources=None):
    items = []
    for s in sources if sources is not None else active_sources():
        for i, c in enumerate(s["chunks"]):
            items.append({"source": s["name"], "sid": s["id"], "idx": i, "text": c})
    return items


@st.cache_resource(max_entries=16, show_spinner=False)
def build_index(signature, _texts):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return vec, vec.fit_transform(_texts)


def trim_to_budget(chunks, budget_chars):
    out, used = [], 0
    for c in chunks:
        if used + len(c["text"]) > budget_chars and out:
            break
        out.append(c)
        used += len(c["text"])
    return out


def spread(budget_chars, sources=None):
    """Evenly sample chunks across sources, for whole-notebook tasks like summaries."""
    srcs = sources if sources is not None else active_sources()
    if not srcs:
        return []
    per_source = max(1, (budget_chars // len(srcs)) // CHUNK_CHARS)
    picked = []
    for s in srcs:
        n = len(s["chunks"])
        step = max(1, n // per_source)
        for i in list(range(0, n, step))[:per_source]:
            picked.append({"source": s["name"], "sid": s["id"], "idx": i, "text": s["chunks"][i]})
    return trim_to_budget(picked, budget_chars)


def retrieve(query, budget_chars, k=14):
    items = corpus()
    if not items:
        return []
    signature = tuple((s["id"], len(s["chunks"])) for s in active_sources())
    try:
        vec, mat = build_index(signature, [i["text"] for i in items])
        scores = cosine_similarity(vec.transform([query]), mat).ravel()
    except ValueError:  # empty vocabulary, e.g. query of only stop words
        return spread(budget_chars)
    order = scores.argsort()[::-1]
    if scores[order[0]] < 0.03:  # vague question like "summarize": use a broad sample instead
        return spread(budget_chars)
    return trim_to_budget([items[j] for j in order[:k] if scores[j] > 0], budget_chars)


def format_context(chunks):
    return "\n\n".join(f"[{n}] (Source: {c['source']})\n{c['text']}" for n, c in enumerate(chunks, 1))


GROUNDING = (
    "You are Note AI, a research assistant. Use ONLY the numbered source excerpts provided. "
    "Cite factual claims with the excerpt number in square brackets, like [2] or [1][4]. "
    "If the excerpts do not contain the answer, say plainly that the sources don't cover it; you may then add "
    "brief general knowledge only under a heading 'Outside your sources'. Never invent quotes, figures or "
    "citations. Write clear Markdown."
)


def normalize_cites(text):
    return (text or "").replace("【", "[").replace("】", "]")


def highlight_cites(text):
    return re.sub(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", r":orange-background[\1]", normalize_cites(text))


def cited_chunks(text, chunks):
    nums = sorted({int(n) for n in re.findall(r"\d+", " ".join(re.findall(r"\[([\d,\s–-]+)\]", normalize_cites(text))))})
    return [(n, chunks[n - 1]) for n in nums if 0 < n <= len(chunks)]


# ----------------------------------------------------------------------------
# Notes
# ----------------------------------------------------------------------------
def add_note(title, body):
    st.session_state.notes.append({"id": uuid.uuid4().hex[:8], "title": title[:80], "body": body,
                                   "time": datetime.now().strftime("%d %b %H:%M")})


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 📓 {APP_NAME}")
    if get_api_key():
        st.success(f"Connected to Groq: `{MODEL}`")
    else:
        st.error("Add `GROQ_API_KEY` to your Streamlit secrets to enable AI features.")
    st.session_state.effort = st.selectbox(
        "Reasoning effort", ["low", "medium", "high"], index=0,
        help="Higher is more careful but slower, and uses more tokens.")
    budget = st.slider("Context budget (characters)", 4000, 80000, 14000, 2000,
                       help="How much source text is sent per request. Lower it if you hit Groq rate limits.")
    max_tok = st.slider("Response length (tokens)", 512, 8192, 2048, 256)

    srcs = st.session_state.sources
    st.caption(f"{len(active_sources())} of {len(srcs)} sources active, "
               f"{sum(s['words'] for s in active_sources()):,} words")

    st.divider()
    export = json.dumps({
        "app": APP_NAME, "version": 1,
        "sources": [{k: s[k] for k in ("name", "kind", "origin", "text", "enabled")} for s in srcs],
        "notes": st.session_state.notes,
    }, ensure_ascii=False)
    st.download_button("Export notebook", export, "note-ai-notebook.json", "application/json",
                       disabled=not srcs)
    imported = st.file_uploader("Import notebook", type=["json"], key="import_nb")
    if imported and st.button("Load notebook"):
        try:
            data = json.loads(imported.getvalue())
            loaded = 0
            for s in data.get("sources", []):
                try:
                    add_source(s["name"], s.get("kind", "text"), s["text"], s.get("origin", ""))
                    st.session_state.sources[-1]["enabled"] = s.get("enabled", True)
                    loaded += 1
                except ValueError:
                    pass
            st.session_state.notes.extend(data.get("notes", []))
            st.toast(f"Loaded {loaded} sources")
            st.rerun()
        except Exception as e:
            st.error(f"Could not read that file: {e}")
    if st.button("Reset notebook", type="secondary"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ----------------------------------------------------------------------------
# Header and tabs
# ----------------------------------------------------------------------------
st.markdown(
    f'<div class="nai-head"><h1>{APP_NAME}</h1>'
    "<p>Ask, summarize and storyboard from your own sources.</p></div>",
    unsafe_allow_html=True,
)
tab_chat, tab_studio, tab_sources, tab_video = st.tabs(
    ["💬 Chat & Guide", "🎛️ Studio", "📚 Sources", "🎬 Video Overview"])
has_sources = bool(active_sources())
NO_SOURCES = "Add a source in the **Sources** tab (or switch one on) to get started."

# ============================== 1. CHAT & GUIDE ==============================
with tab_chat:
    guide_col, chat_col = st.columns([1, 2], gap="large")

    with guide_col:
        st.subheader("Notebook guide")
        if st.button("Generate guide", type="primary", disabled=not has_sources):
            with st.spinner("Reading your sources…"):
                try:
                    st.session_state.guide = llm_json(
                        GROUNDING + " Respond with a single JSON object only.",
                        "Excerpts:\n" + format_context(spread(budget)) +
                        '\n\nReturn {"summary": "150-word overview of all sources", '
                        '"topics": ["6-10 key topics"], "questions": ["5 insightful questions a reader should ask"]}',
                        max_tok)
                except Exception as e:
                    st.error(friendly_error(e))
        g = st.session_state.guide
        if g:
            st.markdown(g.get("summary", ""))
            if g.get("topics"):
                st.markdown("**Key topics:** " + ", ".join(map(str, g["topics"])))
            st.markdown("**Suggested questions**")
            for i, q in enumerate(g.get("questions", [])):
                if st.button(str(q), key=f"sq_{i}"):
                    st.session_state.pending_q = str(q)
                    st.rerun()
        elif not has_sources:
            st.info(NO_SOURCES)
        else:
            st.caption("Get a summary, key topics and starter questions for the active sources.")

    with chat_col:
        top = st.columns([3, 1])
        top[0].subheader("Chat")
        if top[1].button("Clear chat", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()
        box = st.container(height=540)
        with box:
            if not st.session_state.messages:
                st.caption("Answers cite the exact passages they come from. Highlighted numbers match the citations list.")
            for i, m in enumerate(st.session_state.messages):
                with st.chat_message(m["role"], avatar="📓" if m["role"] == "assistant" else None):
                    if m["role"] == "assistant":
                        st.markdown(highlight_cites(m["content"]))
                        used = cited_chunks(m["content"], m.get("cites", []))
                        c1, c2 = st.columns([3, 1])
                        if used:
                            with c1.expander(f"Citations ({len(used)})"):
                                for n, ch in used:
                                    st.markdown(f"**[{n}] {ch['source']}**")
                                    st.caption(ch["text"][:800] + ("…" if len(ch["text"]) > 800 else ""))
                        if c2.button("Save to notes", key=f"save_{i}"):
                            q = st.session_state.messages[i - 1]["content"] if i else "Chat answer"
                            add_note(q, m["content"])
                            st.toast("Saved to notes")
                    else:
                        st.markdown(m["content"])

        prompt = st.chat_input("Ask about your sources…", disabled=not has_sources)
        if not prompt and st.session_state.pending_q:
            prompt = st.session_state.pending_q
        st.session_state.pending_q = None

        if prompt:
            history = [{"role": m["role"], "content": m["content"][:1500]} for m in st.session_state.messages[-6:]]
            st.session_state.messages.append({"role": "user", "content": prompt})
            done = False
            with box:
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant", avatar="📓"):
                    try:
                        chunks = retrieve(prompt, budget)
                        msgs = ([{"role": "system", "content": GROUNDING + "\n\nSource excerpts:\n" + format_context(chunks)}]
                                + history + [{"role": "user", "content": prompt}])
                        answer = st.write_stream(stream_text(llm(msgs, max_tok, stream=True)))
                        answer = answer if isinstance(answer, str) else "".join(map(str, answer))
                        if not answer.strip():
                            answer = "_No answer came back. Raise the response length in the sidebar and try again._"
                        st.session_state.messages.append({"role": "assistant", "content": answer, "cites": chunks})
                        done = True
                    except Exception as e:
                        st.session_state.messages.pop()
                        st.error(friendly_error(e))
            if done:
                st.rerun()

# ================================= 2. STUDIO =================================
STUDIO_DOCS = {
    "Briefing doc": ("📄", "Write a briefing document: executive summary, key themes with supporting evidence, "
                          "important facts and figures, notable short quotes, and open questions."),
    "Study guide": ("🎓", "Write a study guide: learning objectives, a glossary of key terms, an 8-question "
                         "short-answer quiz with an answer key, and 3 essay questions."),
    "FAQ": ("❓", "Write 10 frequently asked questions about the sources with concise, cited answers."),
    "Timeline": ("🗓️", "Build a chronological timeline as a Markdown table (Date | Event | Significance), then a "
                      "list of key people or entities with one line each. If there are no dates, give a logical sequence and say so."),
    "Audio overview script": ("🎙️", "Write a lively ~6-minute two-host podcast 'deep dive' script between HOST A "
                                   "(curious) and HOST B (expert). Natural back-and-forth, an intro hook, 3-4 segments, "
                                   "and a takeaway close. Format each line as **HOST A:** text."),
}


def save_output(name, kind, data):
    st.session_state.studio.pop(name, None)  # re-insert so the newest output is listed first
    st.session_state.studio[name] = {"kind": kind, "data": data, "time": datetime.now().strftime("%H%M%S")}


def output_markdown(name, o):
    d = o["data"]
    if o["kind"] == "md":
        return d
    if o["kind"] == "quiz":
        return "\n\n".join(f"**{i}. {q.get('q', '')}**\n" + "\n".join(f"- {opt}" for opt in q.get("options", []))
                           + f"\n\n_Answer:_ {q['options'][q['answer']] if valid_q(q) else '?'}. {q.get('explanation', '')}"
                           for i, q in enumerate(d.get("questions", []), 1))
    if o["kind"] == "cards":
        return "\n\n".join(f"**Q:** {c.get('front', '')}\n\n**A:** {c.get('back', '')}" for c in d.get("cards", []))
    if o["kind"] == "mindmap":
        def walk(node, depth=0):
            node = node if isinstance(node, dict) else {"label": str(node)}
            lines = ["  " * depth + "- " + str(node.get("label", ""))]
            for c in node.get("children", []):
                lines += walk(c, depth + 1)
            return lines
        return "\n".join(walk({"label": d.get("root", "Sources"), "children": d.get("children", [])}))
    return str(d)


def valid_q(q):
    return isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q.get("options", []))


def mindmap_dot(tree):
    lines = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fillcolor="#E3EFEA", color="#2F6B5E", fontname="Helvetica", fontsize=11];',
             'edge [color="#7FA39A"];']
    counter = [0]

    def walk(node, parent=None, depth=0):
        node = node if isinstance(node, dict) else {"label": str(node)}
        counter[0] += 1
        nid = f"n{counter[0]}"
        label = str(node.get("label", ""))[:60].replace('"', "'")
        attrs = f'label="{label}"'
        if depth == 0:
            attrs += ', fillcolor="#2F6B5E", fontcolor="white", fontsize=14'
        lines.append(f"{nid} [{attrs}];")
        if parent:
            lines.append(f"{parent} -> {nid};")
        for child in node.get("children", [])[:12]:
            walk(child, nid, depth + 1)

    walk({"label": tree.get("root", "Sources"), "children": tree.get("children", [])})
    lines.append("}")
    return "\n".join(lines)


with tab_studio:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Create")
        if not has_sources:
            st.info(NO_SOURCES)
        cols = st.columns(2)
        clicked = None
        for i, (name, (icon, _)) in enumerate(STUDIO_DOCS.items()):
            if cols[i % 2].button(f"{icon} {name}", key=f"st_{name}", disabled=not has_sources):
                clicked = name
        special = None
        for i, (label, key) in enumerate([("🧠 Mind map", "Mind map"), ("✅ Quiz", "Quiz"), ("🃏 Flashcards", "Flashcards")]):
            if cols[(i + 1) % 2].button(label, key=f"sp_{key}", disabled=not has_sources):
                special = key
        custom = st.text_area("Or describe what to create", placeholder="e.g. A one-page lesson plan for grade 10",
                              height=80)
        if st.button("Create custom output", disabled=not (has_sources and custom.strip())):
            clicked = "Custom: " + custom.strip()[:40]

        if clicked or special:
            context = format_context(spread(budget))
            with st.spinner("Creating…"):
                try:
                    if clicked:
                        task = STUDIO_DOCS[clicked][1] if clicked in STUDIO_DOCS else custom.strip()
                        save_output(clicked, "md", normalize_cites(llm_text(
                            GROUNDING, f"Excerpts:\n{context}\n\nTask: {task}", max_tok)))
                    elif special == "Mind map":
                        save_output("Mind map", "mindmap", llm_json(
                            GROUNDING + " Respond with a single JSON object only.",
                            f"Excerpts:\n{context}\n\nBuild a mind map of the sources. Return "
                            '{"root": "central theme", "children": [{"label": "branch", "children": [{"label": "leaf"}]}]} '
                            "with 4-7 branches, 2-5 leaves each, labels under 6 words.", max_tok))
                    elif special == "Quiz":
                        save_output("Quiz", "quiz", llm_json(
                            GROUNDING + " Respond with a single JSON object only.",
                            f"Excerpts:\n{context}\n\nWrite a 10-question multiple-choice quiz. Return "
                            '{"questions": [{"q": "question", "options": ["A", "B", "C", "D"], '
                            '"answer": 0, "explanation": "why, with citation"}]} where answer is the 0-based index.', max_tok))
                    else:
                        save_output("Flashcards", "cards", llm_json(
                            GROUNDING + " Respond with a single JSON object only.",
                            f"Excerpts:\n{context}\n\nWrite 15 flashcards. Return "
                            '{"cards": [{"front": "term or question", "back": "concise answer"}]}', max_tok))
                except Exception as e:
                    st.error(friendly_error(e))

        st.divider()
        st.subheader(f"Notes ({len(st.session_state.notes)})")
        with st.form("add_note", clear_on_submit=True):
            nt = st.text_input("Title")
            nb = st.text_area("Note", height=90)
            if st.form_submit_button("Add note") and nb.strip():
                add_note(nt or "Note", nb)
                st.rerun()
        for n in list(st.session_state.notes):
            with st.expander(f"🗒️ {n['title']}"):
                st.markdown(highlight_cites(n["body"]))
                if st.button("Delete note", key=f"dn_{n['id']}"):
                    st.session_state.notes = [x for x in st.session_state.notes if x["id"] != n["id"]]
                    st.rerun()
        if st.session_state.notes and st.button("Turn notes into a source"):
            try:
                add_source(f"My notes ({datetime.now():%d %b %H:%M})", "notes",
                           "\n\n".join(f"# {n['title']}\n{n['body']}" for n in st.session_state.notes))
                st.toast("Notes added as a source")
                st.rerun()
            except ValueError as e:
                st.warning(str(e))

    with right:
        st.subheader("Outputs")
        outs = st.session_state.studio
        if not outs:
            st.caption("Outputs you create appear here, ready to read, save to notes, or download.")
        else:
            choice = st.selectbox("Showing", list(reversed(list(outs.keys()))), label_visibility="collapsed")
            o = outs[choice]
            if o["kind"] == "md":
                st.markdown(highlight_cites(o["data"]))
            elif o["kind"] == "mindmap":
                st.graphviz_chart(mindmap_dot(o["data"]))
            elif o["kind"] == "cards":
                for i, c in enumerate(o["data"].get("cards", []), 1):
                    with st.expander(f"{i}. {c.get('front', '')}"):
                        st.markdown(c.get("back", ""))
            elif o["kind"] == "quiz":
                qs = [q for q in o["data"].get("questions", []) if valid_q(q)]
                checked = st.session_state.get(f"qc_{o['time']}", False)
                score = 0
                for i, q in enumerate(qs):
                    pick = st.radio(f"**{i + 1}. {q['q']}**", q["options"], index=None, key=f"qz_{o['time']}_{i}")
                    if checked:
                        right_opt = q["options"][q["answer"]]
                        if pick == right_opt:
                            score += 1
                            st.success(f"Correct. {q.get('explanation', '')}")
                        else:
                            st.error(f"Answer: {right_opt}. {q.get('explanation', '')}")
                if st.button("Check answers", key=f"qcb_{o['time']}"):
                    st.session_state[f"qc_{o['time']}"] = True
                    st.rerun()
                if checked:
                    st.metric("Score", f"{score} / {len(qs)}")
            md = output_markdown(choice, o)
            fname = re.sub(r"[^\w-]+", "_", choice).lower() + ".md"
            d1, d2 = st.columns(2)
            d1.download_button("Download .md", md, fname, "text/markdown")
            if d2.button("Save to notes", key=f"son_{o['time']}"):
                add_note(choice, md)
                st.toast("Saved to notes")

# ================================= 3. SOURCES ================================
with tab_sources:
    add_col, list_col = st.columns([1, 1], gap="large")
    with add_col:
        st.subheader("Add sources")
        t_files, t_web, t_yt, t_paste = st.tabs(["Files", "Websites", "YouTube", "Paste text"])

        with t_files:
            files = st.file_uploader("PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"],
                                     accept_multiple_files=True, key=f"up_{st.session_state.uploader_key}")
            if st.button("Add files", type="primary", disabled=not files):
                for f in files:
                    try:
                        data, ext = f.getvalue(), f.name.rsplit(".", 1)[-1].lower()
                        text = read_pdf(data) if ext == "pdf" else read_docx(data) if ext == "docx" else read_txt(data)
                        add_source(f.name, ext if ext in KIND_ICON else "txt", text, f.name)
                        st.toast(f"Added {f.name}")
                    except Exception as e:
                        st.error(f"{f.name}: {e}")
                st.session_state.uploader_key += 1
                st.rerun()

        with t_web:
            urls = st.text_area("One URL per line", placeholder="https://example.com/article", height=110)
            if st.button("Add websites", type="primary", disabled=not urls.strip()):
                for u in [x.strip() for x in urls.splitlines() if x.strip()]:
                    try:
                        with st.spinner(f"Fetching {u}"):
                            title, text = read_url(u if "://" in u else "https://" + u)
                        add_source(title, "url", text, u)
                        st.toast(f"Added {title[:40]}")
                    except Exception as e:
                        st.error(f"{u}: {e}")

        with t_yt:
            yts = st.text_area("One YouTube link per line", placeholder="https://www.youtube.com/watch?v=…", height=110)
            st.caption("Needs captions on the video. Cloud hosts are sometimes blocked by YouTube; it works reliably when run locally.")
            if st.button("Add videos", type="primary", disabled=not yts.strip()):
                for u in [x.strip() for x in yts.splitlines() if x.strip()]:
                    try:
                        with st.spinner(f"Fetching transcript for {u}"):
                            title, text = read_youtube(u)
                        add_source(title, "youtube", text, u)
                        st.toast(f"Added {title[:40]}")
                    except Exception as e:
                        st.error(f"{u}: {e}")

        with t_paste:
            with st.form("paste_form", clear_on_submit=True):
                ptitle = st.text_input("Title", placeholder="Meeting notes, 12 Dec")
                ptext = st.text_area("Text", height=180)
                if st.form_submit_button("Add text", type="primary"):
                    try:
                        add_source(ptitle or "Pasted text", "text", ptext)
                        st.toast("Text added")
                    except ValueError as e:
                        st.error(str(e))

    with list_col:
        srcs = st.session_state.sources
        head = st.columns([2, 1, 1])
        head[0].subheader(f"Your sources ({len(srcs)})")
        if head[1].button("All on", disabled=not srcs):
            for s in srcs:
                s["enabled"] = True
                st.session_state[f"en_{s['id']}"] = True
            st.rerun()
        if head[2].button("All off", disabled=not srcs):
            for s in srcs:
                s["enabled"] = False
                st.session_state[f"en_{s['id']}"] = False
            st.rerun()
        if not srcs:
            st.info("No sources yet. Add files, websites, YouTube videos or pasted text on the left.")
        for s in list(srcs):
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                st.session_state.setdefault(f"en_{s['id']}", s["enabled"])
                s["enabled"] = c1.checkbox(f"{KIND_ICON.get(s['kind'], '📄')} **{s['name']}**",
                                           key=f"en_{s['id']}")
                if c2.button("Remove", key=f"rm_{s['id']}"):
                    st.session_state.sources = [x for x in srcs if x["id"] != s["id"]]
                    st.rerun()
                note = " (truncated to fit)" if s["truncated"] else ""
                st.caption(f"{s['words']:,} words, {len(s['chunks'])} passages, added {s['added']}{note}"
                           + (f"  \n{s['origin']}" if s["origin"].startswith("http") else ""))
                with st.expander("Summary and preview"):
                    if s["summary"]:
                        st.markdown(highlight_cites(s["summary"]))
                    elif st.button("Summarize this source", key=f"sum_{s['id']}"):
                        with st.spinner("Summarizing…"):
                            try:
                                s["summary"] = normalize_cites(llm_text(
                                    GROUNDING, "Excerpts:\n" + format_context(spread(budget, [s])) +
                                    "\n\nSummarize this source in 5 bullet points, then list its 3 most important ideas.",
                                    max_tok))
                                st.rerun()
                            except Exception as e:
                                st.error(friendly_error(e))
                    st.text(s["text"][:1500] + ("…" if len(s["text"]) > 1500 else ""))

# ============================ 4. VIDEO OVERVIEW ===============================
FORMAT_NOTES = {
    "Explainer": "Clear teaching arc: hook, problem, 3-4 key ideas, recap.",
    "Brief": "Fast executive summary; each scene states one takeaway.",
    "Documentary": "Narrative arc with context, tension and resolution; cinematic visuals.",
    "Whiteboard animation": "Hand-drawn diagrams built up step by step; describe what is drawn.",
    "Social short (9:16)": "Vertical 9:16 framing, a hook in the first 3 seconds, big on-screen captions.",
}

with tab_video:
    st.subheader("Video overview: script and storyboard")
    if not has_sources:
        st.info(NO_SOURCES)
    with st.form("video_form"):
        a, b, c = st.columns(3)
        fmt = a.selectbox("Format", list(FORMAT_NOTES))
        audience = b.text_input("Audience", "General audience")
        tone = c.selectbox("Tone", ["Clear and friendly", "Professional", "Energetic", "Calm and reflective"])
        d, e = st.columns(2)
        minutes = d.slider("Target length (minutes)", 1, 10, 3)
        language = e.text_input("Language", "English")
        focus = st.text_input("Focus (optional)", placeholder="e.g. the main findings and what they mean for students")
        go = st.form_submit_button("Generate storyboard", type="primary", disabled=not has_sources)

    if go:
        secs = minutes * 60
        lo, hi = max(3, minutes * 2), min(30, max(5, minutes * 5))
        prompt = (
            f"Excerpts:\n{format_context(spread(budget))}\n\n"
            f"Create a video overview of these sources. Format: {fmt} ({FORMAT_NOTES[fmt]}). Audience: {audience}. "
            f"Tone: {tone}. Language: {language}. Target length: {secs} seconds. "
            f"Focus: {focus or 'the most important ideas across all sources'}.\n"
            f"Use {lo} to {hi} scenes. Narration is read at about 150 words per minute, so each scene's narration "
            "should have roughly duration_sec x 2.5 words, and scene durations must add up to the target length. "
            "Return a single JSON object: "
            '{"title": str, "logline": str, "visual_style": str, "music": str, "scenes": [{"scene": int, '
            '"title": str, "duration_sec": int, "visual": str, "camera": str, "on_screen_text": str, '
            '"narration": str, "b_roll": str, "sfx": str, "source_refs": [int]}]}'
        )
        with st.spinner("Writing the script and storyboard…"):
            try:
                st.session_state.video = llm_json(GROUNDING + " Respond with a single JSON object only.",
                                                  prompt, min(8192, max(max_tok, 1500 + minutes * 700)))
                st.session_state.video["_target"] = secs
            except Exception as ex:
                st.error(friendly_error(ex))

    v = st.session_state.video
    if v:
        scenes = [s for s in v.get("scenes", []) if isinstance(s, dict)]
        total = sum(int(s.get("duration_sec") or 0) for s in scenes)
        words = sum(len(str(s.get("narration", "")).split()) for s in scenes)
        st.markdown(f"## {v.get('title', 'Video overview')}")
        st.markdown(f"_{v.get('logline', '')}_")
        m1, m2, m3 = st.columns(3)
        m1.metric("Scenes", len(scenes))
        m2.metric("Planned length", f"{total // 60}:{total % 60:02d}",
                  delta=f"{total - v.get('_target', total):+d}s vs target", delta_color="off")
        m3.metric("Narration at 150 wpm", f"{words / 150:.1f} min")
        st.caption(f"Visual style: {v.get('visual_style', '—')}. Music: {v.get('music', '—')}.")

        for row in range(0, len(scenes), 3):
            cols = st.columns(3)
            for col, s in zip(cols, scenes[row:row + 3]):
                def f(k, s=s):
                    return html.escape(str(s.get(k) or "—"))
                col.markdown(
                    '<div class="nai-scene">'
                    f'<div class="nai-scene-top"><span class="n">{f("scene")}</span><b>{f("title")}</b>'
                    f'<span class="dur">{f("duration_sec")}s</span></div>'
                    f"<p><b>Visual</b><br>{f('visual')}</p>"
                    f"<p><b>Camera</b><br>{f('camera')}</p>"
                    f"<p><b>On-screen text</b><br>{f('on_screen_text')}</p>"
                    f"<p><b>Narration</b><br><i>{f('narration')}</i></p>"
                    f'<p class="meta"><b>B-roll:</b> {f("b_roll")}<br><b>Sound:</b> {f("sfx")}</p>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        script = f"# {v.get('title', '')}\n\n_{v.get('logline', '')}_\n\n" + "\n\n".join(
            f"## Scene {s.get('scene')}: {s.get('title', '')} ({s.get('duration_sec')}s)\n\n"
            f"**Visual:** {s.get('visual', '')}\n\n**Camera:** {s.get('camera', '')}\n\n"
            f"**On-screen text:** {s.get('on_screen_text', '')}\n\n**Narration:** {s.get('narration', '')}\n\n"
            f"**B-roll:** {s.get('b_roll', '')}  \n**Sound:** {s.get('sfx', '')}" for s in scenes)
        with st.expander("Full narration script"):
            st.markdown("\n\n".join(f"**{s.get('scene')}.** {s.get('narration', '')}" for s in scenes))
        df = pd.DataFrame([{k: s.get(k, "") for k in ("scene", "title", "duration_sec", "visual", "camera",
                                                     "on_screen_text", "narration", "b_roll", "sfx")} for s in scenes])
        with st.expander("Storyboard table"):
            st.dataframe(df, hide_index=True)
        x1, x2, x3 = st.columns(3)
        x1.download_button("Script (.md)", script, "video_script.md", "text/markdown")
        x2.download_button("Storyboard (.csv)", df.to_csv(index=False), "storyboard.csv", "text/csv")
        x3.download_button("Storyboard (.json)", json.dumps(v, ensure_ascii=False, indent=2),
                           "storyboard.json", "application/json")
