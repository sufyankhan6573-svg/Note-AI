"""Note AI v2: a NotebookLM-style research notebook on Streamlit + Groq (openai/gpt-oss-20b).

Highlights
- Deep Read: every summary, guide, Studio output and storyboard is built from notes on the WHOLE
  document (parallel map-reduce, cached per source), not just the first pages.
- Page-aware citations, follow-up aware retrieval, passage search, answer styles and languages.
- Studio: 9 document types, mind map, quiz, flashcard study mode, browser-voiced audio overview.
- Video Overview: storyboard with image prompts, refine-by-instruction, SRT subtitle export.
"""

import hashlib
import html
import io
import json
import re
import time
import uuid
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import groq
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pptx import Presentation
except ImportError:  # PPTX upload is disabled if the package is missing
    Presentation = None

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:  # YouTube sources are disabled if the package is missing
    YouTubeTranscriptApi = None

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
APP_NAME = "Note AI"
MODEL = "openai/gpt-oss-20b"
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_SOURCE_CHARS = 1_500_000
MAX_SOURCES = 50
RAW_LIMIT = 6000          # sources shorter than this are used as-is by Deep Read
DIGEST_MIN, DIGEST_MAX = 6000, 16000
MAX_PARTS_TOTAL = 12      # Deep Read note-taking calls per request, shared across sources
MAP_WORKERS = 3
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
KIND_ICON = {"pdf": "📕", "docx": "📘", "pptx": "📙", "txt": "📄", "md": "📄", "csv": "📊",
             "html": "🌐", "url": "🌐", "youtube": "▶️", "text": "📝", "notes": "🗒️"}
LANGUAGES = ["Match my question", "English", "Urdu", "Arabic", "Hindi", "Pashto", "French",
             "Spanish", "German", "Chinese", "Turkish", "Indonesian"]
STYLES = {
    "Balanced": "",
    "Concise": "Be concise: a few sentences or tight bullets.",
    "Detailed": "Be thorough: explain reasoning, give structure with headings and bullets.",
    "Explain simply": "Explain like I'm new to the topic: plain words, short sentences, one everyday analogy.",
    "Expert": "Write for a specialist: precise terminology, nuance, no basic explanations.",
}

st.set_page_config(page_title=APP_NAME, page_icon="📓", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,500;7..72,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --pine:#2F6B5E; --pine-soft:rgba(47,107,94,.13); --rule:rgba(127,127,127,.28); }
html, body, .stMarkdown, p, li, label, input, textarea, button { font-family:'IBM Plex Sans', system-ui, sans-serif; }
h1, h2, h3 { font-family:'Literata', Georgia, serif !important; letter-spacing:-0.01em; }
.block-container { padding-top:1.5rem; max-width:1300px; }
.nai-head { display:flex; align-items:baseline; gap:1rem; flex-wrap:wrap; border-bottom:2px solid var(--pine); padding-bottom:.5rem; margin-bottom:.8rem; }
.nai-head h1 { margin:0; padding:0; font-size:2.3rem; }
.nai-head p { margin:0; opacity:.7; }
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding:.45rem 1rem; border-radius:8px 8px 0 0; font-weight:500; }
.stTabs [aria-selected="true"] { background:var(--pine-soft); }
.nai-scene { border:1px solid var(--rule); border-radius:8px; padding:.8rem .9rem; margin-bottom:.8rem; font-size:.92rem; }
.nai-scene-top { display:flex; align-items:baseline; gap:.6rem; border-bottom:1px solid var(--rule); padding-bottom:.4rem; margin-bottom:.5rem; }
.nai-scene-top .n { font-family:'Literata', serif; font-size:1.7rem; color:var(--pine); line-height:1; }
.nai-scene-top .dur { margin-left:auto; opacity:.7; }
.nai-scene p { margin:.35rem 0; }
.nai-scene .meta { opacity:.75; font-size:.85rem; }
.nai-pill { display:inline-block; background:var(--pine-soft); border:1px solid var(--rule); border-radius:999px; padding:.05rem .6rem; margin:.1rem .2rem .1rem 0; font-size:.82rem; }
.stButton > button { border-radius:6px; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
for _k, _v in {"sources": [], "messages": [], "guide": None, "studio": {}, "notes": [],
               "video": None, "pending_q": None, "uploader_key": 0}.items():
    st.session_state.setdefault(_k, _v)


def flash(kind, msg):
    """Queue a message that survives st.rerun() and is shown on the next run."""
    st.session_state.setdefault("flash", []).append((kind, msg))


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
        model=MODEL, messages=messages, temperature=temperature,
        max_completion_tokens=max_tokens, stream=stream,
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
    """JSON call with one retry (second attempt without strict JSON mode)."""
    last = None
    for attempt in range(2):
        try:
            resp = llm([{"role": "system", "content": system}, {"role": "user", "content": user}],
                       max_tokens, temperature=0.3 if attempt == 0 else 0.1, json_mode=(attempt == 0))
            return parse_json(resp.choices[0].message.content)
        except (ValueError, groq.BadRequestError) as e:
            last = e
    raise ValueError(f"The model did not return valid JSON ({last}). Try again.")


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


def with_retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except groq.RateLimitError:
            if i == tries - 1:
                raise
            time.sleep(12 * (i + 1))


def lang_rule():
    lang = st.session_state.get("lang", LANGUAGES[0])
    return "" if lang == LANGUAGES[0] else f" Write your answer in {lang}."


# ----------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------
def clean_text(t: str) -> str:
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def chunk_spans(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    """Split text into overlapping passages; returns (passage, start_offset) pairs."""
    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # prefer paragraph or sentence boundaries
            cut = text.rfind("\n", start + size // 2, end)
            if cut == -1:
                cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        raw = text[start:end]
        piece = raw.strip()
        if piece:
            spans.append((piece, start + len(raw) - len(raw.lstrip())))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return spans


PAGE_MARK = re.compile(r"\[(Page|Slide) (\d+)\]")


def page_labels(text, spans):
    marks = [(m.start(), m.group(1).lower(), int(m.group(2))) for m in PAGE_MARK.finditer(text)]
    if not marks:
        return [None] * len(spans)
    pos = [m[0] for m in marks]

    def at(x):
        i = bisect_right(pos, x) - 1
        return marks[i] if i >= 0 else None

    out = []
    for piece, start in spans:
        a, b = at(start), at(start + len(piece) - 1)
        if not a:
            out.append(None)
        elif not b or b[2] == a[2]:
            out.append(f"{a[1]} {a[2]}")
        else:
            out.append(f"{a[1]}s {a[2]}-{b[2]}")
    return out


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


def read_pptx(data: bytes) -> str:
    if Presentation is None:
        raise RuntimeError("python-pptx is not installed.")
    prs, parts = Presentation(io.BytesIO(data)), []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                texts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    texts.append(" | ".join(c.text for c in row.cells))
        if slide.has_notes_slide:
            texts.append("Speaker notes: " + slide.notes_slide.notes_text_frame.text)
        body = "\n".join(t for t in texts if t.strip())
        if body:
            parts.append(f"[Slide {i}]\n{body}")
    return "\n\n".join(parts)


def read_txt(data: bytes) -> str:
    for enc in ("utf-8", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="ignore")


def read_html_text(markup: str):
    soup = BeautifulSoup(markup, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    return title, main.get_text("\n", strip=True)


def read_url(url: str):
    r = requests.get(url, headers=HTTP_HEADERS, timeout=25)
    r.raise_for_status()
    if "pdf" in r.headers.get("content-type", "").lower():
        return url, read_pdf(r.content)
    title, text = read_html_text(r.text)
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


def read_upload(name: str, data: bytes):
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return ext, read_pdf(data)
    if ext == "docx":
        return ext, read_docx(data)
    if ext == "pptx":
        return ext, read_pptx(data)
    if ext in ("html", "htm"):
        return "html", read_html_text(read_txt(data))[1]
    return (ext if ext in KIND_ICON else "txt"), read_txt(data)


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
    spans = chunk_spans(text)
    st.session_state.sources.append({
        "id": uuid.uuid4().hex[:8], "name": (name or "Untitled")[:140], "kind": kind, "origin": origin,
        "text": text, "chunks": [p for p, _ in spans], "pages": page_labels(text, spans),
        "enabled": True, "hash": digest, "words": len(text.split()), "truncated": truncated,
        "added": datetime.now().strftime("%d %b %H:%M"), "summary": None, "digest": None, "keywords": None,
    })


# ----------------------------------------------------------------------------
# Retrieval (TF-IDF, no embedding API needed)
# ----------------------------------------------------------------------------
def active_sources():
    return [s for s in st.session_state.sources if s["enabled"]]


def corpus(sources):
    return [{"source": s["name"], "sid": s["id"], "idx": i, "page": s["pages"][i], "text": c}
            for s in sources for i, c in enumerate(s["chunks"])]


@st.cache_resource(max_entries=16, show_spinner=False)
def build_index(signature, _texts):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return vec, vec.fit_transform(_texts)


def scored(query, sources):
    """Return (items, scores) for a query over the given sources, or (items, None) if unscorable."""
    items = corpus(sources)
    if not items:
        return items, None
    signature = tuple((s["id"], len(s["chunks"])) for s in sources)
    try:
        vec, mat = build_index(signature, [i["text"] for i in items])
        return items, cosine_similarity(vec.transform([query]), mat).ravel()
    except ValueError:  # empty vocabulary, e.g. a query of only stop words
        return items, None


def trim_to_budget(chunks, budget_chars):
    out, used = [], 0
    for c in chunks:
        if used + len(c["text"]) > budget_chars and out:
            break
        out.append(c)
        used += len(c["text"])
    return out


def spread(budget_chars, sources):
    """Evenly spaced passages from first to last, used when a query has no keyword signal."""
    if not sources:
        return []
    per_source = max(1, (budget_chars // len(sources)) // CHUNK_CHARS)
    picked = []
    for s in sources:
        n = len(s["chunks"])
        take = min(n, per_source)
        idxs = [0] if take == 1 else sorted({round(k * (n - 1) / (take - 1)) for k in range(take)})
        for i in idxs:
            picked.append({"source": s["name"], "sid": s["id"], "idx": i, "page": s["pages"][i],
                           "text": s["chunks"][i]})
    return trim_to_budget(picked, budget_chars)


def retrieve(query, budget_chars, k=14):
    sources = active_sources()
    items, scores = scored(query, sources)
    if not items:
        return []
    if scores is None:
        return spread(budget_chars, sources)
    order = scores.argsort()[::-1]
    if scores[order[0]] < 0.03:
        return spread(budget_chars, sources)
    return trim_to_budget([items[j] for j in order[:k] if scores[j] > 0], budget_chars)


def label(c):
    return c["source"] + (f", {c['page']}" if c.get("page") else "")


def format_context(chunks):
    return "\n\n".join(f"[{n}] (Source: {label(c)})\n{c['text']}" for n, c in enumerate(chunks, 1))


def mark_terms(text, query):
    terms = {w for w in re.findall(r"\w{4,}", query.lower())}
    text = text.replace("\n", " ")
    if not terms:
        return text
    pat = re.compile("(" + "|".join(map(re.escape, sorted(terms, key=len, reverse=True))) + ")", re.I)
    return pat.sub(r":orange-background[\1]", text)


# ----------------------------------------------------------------------------
# Deep Read: whole-document understanding via parallel map-reduce, cached per source
# ----------------------------------------------------------------------------
GROUNDING = (
    "You are Note AI, a research assistant. Use ONLY the numbered source excerpts provided. "
    "Cite factual claims with the excerpt number in square brackets, like [2] or [1][4]. "
    "If the excerpts do not contain the answer, say plainly that the sources don't cover it; you may then add "
    "brief general knowledge only under a heading 'Outside your sources'. Never invent quotes, figures or "
    "citations. Write clear Markdown."
)
DEEP_SYS = (
    "You are Note AI. The notes below cover the WHOLE of the user's sources, from start to finish and in order. "
    "Use all of them, not just the beginning. When notes carry page or slide labels, cite them like (page 12). "
    "Use only these notes; never invent facts, figures or quotes. Write clear Markdown."
)
MAP_SYS = (
    "You take notes on ONE part of a longer document so a later reader never needs the original. Write dense, "
    "factual notes: main points, arguments, facts, figures, names, definitions, examples and conclusions. "
    "Keep the page or slide labels from the text, like (page 12). No introduction, at most 250 words."
)
BROAD_INTENT = re.compile(
    r"summari[sz]|summary|overview|tl;?dr|whole|entire|everything|all of (it|the)|main (points?|ideas?|topics?)|"
    r"key (points?|takeaways?|ideas?|topics?)|what('s| is) (this|it|the (pdf|document|file|paper|book)) "
    r"(about|saying)|\babout this\b|outline|gist|brief me|big picture|overall|themes?\b|compare|contrast|"
    r"across (all|the)", re.I)


def batches_for(sources, batch_chars, max_batches):
    items = [(s["name"], s["pages"][i], c) for s in sources for i, c in enumerate(s["chunks"])]
    total = sum(len(t) for _, _, t in items)
    batch_chars = max(batch_chars, total // max_batches + CHUNK_CHARS)
    batches, cur, size = [], [], 0
    for item in items:
        if cur and size + len(item[2]) > batch_chars:
            batches.append(cur)
            cur, size = [], 0
        cur.append(item)
        size += len(item[2])
    if cur:
        batches.append(cur)
    return batches


def batch_body(batch):
    out, last = [], None
    for name, page, text in batch:
        if name != last:
            out.append(f"=== {name} ===")
            last = name
        out.append((f"[{page}] " if page else "") + text)
    return "\n\n".join(out)


def run_map(batches, name, status=None):
    """Take notes on every part in parallel (rate-limit safe). Returns notes in document order."""
    key = get_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit secrets.")
    client, effort, total = get_client(key), "low", len(batches)

    def work(i, body):
        def call():
            r = client.chat.completions.create(
                model=MODEL, temperature=0.2, max_completion_tokens=1400, stream=False,
                extra_body={"reasoning_effort": effort},
                messages=[{"role": "system", "content": MAP_SYS},
                          {"role": "user", "content": f"Document: {name}. Part {i + 1} of {total}.\n\n{body}"}])
            return (r.choices[0].message.content or "").strip()
        return i, with_retry(call)

    results = {}
    with ThreadPoolExecutor(max_workers=MAP_WORKERS) as pool:
        futures = [pool.submit(work, i, batch_body(b)) for i, b in enumerate(batches)]
        for done, fut in enumerate(as_completed(futures), 1):
            i, text = fut.result()
            results[i] = text
            if status:
                status.update(label=f"Reading {name[:40]}: part {done} of {total} done")
    return [results[i] for i in range(total)]


def ensure_digest(s, budget, status=None, parts_cap=MAX_PARTS_TOTAL):
    if s.get("digest"):
        return s["digest"]
    if len(s["text"]) <= RAW_LIMIT:
        s["digest"] = {"notes": s["text"], "parts": 1, "raw": True}
        return s["digest"]
    batches = batches_for([s], min(DIGEST_MAX, max(DIGEST_MIN, budget)), parts_cap)
    notes = run_map(batches, s["name"], status)
    s["digest"] = {"notes": "\n\n".join(f"[Part {i + 1} of {len(notes)}]\n{n}" for i, n in enumerate(notes)),
                   "parts": len(notes), "raw": False}
    return s["digest"]


def deep_context(sources, budget):
    """Notes covering every passage of the given sources. Built once, then reused from cache."""
    cap = max(2, MAX_PARTS_TOTAL // max(1, len(sources)))

    def build(status=None):
        return "\n\n".join(f"=== {s['name']} ===\n{ensure_digest(s, budget, status, cap)['notes']}"
                           for s in sources)

    if all(s.get("digest") for s in sources):
        return build()
    with st.status("Reading everything in your sources…", expanded=False) as status:
        text = build(status)
        status.update(label="Finished reading. Notes are cached for this session.", state="complete")
    return text


def sys_with_style(base):
    style = STYLES.get(st.session_state.get("style", "Balanced"), "")
    return base + (" " + style if style else "") + lang_rule()


# ----------------------------------------------------------------------------
# Notes, citations, small utilities
# ----------------------------------------------------------------------------
def add_note(title, body):
    st.session_state.notes.append({"id": uuid.uuid4().hex[:8], "title": title[:80], "body": body,
                                   "time": datetime.now().strftime("%d %b %H:%M")})


def normalize_cites(text):
    return (text or "").replace("【", "[").replace("】", "]")


def highlight_cites(text):
    return re.sub(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", r":orange-background[\1]", normalize_cites(text))


def cited_chunks(text, chunks):
    groups = re.findall(r"\[([\d,\s–-]+)\]", normalize_cites(text))
    nums = sorted({int(n) for n in re.findall(r"\d+", " ".join(groups))})
    return [(n, chunks[n - 1]) for n in nums if 0 < n <= len(chunks)]


def to_int(x, default=0):
    m = re.search(r"\d+", str(x))
    return int(m.group(0)) if m else default


def top_terms(s, n=10):
    if s.get("keywords") is None:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000)
            weights = vec.fit_transform(s["chunks"]).sum(axis=0).A1
            terms = vec.get_feature_names_out()
            s["keywords"] = [terms[i] for i in weights.argsort()[::-1][:n]]
        except ValueError:
            s["keywords"] = []
    return s["keywords"]


def safe_name(text):
    return re.sub(r"[^\w-]+", "_", text).strip("_").lower() or "output"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 📓 {APP_NAME}")
    if get_api_key():
        st.success(f"Connected to Groq: `{MODEL}`")
    else:
        st.error("Add `GROQ_API_KEY` to your Streamlit secrets to enable AI features.")
    st.selectbox("Reasoning effort", ["low", "medium", "high"], key="effort",
                 help="Higher is more careful but slower, and uses more tokens.")
    st.selectbox("Answer language", LANGUAGES, key="lang")
    budget = st.slider("Context budget (characters)", 4000, 80000, 14000, 2000,
                       help="Text sent per request for search-style answers, and the size of each Deep Read part.")
    max_tok = st.slider("Response length (tokens)", 512, 8192, 2048, 256)

    srcs = st.session_state.sources
    deep = sum(1 for s in srcs if s.get("digest"))
    st.caption(f"{len(active_sources())} of {len(srcs)} sources active, "
               f"{sum(s['words'] for s in active_sources()):,} words, {deep} deep-read")

    st.divider()
    export = json.dumps({
        "app": APP_NAME, "version": 2,
        "sources": [{k: s.get(k) for k in ("name", "kind", "origin", "text", "enabled", "digest")} for s in srcs],
        "notes": st.session_state.notes,
    }, ensure_ascii=False)
    st.download_button("Export notebook", export, "note-ai-notebook.json", "application/json",
                       disabled=not srcs, help="Includes Deep Read notes, so re-importing is instant.")
    imported = st.file_uploader("Import notebook", type=["json"], key="import_nb")
    if imported and st.button("Load notebook"):
        try:
            data = json.loads(imported.getvalue())
            loaded = 0
            for s in data.get("sources", []):
                try:
                    add_source(s["name"], s.get("kind", "text"), s["text"], s.get("origin", ""))
                    st.session_state.sources[-1]["enabled"] = s.get("enabled", True)
                    st.session_state.sources[-1]["digest"] = s.get("digest")
                    loaded += 1
                except ValueError:
                    pass
            st.session_state.notes.extend(data.get("notes", []))
            flash("ok", f"Loaded {loaded} sources")
            st.rerun()
        except Exception as e:
            st.error(f"Could not read that file: {e}")
    if st.button("Reset notebook"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ----------------------------------------------------------------------------
# Header and tabs
# ----------------------------------------------------------------------------
st.markdown(f'<div class="nai-head"><h1>{APP_NAME}</h1>'
            "<p>Ask, summarize and storyboard from your own sources.</p></div>", unsafe_allow_html=True)
for _kind, _msg in st.session_state.pop("flash", []):
    (st.error if _kind == "error" else st.success)(_msg)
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
            try:
                notes_ctx = deep_context(active_sources(), budget)
                with st.spinner("Writing the guide…"):
                    st.session_state.guide = llm_json(
                        sys_with_style(DEEP_SYS) + " Respond with a single JSON object only.",
                        "Notes:\n" + notes_ctx +
                        '\n\nReturn {"summary": "200-word overview of everything, start to finish", '
                        '"topics": ["6-10 key topics"], "questions": ["5 insightful questions a reader should ask"]}',
                        max_tok)
            except Exception as e:
                st.error(friendly_error(e))
        g = st.session_state.guide
        if g:
            st.markdown(g.get("summary", ""))
            if g.get("topics"):
                st.markdown("".join(f'<span class="nai-pill">{html.escape(str(t))}</span>' for t in g["topics"]),
                            unsafe_allow_html=True)
            st.markdown("**Suggested questions**")
            for i, q in enumerate(g.get("questions", [])):
                if st.button(str(q), key=f"sq_{i}"):
                    st.session_state.pending_q = str(q)
                    st.rerun()
        elif not has_sources:
            st.info(NO_SOURCES)
        else:
            st.caption("Reads every page of the active sources, then gives a summary, topics and starter questions.")

    with chat_col:
        top = st.columns([2, 2, 1])
        top[0].subheader("Chat")
        top[1].selectbox("Answer style", list(STYLES), key="style", label_visibility="collapsed")
        if top[2].button("Clear", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()

        qa = st.columns(3)
        if qa[0].button("📌 Summarize everything", disabled=not has_sources):
            st.session_state.pending_q = "Give me a detailed summary of everything in my sources, section by section."
        if qa[1].button("🔑 Key takeaways", disabled=not has_sources):
            st.session_state.pending_q = "What are the key takeaways across all my sources?"
        if qa[2].button("⚖️ Compare sources", disabled=len(active_sources()) < 2):
            st.session_state.pending_q = "Compare my sources: where do they agree, differ or contradict each other?"

        box = st.container(height=500)
        with box:
            if not st.session_state.messages:
                st.caption("Specific questions search your sources and cite exact passages. Broad questions "
                           "(summaries, comparisons, themes) read the whole thing first.")
            for i, m in enumerate(st.session_state.messages):
                with st.chat_message(m["role"], avatar="📓" if m["role"] == "assistant" else None):
                    if m["role"] == "assistant":
                        st.markdown(highlight_cites(m["content"]))
                        if m.get("deep"):
                            st.caption("Based on a read of the full sources.")
                        used = cited_chunks(m["content"], m.get("cites", []))
                        c1, c2 = st.columns([3, 1])
                        if used:
                            with c1.expander(f"Citations ({len(used)})"):
                                for n, ch in used:
                                    st.markdown(f"**[{n}] {label(ch)}**")
                                    st.caption(ch["text"][:800] + ("…" if len(ch["text"]) > 800 else ""))
                        if c2.button("Save to notes", key=f"save_{i}"):
                            add_note(st.session_state.messages[i - 1]["content"] if i else "Chat answer", m["content"])
                            st.toast("Saved to notes")
                    else:
                        st.markdown(m["content"])

        prompt = st.chat_input("Ask about your sources…", disabled=not has_sources)
        if not prompt and st.session_state.pending_q:
            prompt = st.session_state.pending_q
        st.session_state.pending_q = None

        if prompt:
            prior = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
            query = prompt + (" " + prior[-1] if prior and len(prompt.split()) < 7 else "")  # follow-ups
            history = [{"role": m["role"], "content": m["content"][:1500]} for m in st.session_state.messages[-6:]]
            st.session_state.messages.append({"role": "user", "content": prompt})
            done = False
            with box:
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant", avatar="📓"):
                    try:
                        broad = bool(BROAD_INTENT.search(prompt))
                        if broad:
                            system = sys_with_style(DEEP_SYS) + "\n\nNotes:\n" + deep_context(active_sources(), budget)
                            chunks = []
                        else:
                            chunks = retrieve(query, budget)
                            system = sys_with_style(GROUNDING) + "\n\nSource excerpts:\n" + format_context(chunks)
                        msgs = [{"role": "system", "content": system}] + history + [{"role": "user", "content": prompt}]
                        answer = st.write_stream(stream_text(llm(msgs, max_tok, stream=True)))
                        answer = answer if isinstance(answer, str) else "".join(map(str, answer))
                        if not answer.strip():
                            answer = "_No answer came back. Raise the response length in the sidebar and try again._"
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "cites": chunks, "deep": broad})
                        done = True
                    except Exception as e:
                        st.session_state.messages.pop()
                        st.error(friendly_error(e))
            if done:
                st.rerun()

        if st.session_state.messages:
            transcript = "\n\n".join(
                f"**{'You' if m['role'] == 'user' else APP_NAME}:** {normalize_cites(m['content'])}"
                for m in st.session_state.messages)
            st.download_button("Download chat (.md)", transcript, "note-ai-chat.md", "text/markdown")

# ================================= 2. STUDIO =================================
STUDIO_DOCS = {
    "Briefing doc": ("📄", "Write a briefing document: executive summary, key themes with supporting evidence, "
                          "important facts and figures, notable short quotes, and open questions."),
    "Study guide": ("🎓", "Write a study guide: learning objectives, a glossary of key terms, an 8-question "
                         "short-answer quiz with an answer key, and 3 essay questions."),
    "FAQ": ("❓", "Write 10 frequently asked questions about the sources with concise answers."),
    "Timeline": ("🗓️", "Build a chronological timeline as a Markdown table (Date | Event | Significance), then a "
                      "list of key people or entities with one line each. If there are no dates, give a logical "
                      "sequence and say so."),
    "Audio overview script": ("🎙️", "Write a lively ~6-minute two-host podcast 'deep dive' script between HOST A "
                                   "(curious) and HOST B (expert). Natural back-and-forth, an intro hook, 3-4 "
                                   "segments, and a takeaway close. Format each line exactly as **HOST A:** text "
                                   "or **HOST B:** text."),
    "Compare sources": ("⚖️", "Compare the sources: shared claims, unique contributions of each source, "
                             "disagreements or contradictions, and a verdict on how they fit together. "
                             "Use a Markdown table where it helps."),
    "Glossary": ("📖", "Build a glossary of the 20 most important terms, names and concepts, each with a "
                      "clear one or two sentence definition, in alphabetical order."),
    "Action items": ("✔️", "Extract every action item, decision, deadline, owner and risk mentioned or implied, "
                          "grouped by theme, as checklists. If the sources contain none, say so and suggest "
                          "next steps for a reader."),
    "Slide outline": ("🖼️", "Create a 10-12 slide presentation outline: for each slide give a title, 3-4 "
                           "bullets, and a speaker note."),
}
DETAIL = {"Brief": "Keep it brief (about 300 words).", "Standard": "",
          "Detailed": "Be thorough and detailed; cover every major section of the sources."}


def save_output(name, kind, data):
    st.session_state.studio.pop(name, None)  # re-insert so the newest output is listed first
    st.session_state.studio[name] = {"kind": kind, "data": data, "time": datetime.now().strftime("%H%M%S%f")}


def valid_q(q):
    return isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q.get("options", []))


def output_markdown(o):
    d = o["data"]
    if o["kind"] == "md":
        return d
    if o["kind"] == "quiz":
        return "\n\n".join(
            f"**{i}. {q.get('q', '')}**\n" + "\n".join(f"- {opt}" for opt in q.get("options", []))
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


def mindmap_dot(tree):
    lines = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fillcolor="#E3EFEA", color="#2F6B5E", '
             'fontname="Helvetica", fontsize=11, fontcolor="#1B2733"];', 'edge [color="#7FA39A"];']
    counter = [0]

    def walk(node, parent=None, depth=0):
        node = node if isinstance(node, dict) else {"label": str(node)}
        counter[0] += 1
        nid = f"n{counter[0]}"
        text = str(node.get("label", ""))[:60].replace('"', "'")
        attrs = f'label="{text}"'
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


def listen_widget(script_md):
    """Browser text-to-speech player for the two-host script (voices depend on the visitor's browser)."""
    lines = []
    for who, text in re.findall(r"\*{0,2}HOST\s*([AB])\*{0,2}\s*:\s*\*{0,2}\s*(.+)", script_md):
        lines.append({"who": who, "text": re.sub(r"[*_`#]", "", text).strip()})
    if not lines:
        return
    data = json.dumps(lines).replace("</", "<\\/")
    components.html(f"""
<div style="font-family:system-ui,sans-serif;font-size:14px">
  <button id="p" style="padding:6px 14px;cursor:pointer">▶ Listen</button>
  <button id="s" style="padding:6px 14px;cursor:pointer">■ Stop</button>
  <span id="t" style="margin-left:10px;opacity:.7"></span>
</div>
<script>
const L = {data}, synth = window.speechSynthesis; let stop = false;
const voices = () => synth.getVoices().filter(v => v.lang.startsWith("en"));
function say(i) {{
  if (stop || i >= L.length) {{ document.getElementById("t").textContent = stop ? "" : "Done"; return; }}
  const u = new SpeechSynthesisUtterance(L[i].text), v = voices(), a = L[i].who === "A";
  if (v.length) u.voice = v[(a ? 0 : 1) % v.length];
  u.pitch = a ? 1.15 : 0.85; u.rate = 1.0; u.onend = () => say(i + 1);
  document.getElementById("t").textContent = "Host " + L[i].who + " (" + (i + 1) + "/" + L.length + ")";
  synth.speak(u);
}}
document.getElementById("p").onclick = () => {{ synth.cancel(); stop = false; say(0); }};
document.getElementById("s").onclick = () => {{ stop = true; synth.cancel(); }};
</script>""", height=56)


def render_flashcards(o):
    cards, k = o["data"].get("cards", []), o["time"]
    idx, show = st.session_state.get(f"fi_{k}", 0), st.session_state.get(f"fs_{k}", False)
    known = st.session_state.setdefault(f"fk_{k}", [])
    if not cards:
        st.warning("No cards came back. Try again.")
        return
    if idx >= len(cards):
        st.success(f"Round complete: {len(known)} of {len(cards)} marked known.")
        if st.button("Restart", key=f"fr_{k}"):
            st.session_state[f"fi_{k}"], st.session_state[f"fs_{k}"], st.session_state[f"fk_{k}"] = 0, False, []
            st.rerun()
        return
    card = cards[idx]
    st.progress(idx / len(cards), text=f"Card {idx + 1} of {len(cards)}, {len(known)} known")
    st.markdown(f"### {card.get('front', '')}")
    if not show:
        if st.button("Show answer", key=f"fsa_{k}_{idx}", type="primary"):
            st.session_state[f"fs_{k}"] = True
            st.rerun()
    else:
        st.info(card.get("back", ""))
        b1, b2 = st.columns(2)
        if b1.button("Got it", key=f"fg_{k}_{idx}", type="primary"):
            known.append(idx)
            st.session_state[f"fi_{k}"], st.session_state[f"fs_{k}"] = idx + 1, False
            st.rerun()
        if b2.button("Again later", key=f"fa_{k}_{idx}"):
            cards.append(card)  # goes to the back of the deck
            st.session_state[f"fi_{k}"], st.session_state[f"fs_{k}"] = idx + 1, False
            st.rerun()
    with st.expander("See all cards"):
        for c in cards:
            st.markdown(f"**{c.get('front', '')}**  \n{c.get('back', '')}")


with tab_studio:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Create")
        if not has_sources:
            st.info(NO_SOURCES)
        with st.expander("Options"):
            detail = st.select_slider("Document detail", list(DETAIL), value="Standard")
            qn = st.slider("Quiz questions", 5, 20, 10)
            qd = st.selectbox("Quiz difficulty", ["Mixed", "Easy", "Hard"])
            fn = st.slider("Flashcards", 10, 40, 15)
        cols = st.columns(2)
        clicked = None
        for i, (name, (icon, _)) in enumerate(STUDIO_DOCS.items()):
            if cols[i % 2].button(f"{icon} {name}", key=f"st_{name}", disabled=not has_sources):
                clicked = name
        special = None
        for i, (lbl, key) in enumerate([("🧠 Mind map", "Mind map"), ("✅ Quiz", "Quiz"), ("🃏 Flashcards", "Flashcards")]):
            if cols[(len(STUDIO_DOCS) + i) % 2].button(lbl, key=f"sp_{key}", disabled=not has_sources):
                special = key
        custom = st.text_area("Or describe what to create", placeholder="e.g. A one-page lesson plan for grade 10",
                              height=80)
        if st.button("Create custom output", disabled=not (has_sources and custom.strip())):
            clicked = "Custom: " + custom.strip()[:40]

        if clicked or special:
            try:
                context = deep_context(active_sources(), budget)
                base = sys_with_style(DEEP_SYS)
                with st.spinner("Creating…"):
                    if clicked:
                        task = STUDIO_DOCS[clicked][1] if clicked in STUDIO_DOCS else custom.strip()
                        mt = max(max_tok, 3500) if detail == "Detailed" else max_tok
                        save_output(clicked, "md", normalize_cites(llm_text(
                            base, f"Notes:\n{context}\n\nTask: {task} {DETAIL[detail]}", mt)))
                    elif special == "Mind map":
                        save_output("Mind map", "mindmap", llm_json(
                            base + " Respond with a single JSON object only.",
                            f"Notes:\n{context}\n\nBuild a mind map covering the whole of the sources. Return "
                            '{"root": "central theme", "children": [{"label": "branch", "children": '
                            '[{"label": "leaf"}]}]} with 4-7 branches, 2-5 leaves each, labels under 6 words.',
                            max_tok))
                    elif special == "Quiz":
                        save_output("Quiz", "quiz", llm_json(
                            base + " Respond with a single JSON object only.",
                            f"Notes:\n{context}\n\nWrite a {qn}-question multiple-choice quiz, difficulty {qd}, "
                            "drawing on the whole of the sources, not just the start. Return "
                            '{"questions": [{"q": "question", "options": ["A", "B", "C", "D"], "answer": 0, '
                            '"explanation": "why, with page if known"}]} where answer is the 0-based index.',
                            max(max_tok, 400 * qn // 2)))
                    else:
                        save_output("Flashcards", "cards", llm_json(
                            base + " Respond with a single JSON object only.",
                            f"Notes:\n{context}\n\nWrite {fn} flashcards spread across the whole of the sources. "
                            'Return {"cards": [{"front": "term or question", "back": "concise answer"}]}',
                            max(max_tok, 60 * fn)))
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
                flash("ok", "Notes added as a source")
            except ValueError as e:
                flash("error", str(e))
            st.rerun()

    with right:
        st.subheader("Outputs")
        outs = st.session_state.studio
        if not outs:
            st.caption("Outputs you create appear here, ready to read, save to notes, or download.")
        else:
            choice = st.selectbox("Showing", list(reversed(list(outs.keys()))), label_visibility="collapsed")
            o = outs[choice]
            if o["kind"] == "md":
                if choice == "Audio overview script":
                    listen_widget(o["data"])
                    st.caption("Plays in your browser with built-in voices. Quality depends on your device.")
                st.markdown(highlight_cites(o["data"]))
            elif o["kind"] == "mindmap":
                st.graphviz_chart(mindmap_dot(o["data"]))
            elif o["kind"] == "cards":
                render_flashcards(o)
            elif o["kind"] == "quiz":
                qs = [q for q in o["data"].get("questions", []) if valid_q(q)]
                checked = st.session_state.get(f"qc_{o['time']}", False)
                score = 0
                for i, q in enumerate(qs):
                    pick = st.radio(f"**{i + 1}. {q.get('q', '')}**", q["options"], index=None,
                                    key=f"qz_{o['time']}_{i}")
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
            md = output_markdown(o)
            d1, d2 = st.columns(2)
            d1.download_button("Download .md", md, safe_name(choice) + ".md", "text/markdown")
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
            files = st.file_uploader("PDF, DOCX, PPTX, TXT, MD, CSV or HTML",
                                     type=["pdf", "docx", "pptx", "txt", "md", "csv", "html"],
                                     accept_multiple_files=True, key=f"up_{st.session_state.uploader_key}")
            if st.button("Add files", type="primary", disabled=not files):
                for f in files:
                    try:
                        with st.spinner(f"Reading {f.name}"):
                            kind, text = read_upload(f.name, f.getvalue())
                            add_source(f.name, kind, text, f.name)
                        flash("ok", f"Added {f.name}")
                    except Exception as e:
                        flash("error", f"{f.name}: {e}")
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
                        flash("ok", f"Added {title[:60]}")
                    except Exception as e:
                        flash("error", f"{u}: {e}")
                st.rerun()

        with t_yt:
            yts = st.text_area("One YouTube link per line", placeholder="https://www.youtube.com/watch?v=…",
                               height=110)
            st.caption("Needs captions on the video. Cloud hosts are sometimes blocked by YouTube; it works "
                       "reliably when run locally.")
            if st.button("Add videos", type="primary", disabled=not yts.strip()):
                for u in [x.strip() for x in yts.splitlines() if x.strip()]:
                    try:
                        with st.spinner(f"Fetching transcript for {u}"):
                            title, text = read_youtube(u)
                        add_source(title, "youtube", text, u)
                        flash("ok", f"Added {title[:60]}")
                    except Exception as e:
                        flash("error", f"{u}: {e}")
                st.rerun()

        with t_paste:
            with st.form("paste_form", clear_on_submit=True):
                ptitle = st.text_input("Title", placeholder="Meeting notes, 12 Dec")
                ptext = st.text_area("Text", height=180)
                if st.form_submit_button("Add text", type="primary"):
                    try:
                        add_source(ptitle or "Pasted text", "text", ptext)
                        flash("ok", "Text added")
                    except ValueError as e:
                        flash("error", str(e))
                    st.rerun()

        st.divider()
        st.subheader("Find in sources")
        sq = st.text_input("Search every passage", placeholder="a word, name or phrase", key="passage_q")
        if sq.strip() and st.session_state.sources:
            items, scores = scored(sq, st.session_state.sources)
            hits = [] if scores is None else [j for j in scores.argsort()[::-1][:8] if scores[j] > 0]
            if not hits:
                st.caption("No matching passages.")
            for j in hits:
                it = items[j]
                with st.container(border=True):
                    st.caption(label(it))
                    st.markdown(mark_terms(it["text"][:600], sq) + ("…" if len(it["text"]) > 600 else ""))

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
                s["enabled"] = c1.checkbox(f"{KIND_ICON.get(s['kind'], '📄')} **{s['name']}**", key=f"en_{s['id']}")
                if c2.button("Remove", key=f"rm_{s['id']}"):
                    st.session_state.sources = [x for x in srcs if x["id"] != s["id"]]
                    st.rerun()
                pages = [p for p in s["pages"] if p]
                span = ""
                if pages:
                    unit = pages[-1].split()[0].rstrip("s")
                    span = f", {re.findall(r'[0-9]+', pages[-1])[-1]} {unit}s"
                status_txt = "deep-read" if s.get("digest") else "not deep-read yet"
                st.caption(f"{s['words']:,} words, about {max(1, s['words'] // 220)} min read{span}, "
                           f"{status_txt}, added {s['added']}"
                           + (" (truncated to fit)" if s["truncated"] else "")
                           + (f"  \n{s['origin']}" if s["origin"].startswith("http") else ""))
                with st.expander("Summary, key terms and preview"):
                    terms = top_terms(s)
                    if terms:
                        st.markdown("".join(f'<span class="nai-pill">{html.escape(t)}</span>' for t in terms),
                                    unsafe_allow_html=True)
                    if s["summary"]:
                        st.markdown(highlight_cites(s["summary"]))
                    elif st.button("Summarize whole source", key=f"sum_{s['id']}"):
                        try:
                            ctx = deep_context([s], budget)
                            with st.spinner("Writing the summary…"):
                                s["summary"] = normalize_cites(llm_text(
                                    sys_with_style(DEEP_SYS), "Notes:\n" + ctx +
                                    "\n\nSummarize this source start to finish: a 3-sentence overview, then "
                                    "5-8 bullet points covering every major section, then the 3 most important ideas.",
                                    max(max_tok, 2000)))
                            st.rerun()
                        except Exception as e:
                            st.error(friendly_error(e))
                    if s.get("digest") and not s["digest"].get("raw"):
                        with st.expander(f"Deep Read notes ({s['digest']['parts']} parts)"):
                            st.markdown(s["digest"]["notes"])
                    st.text(s["text"][:1500] + ("…" if len(s["text"]) > 1500 else ""))

# ============================ 4. VIDEO OVERVIEW ===============================
FORMAT_NOTES = {
    "Explainer": "Clear teaching arc: hook, problem, 3-4 key ideas, recap.",
    "Brief": "Fast executive summary; each scene states one takeaway.",
    "Documentary": "Narrative arc with context, tension and resolution; cinematic visuals.",
    "Whiteboard animation": "Hand-drawn diagrams built up step by step; describe what is drawn.",
    "Social short (9:16)": "Vertical 9:16 framing, a hook in the first 3 seconds, big on-screen captions.",
}
SCENE_SHAPE = ('{"title": str, "logline": str, "visual_style": str, "music": str, "scenes": [{"scene": int, '
               '"title": str, "duration_sec": int, "visual": str, "camera": str, "on_screen_text": str, '
               '"narration": str, "image_prompt": str, "b_roll": str, "sfx": str, "source_pages": str}]}')


def srt_time(t):
    ms = int(t * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def make_srt(scenes):
    t, out = 0, []
    for i, sc in enumerate(scenes, 1):
        d = max(1, to_int(sc.get("duration_sec"), 5))
        out.append(f"{i}\n{srt_time(t)} --> {srt_time(t + d)}\n{str(sc.get('narration', '')).strip()}\n")
        t += d
    return "\n".join(out)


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
        try:
            ctx = deep_context(active_sources(), budget)
            prompt = (
                f"Notes:\n{ctx}\n\n"
                f"Create a video overview covering the whole of these sources, start to finish. Format: {fmt} "
                f"({FORMAT_NOTES[fmt]}). Audience: {audience}. Tone: {tone}. Language: {language}. "
                f"Target length: {secs} seconds. Focus: {focus or 'the most important ideas across all sources'}.\n"
                f"Use {lo} to {hi} scenes. Narration is read at about 150 words per minute, so each scene's "
                "narration should have roughly duration_sec x 2.5 words, and scene durations must add up to the "
                "target length. image_prompt is a standalone prompt for an image generator. source_pages lists "
                f"the pages the scene draws on, if known. Return a single JSON object: {SCENE_SHAPE}")
            with st.spinner("Writing the script and storyboard…"):
                st.session_state.video = llm_json(DEEP_SYS + " Respond with a single JSON object only.", prompt,
                                                  min(8192, max(max_tok, 1800 + minutes * 800)))
                st.session_state.video["_target"] = secs
        except Exception as ex:
            st.error(friendly_error(ex))

    v = st.session_state.video
    if v:
        scenes = [sc for sc in v.get("scenes", []) if isinstance(sc, dict)]
        total = sum(to_int(sc.get("duration_sec")) for sc in scenes)
        words = sum(len(str(sc.get("narration", "")).split()) for sc in scenes)
        st.markdown(f"## {v.get('title', 'Video overview')}")
        st.markdown(f"_{v.get('logline', '')}_")
        m1, m2, m3 = st.columns(3)
        m1.metric("Scenes", len(scenes))
        m2.metric("Planned length", f"{total // 60}:{total % 60:02d}",
                  delta=f"{total - v.get('_target', total):+d}s vs target", delta_color="off")
        m3.metric("Narration at 150 wpm", f"{words / 150:.1f} min")
        st.caption(f"Visual style: {v.get('visual_style', '-')}. Music: {v.get('music', '-')}.")

        for row in range(0, len(scenes), 3):
            for col, sc in zip(st.columns(3), scenes[row:row + 3]):
                def f(k, sc=sc):
                    return html.escape(str(sc.get(k) or "-"))
                col.markdown(
                    '<div class="nai-scene">'
                    f'<div class="nai-scene-top"><span class="n">{f("scene")}</span><b>{f("title")}</b>'
                    f'<span class="dur">{f("duration_sec")}s</span></div>'
                    f"<p><b>Visual</b><br>{f('visual')}</p>"
                    f"<p><b>Camera</b><br>{f('camera')}</p>"
                    f"<p><b>On-screen text</b><br>{f('on_screen_text')}</p>"
                    f"<p><b>Narration</b><br><i>{f('narration')}</i></p>"
                    f"<p><b>Image prompt</b><br>{f('image_prompt')}</p>"
                    f'<p class="meta"><b>B-roll:</b> {f("b_roll")}<br><b>Sound:</b> {f("sfx")}'
                    f'<br><b>Source:</b> {f("source_pages")}</p></div>',
                    unsafe_allow_html=True)

        with st.form("refine_form", clear_on_submit=True):
            change = st.text_input("Refine the storyboard",
                                   placeholder="e.g. Make it punchier, cut scene 4, add a stronger ending")
            if st.form_submit_button("Revise storyboard") and change.strip():
                try:
                    current = {k: val for k, val in v.items() if k != "_target"}
                    with st.spinner("Revising…"):
                        revised = llm_json(
                            "You edit video storyboards. Apply the change request and return the FULL revised "
                            "storyboard as one JSON object with the same shape. Keep scene numbers sequential "
                            "and keep total duration close to the original unless asked otherwise.",
                            f"Shape: {SCENE_SHAPE}\n\nStoryboard:\n{json.dumps(current, ensure_ascii=False)}"
                            f"\n\nChange request: {change}", min(8192, max(max_tok, 6000)))
                    revised["_target"] = v.get("_target", total)
                    st.session_state.video = revised
                    st.rerun()
                except Exception as ex:
                    st.error(friendly_error(ex))

        script = f"# {v.get('title', '')}\n\n_{v.get('logline', '')}_\n\n" + "\n\n".join(
            f"## Scene {sc.get('scene')}: {sc.get('title', '')} ({sc.get('duration_sec')}s)\n\n"
            f"**Visual:** {sc.get('visual', '')}\n\n**Camera:** {sc.get('camera', '')}\n\n"
            f"**On-screen text:** {sc.get('on_screen_text', '')}\n\n**Narration:** {sc.get('narration', '')}\n\n"
            f"**Image prompt:** {sc.get('image_prompt', '')}\n\n"
            f"**B-roll:** {sc.get('b_roll', '')}  \n**Sound:** {sc.get('sfx', '')}" for sc in scenes)
        with st.expander("Full narration script"):
            st.markdown("\n\n".join(f"**{sc.get('scene')}.** {sc.get('narration', '')}" for sc in scenes))
        df = pd.DataFrame([{k: sc.get(k, "") for k in (
            "scene", "title", "duration_sec", "visual", "camera", "on_screen_text", "narration", "image_prompt",
            "b_roll", "sfx", "source_pages")} for sc in scenes])
        with st.expander("Storyboard table"):
            st.dataframe(df, hide_index=True)
        x1, x2, x3, x4 = st.columns(4)
        x1.download_button("Script (.md)", script, "video_script.md", "text/markdown")
        x2.download_button("Storyboard (.csv)", df.to_csv(index=False), "storyboard.csv", "text/csv")
        x3.download_button("Storyboard (.json)", json.dumps(v, ensure_ascii=False, indent=2),
                           "storyboard.json", "application/json")
        x4.download_button("Subtitles (.srt)", make_srt(scenes), "narration.srt", "text/plain")
