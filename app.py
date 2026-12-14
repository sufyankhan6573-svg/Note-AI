import streamlit as st
from groq import Groq
import pypdf, io
from docx import Document
import requests
from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Note AI",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Secrets & Groq client (with friendly error if missing)
# ---------------------------------------------------------------------------
def get_groq_client():
    if "GROQ_API_KEY" not in st.secrets:
        return None, (
            "GROQ_API_KEY not found in secrets. "
            "Create .streamlit/secrets.toml with:\n"
            'GROQ_API_KEY = "your-groq-key"\n'
            "or add it in Streamlit Cloud → Settings → Secrets."
        )
    try:
        client = Groq(api_key=st.secrets["GROQ_API_KEY"])
        return client, None
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to initialise Groq client: {exc}"


client, client_error = get_groq_client()
if client_error:
    st.error(client_error)
    st.stop()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "sources" not in st.session_state:
    st.session_state.sources = []
if "corpus" not in st.session_state:
    st.session_state.corpus = ""
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_keys" not in st.session_state:
    st.session_state.ingested_keys = set()

# ---------------------------------------------------------------------------
# Sidebar: configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 Note AI")

    st.subheader("⚙️ Model settings")
    model = st.selectbox(
        "Groq model",
        options=["llama3-70b-8192", "llama3-8b-8192", "mixtral-8x7b-32768", "gemma-7b-it"],
        index=0,
        help="Larger models are smarter but slower / more expensive.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher = more creative/random, lower = more deterministic.",
    )
    max_chunks = st.slider(
        "Context chunks to use",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of source chunks to feed the model per question.",
    )

    st.divider()
    st.subheader("📥 Ingest sources")

    uploaded = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"])
    if uploaded is not None:
        file_key = f"file::{uploaded.name}"
        if file_key not in st.session_state.ingested_keys:
            try:
                name = uploaded.name
                if name.endswith(".pdf"):
                    text = ingest_pdf(uploaded)
                elif name.endswith(".docx"):
                    text = ingest_docx(uploaded)
                else:
                    text = ingest_txt(uploaded)
                st.session_state.sources.append(
                    {"name": name, "type": "file", "text": text, "enabled": True}
                )
                st.session_state.ingested_keys.add(file_key)
                st.success(f"Added {name}")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to read {uploaded.name}: {exc}")

    url_input = st.text_input("Website URL", placeholder="https://example.com")
    if url_input:
        url_key = f"url::{url_input}"
        if url_key not in st.session_state.ingested_keys:
            try:
                text = ingest_url(url_input)
                st.session_state.sources.append(
                    {"name": url_input, "type": "url", "text": text, "enabled": True}
                )
                st.session_state.ingested_keys.add(url_key)
                st.success("URL ingested")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed: {exc}")

    yt_id = st.text_input("YouTube video ID", placeholder="dQw4w9WgXcQ")
    yt_lang = st.selectbox(
        "YouTube transcript language",
        options=["en", "es", "fr", "de", "ja", "ko", "zh-Hans", "auto"],
        index=0,
    )
    if yt_id:
        yt_key = f"youtube::{yt_id}"
        if yt_key not in st.session_state.ingested_keys:
            try:
                text = ingest_youtube(yt_id, language=yt_lang)
                st.session_state.sources.append(
                    {"name": f"YouTube {yt_id}", "type": "youtube", "text": text, "enabled": True}
                )
                st.session_state.ingested_keys.add(yt_key)
                st.success("YouTube transcript fetched")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed: {exc}")

    pasted = st.text_area("Paste raw text", height=120)
    if st.button("Add pasted text", use_container_width=True) and pasted.strip():
        paste_key = "text::pasted"
        if paste_key not in st.session_state.ingested_keys:
            st.session_state.sources.append(
                {"name": "Pasted text", "type": "text", "text": pasted, "enabled": True}
            )
            st.session_state.ingested_keys.add(paste_key)
            st.success("Added pasted text")
            st.rerun()

    st.divider()
    if st.button("Clear all sources", use_container_width=True):
        st.session_state.sources = []
        st.session_state.corpus = ""
        st.session_state.ingested_keys = set()
        st.rerun()

    st.divider()
    st.subheader("💬 Chat")
    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Ingestion helpers
# ---------------------------------------------------------------------------
def ingest_pdf(file):
    reader = pypdf.PdfReader(io.BytesIO(file.read()))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def ingest_docx(file):
    doc = Document(io.BytesIO(file.read()))
    return "\n".join(p.text for p in doc.paragraphs)


def ingest_txt(file):
    return file.read().decode("utf-8")


def ingest_url(url):
    resp = requests.get(url, timeout=15, headers={"User-Agent": "NoteAI/1.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Remove scripts and styles
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    texts = [
        el.get_text(separator=" ", strip=True)
        for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"])
    ]
    return " ".join(t for t in texts if t)


def ingest_youtube(video_id, language="en"):
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        if language != "auto" and language in [t.language_code for t in transcript_list]:
            transcript = transcript_list.find_transcript([language]).fetch()
        else:
            # Fall back to the first available transcript
            transcript = transcript_list.find_transcript([t.language_code for t in transcript_list][0]).fetch()
    except (NoTranscriptFound, TranscriptsDisabled):
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
    return " ".join(t["text"] for t in transcript)


# ---------------------------------------------------------------------------
# Chunking helper (size + overlap)
# ---------------------------------------------------------------------------
def chunk_text(text, chunk_size=1200, overlap=200):
    """Split text into overlapping chunks of roughly chunk_size characters."""
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end >= text_len:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# ---------------------------------------------------------------------------
# Re-calculate combined corpus from *enabled* sources
# ---------------------------------------------------------------------------
enabled_sources = [s for s in st.session_state.sources if s.get("enabled", True)]
corpus_parts = [s["text"] for s in enabled_sources if s["text"].strip()]
st.session_state.corpus = "\n\n".join(corpus_parts) if corpus_parts else ""

# ---------------------------------------------------------------------------
# LLM helper (with error handling + optional streaming)
# ---------------------------------------------------------------------------
def _build_prompt(user_query, max_chunks):
    """Build the system+user prompt and return (prompt, used_source_names)."""
    all_chunks = chunk_text(st.session_state.corpus)
    selected_chunks = all_chunks[:max_chunks]
    context = "\n\n".join(selected_chunks)

    used_sources = [
        s["name"] for s in enabled_sources if s["text"].strip()
    ][:max_chunks]

    prompt = (
        "You are a helpful assistant. Answer the user's question using only the context below.\n"
        "If the answer cannot be found, say \"I don't know based on the provided material.\"\n"
        "When relevant, mention which source the answer comes from.\n\n"
        f"Context:\n{context}\n\n"
        f"User question: {user_query}"
    )
    return prompt, used_sources


def ask_groq(user_query, max_chunks=3, model="llama3-70b-8192", temperature=0.7):
    """Ask Groq a question grounded in the current corpus.

    Returns (answer, used_source_names).
    """
    prompt, used_sources = _build_prompt(user_query, max_chunks)
    try:
        chat = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        answer = chat.choices[0].message.content.strip()
        return answer, used_sources
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Groq API error: {exc}", used_sources


def ask_groq_stream(user_query, max_chunks=3, model="llama3-70b-8192", temperature=0.7):
    """Stream Groq answer chunks grounded in the current corpus.

    Yields answer text chunks. On error yields a single error message.
    """
    prompt, _ = _build_prompt(user_query, max_chunks)
    try:
        stream_resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            stream=True,
        )
        for chunk in stream_resp:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
    except Exception as exc:  # noqa: BLE001
        yield f"⚠️ Groq API error: {exc}"


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_studio, tab_sources, tab_video = st.tabs([
    "💬 Chat & Guide",
    "🛠️ Studio",
    "📂 Sources",
    "🎬 Video Overview Script & Storyboard",
])

# ---------- Tab 1: Chat & Guide ----------
with tab_chat:
    st.header("Chat with your notes")
    if not st.session_state.corpus:
        st.info("Ingest some content first using the sidebar.")
    else:
        # Render chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask anything about your material"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                full_response = ""
                try:
                    for chunk in ask_groq_stream(
                        prompt,
                        max_chunks=max_chunks,
                        model=model,
                        temperature=temperature,
                    ):
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")
                    message_placeholder.markdown(full_response)
                except Exception as exc:  # noqa: BLE001
                    full_response = f"⚠️ Error: {exc}"
                    message_placeholder.markdown(full_response)

            st.session_state.messages.append({"role": "assistant", "content": full_response})

    with st.expander("🛟 Guide", expanded=False):
        st.write("• Upload PDFs, DOCX, TXT files, or paste text.")
        st.write("• Add a website URL or YouTube video ID to fetch content.")
        st.write("• Use the chat to ask questions; the AI answers from the ingested material.")
        st.write("• The **Studio**, **Sources**, and **Video** tabs provide extra tools.")
        st.write("• Only **enabled** sources (see Sources tab) are used for answers.")

# ---------- Tab 2: Studio ----------
with tab_studio:
    st.header("🛠️ Studio")
    if not st.session_state.corpus:
        st.info("Ingest some content first.")
    else:
        if st.button("Summarize corpus", use_container_width=True):
            with st.spinner("Generating summary…"):
                summary, _ = ask_groq(
                    "Summarize the key points of the following text in ≤ 200 words.",
                    max_chunks=5,
                    model=model,
                    temperature=temperature,
                )
            st.success("Summary ready")
            st.write(summary)
            st.download_button("Download summary", summary, file_name="summary.txt")

        st.subheader("Ask a custom prompt")
        custom = st.text_area(
            "Enter prompt (use {{CORPUS}} placeholder for auto‑insert)", height=150
        )
        if st.button("Run custom prompt", use_container_width=True) and custom:
            prompt_text = custom.replace("{{CORPUS}}", st.session_state.corpus[:4000])
            with st.spinner("Running…"):
                out, _ = ask_groq(
                    prompt_text, max_chunks=max_chunks, model=model, temperature=temperature
                )
            st.write(out)

        st.subheader("Download full corpus")
        st.download_button(
            "Download corpus",
            st.session_state.corpus,
            file_name="corpus.txt",
            mime="text/plain",
        )

# ---------- Tab 3: Sources ----------
with tab_sources:
    st.header("📂 Sources manager")
    if not st.session_state.sources:
        st.write("No sources yet.")
    else:
        for i, src in enumerate(st.session_state.sources):
            with st.expander(f"{src['name']} ({src['type']})", expanded=False):
                col1, col2 = st.columns([3, 1])
                with col1:
                    src["enabled"] = st.checkbox(
                        "Include in answers", value=src.get("enabled", True), key=f"en_{i}"
                    )
                with col2:
                    st.write(f"{len(src['text']):,} chars")
                st.text_area("Preview", src["text"][:300], height=100, key=f"prev_{i}")
                if st.button("Remove", key=f"rem_{i}", use_container_width=True):
                    st.session_state.sources.pop(i)
                    # Rebuild ingested keys from remaining sources
                    st.session_state.ingested_keys = {
                        f"{s['type']}::{s['name']}" for s in st.session_state.sources
                    }
                    st.rerun()
        if st.button("Clear all", use_container_width=True):
            st.session_state.sources = []
            st.session_state.corpus = ""
            st.session_state.ingested_keys = set()
            st.rerun()

# ---------- Tab 4: Video Overview Script & Storyboard ----------
with tab_video:
    st.header("🎬 Video Overview Script & Storyboard")
    if not st.session_state.corpus:
        st.info("Add content first.")
    else:
        if st.button("Generate script", use_container_width=True):
            with st.spinner("Writing script…"):
                script, _ = ask_groq(
                    "Based on the provided corpus, write a 3‑minute video script "
                    "(introduction, 3 main points, conclusion). Include timestamps "
                    "for each section. Keep it concise.",
                    max_chunks=5,
                    model=model,
                    temperature=temperature,
                )
            st.session_state.script = script
            st.success("Script generated")

        if st.button("Generate storyboard", use_container_width=True):
            if "script" not in st.session_state:
                st.warning("Generate script first.")
            else:
                with st.spinner("Creating storyboard…"):
                    storyboard, _ = ask_groq(
                        "Turn the following script into a visual storyboard with three columns: "
                        "Slide #, Visual description, Narration text. Keep it concise.\n\n"
                        f"{st.session_state.script}",
                        max_chunks=5,
                        model=model,
                        temperature=temperature,
                    )
                st.session_state.storyboard = storyboard
                st.success("Storyboard generated")

        st.subheader("Script")
        if "script" in st.session_state:
            st.write(st.session_state.script)
            st.download_button(
                "Download script", st.session_state.script, "script.txt", mime="text/plain"
            )

        st.subheader("Storyboard")
        if "storyboard" in st.session_state:
            st.markdown(st.session_state.storyboard)
            st.download_button(
                "Download storyboard",
                st.session_state.storyboard,
                "storyboard.md",
                mime="text/markdown",
            )
