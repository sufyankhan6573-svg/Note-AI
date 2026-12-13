import streamlit as st
from groq import Groq
import pypdf, io
from docx import Document
import requests
from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi

st.set_page_config(page_title="Note AI", page_icon="📓")

# --- Secrets & client ---
groq_api_key = st.secrets["GROQ_API_KEY"]
client = Groq(api_key=groq_api_key)

# --- Session state init ---
if "sources" not in st.session_state:
    st.session_state.sources = []
if "corpus" not in st.session_state:
    st.session_state.corpus = ""

# --- Ingestion helpers ---
def ingest_pdf(file):
    reader = pypdf.PdfReader(io.BytesIO(file.read()))
    return "\n".join([page.extract_text() or "" for page in reader.pages])

def ingest_docx(file):
    doc = Document(io.BytesIO(file.read()))
    return "\n".join([p.text for p in doc.paragraphs])

def ingest_txt(file):
    return file.read().decode("utf-8")

def ingest_url(url):
    resp = requests.get(url, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")
    texts = [h.get_text(separator=" ") for h in soup.find_all(["h1", "h2", "h3", "p"])]
    return " ".join(texts)

def ingest_youtube(video_id):
    transcript = YouTubeTranscriptApi.get_transcript(video_id)
    return " ".join([t["text"] for t in transcript])

# --- Sidebar: source uploads ---
with st.sidebar:
    st.title("📚 Sources")
    uploaded = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"])
    if uploaded:
        name = uploaded.name
        if name.endswith(".pdf"):
            text = ingest_pdf(uploaded)
        elif name.endswith(".docx"):
            text = ingest_docx(uploaded)
        else:
            text = ingest_txt(uploaded)
        st.session_state.sources.append({"name": name, "type": "file", "text": text})
        st.success(f"Added {name}")

    url_input = st.text_input("Website URL")
    if url_input:
        try:
            text = ingest_url(url_input)
            st.session_state.sources.append({"name": url_input, "type": "url", "text": text})
            st.success("URL ingested")
        except Exception as e:
            st.error(f"Failed: {e}")

    yt_id = st.text_input("YouTube video ID")
    if yt_id:
        try:
            text = ingest_youtube(yt_id)
            st.session_state.sources.append({"name": f"YouTube {yt_id}", "type": "youtube", "text": text})
            st.success("YouTube transcript fetched")
        except Exception as e:
            st.error(f"Failed: {e}")

    pasted = st.text_area("Paste raw text")
    if st.button("Add pasted text") and pasted.strip():
        st.session_state.sources.append({"name": "Pasted text", "type": "text", "text": pasted})
        st.success("Added pasted text")

    if st.button("Clear all sources"):
        st.session_state.sources = []
        st.session_state.corpus = ""
        st.experimental_rerun()

# --- Re‑calculate combined corpus ---
corpus_parts = [s["text"] for s in st.session_state.sources]
st.session_state.corpus = "\n\n".join(corpus_parts) if corpus_parts else ""

# --- LLM helper ---
def ask_groq(user_query, max_chunks=3):
    chunks = st.session_state.corpus.split("\n\n")[:max_chunks]
    context = "\n".join(chunks)
    prompt = f"""You are a helpful assistant. Answer the user's question using only the context below.
If the answer cannot be found, say "I don't know based on the provided material."

Context:
{context}

User question: {user_query}"""
    chat = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return chat.choices[0].message.content.strip()

# --- Four tabs ---
tab_chat, tab_studio, tab_sources, tab_video = st.tabs([
    "💬 Chat & Guide",
    "🛠️ Studio",
    "📂 Sources",
    "🎬 Video Overview Script & Storyboard"
])

# ---------- Tab 1: Chat & Guide ----------
with tab_chat:
    st.header("Chat with your notes")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask anything about your material"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…
"):
                answer = ask_groq(prompt)
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.expander("🛟 Guide"):
        st.write("• Upload PDFs, DOCX, TXT files, or paste text.")
        st.write("• Add a website URL or YouTube video ID to fetch content.")
        st.write("• Use the chat to ask questions; the AI answers from the ingested material.")
        st.write("• The **Studio**, **Sources**, and **Video** tabs provide extra tools.")

# ---------- Tab 2: Studio ----------
with tab_studio:
    st.header("🛠️ Studio")
    if not st.session_state.corpus:
        st.info("Ingest some content first.")
    else:
        if st.button("Summarize corpus"):
            with st.spinner("Generating summary…"):
                summary = ask_groq("Summarize the key points of the following text in ≤ 200 words.", max_chunks=5)
            st.success("Summary ready")
            st.write(summary)
            st.download_button("Download summary", summary, file_name="summary.txt")

        st.subheader("Ask a custom prompt")
        custom = st.text_area("Enter prompt (use {{CORPUS}} placeholder for auto‑insert)")
        if st.button("Run custom prompt") and custom:
            prompt = custom.replace("{{CORPUS}}", st.session_state.corpus[:2000])
            with st.spinner("Running…"):
                out = ask_groq(prompt)
            st.write(out)

# ---------- Tab 3: Sources ----------
with tab_sources:
    st.header("📂 Sources manager")
    if not st.session_state.sources:
        st.write("No sources yet.")
    else:
        for i, src in enumerate(st.session_state.sources):
            with st.expander(f"{src['name']} ({src['type']})"):
                st.text_area("Preview", src["text"][:200], height=100)
                if st.button("Remove", key=f"rem_{i}"):
                    st.session_state.sources.pop(i)
                    st.experimental_rerun()
        if st.button("Clear all"):
            st.session_state.sources = []
            st.session_state.corpus = ""
            st.experimental_rerun()

# ---------- Tab 4: Video Overview Script & Storyboard ----------
with tab_video:
    st.header("🎬 Video Overview Script & Storyboard")
    if not st.session_state.corpus:
        st.info("Add content first.")
    else:
        if st.button("Generate script"):
            with st.spinner("Writing script…"):
                script = ask_groq(
                    "Based on the provided corpus, write a 3‑minute video script "
                    "(introduction, 3 main points, conclusion). Include timestamps "
                    "for each section. Keep it concise.",
                    max_chunks=5
                )
            st.session_state.script = script
            st.success("Script generated")

        if st.button("Generate storyboard"):
            if "script" not in st.session_state:
                st.warning("Generate script first.")
            else:
                with st.spinner("Creating storyboard…"):
                    storyboard = ask_groq(
                        "Turn the following script into a visual storyboard with three columns: "
                        "Slide #, Visual description, Narration text. Keep it concise.\n\n"
                        f"{st.session_state.script}",
                        max_chunks=5
                    )
                st.session_state.storyboard = storyboard
                st.success("Storyboard generated")

        # Display results
        st.subheader("Script")
        if "script" in st.session_state:
            st.write(st.session_state.script)
            st.download_button("Download script", st.session_state.script, "script.txt")

        st.subheader("Storyboard")
        if "storyboard" in st.session_state:
            st.markdown(st.session_state.storyboard)
            st.download_button("Download storyboard", st.session_state.storyboard, "storyboard.md")
