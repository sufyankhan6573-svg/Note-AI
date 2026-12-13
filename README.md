# 📓 Note AI

A NotebookLM-style research notebook built with **Streamlit** and the **Groq API** (`openai/gpt-oss-20b`).
Add your own sources, then chat with them, generate study material, and plan a video overview, with every answer grounded in and cited to your sources.

## Features

| Tab | What it does |
|---|---|
| **💬 Chat & Guide** | Notebook guide (summary, topics, clickable starter questions) and a streaming chat with page-aware citations. Answer styles (concise, detailed, explain simply, expert), one-click "Summarize everything", "Key takeaways" and "Compare sources", follow-up aware search, chat download. |
| **🎛️ Studio** | Briefing doc, study guide, FAQ, timeline, audio-overview script (with in-browser "Listen" playback), source comparison, glossary, action items, slide outline, mind map, scored quiz (size and difficulty), flashcard study mode (Got it / Again later), custom prompts, notes. Everything downloads as Markdown. |
| **📚 Sources** | PDF, DOCX, PPTX, TXT/MD, CSV, HTML files, website URLs, YouTube transcripts and pasted text. Passage search with highlights, key terms, reading time, per-source whole-document summaries, on/off switches. |
| **🎬 Video Overview** | Script and scene-by-scene storyboard with image prompts, a length check at 150 wpm, "Revise storyboard" by instruction, and exports to Markdown, CSV, JSON and **SRT subtitles**. |

Sidebar: reasoning effort, **answer language** (Urdu, Arabic, Hindi, Pashto and more), context budget, response length, notebook export/import (includes Deep Read notes).

## How it works

1. Sources are extracted, cleaned and split into ~1,200-character overlapping passages. PDF and PPTX passages keep their page or slide numbers.
2. **Specific questions** use TF-IDF search to pull the best passages and cite them with page numbers. Short follow-ups reuse the previous question for context.
3. **Broad requests** (summaries, overviews, themes, comparisons) and **every Studio output, the Guide and the Video Overview** use **Deep Read**: the app takes notes on every part of each source in parallel (3 workers, with rate-limit retries), caches those notes per source, and writes the result from notes covering the whole document. The first Deep Read of a long PDF takes a little while; later requests reuse the cache.
4. Everything goes to `openai/gpt-oss-20b` on Groq with strict grounding instructions.

## Run locally

```bash
git clone https://github.com/<you>/note-ai.git
cd note-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p .streamlit
echo 'GROQ_API_KEY = "gsk_your_key_here"' > .streamlit/secrets.toml
streamlit run app.py
```

Get a key at https://console.groq.com/keys. Add `.streamlit/secrets.toml` to `.gitignore`; never commit your key.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt` and `README.md` to a GitHub repository.
2. At https://share.streamlit.io choose **Create app**, pick the repo, branch and `app.py`.
3. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Deploy. To change the key later, use the app's **Settings → Secrets**.

## Known limits (read before you demo)

- **YouTube on cloud hosts:** YouTube often blocks transcript requests from cloud server IPs, including Streamlit Cloud. It works reliably locally. Videos without captions can't be added.
- **Scanned PDFs** have no text layer; run OCR first.
- **Rate limits:** Groq's free tier has per-minute token limits. If you see a rate-limit or "request too large" message, lower the **context budget** in the sidebar. Check your current limits in the Groq console.
- **Deep Read detail:** notes are about 250 words per part and at most 12 parts are read per request (shared across active sources), so very large notebooks are summarized at a coarser level. Switch off sources you don't need to get finer detail.
- **Audio overview** playback uses your browser's built-in voices; quality varies by device.
- **Storage:** Notebooks live in the browser session and are lost on refresh or app restart. Use **Export notebook** / **Import notebook**.
- **Retrieval** is keyword-based (TF-IDF). It is fast and free but weaker on synonyms and cross-language questions than embedding search.
- The Video Overview produces a script and storyboard, not a rendered video; the audio overview is a script, not audio.

## Project structure

```
note-ai/
├── app.py            # the whole app
├── requirements.txt  # dependencies
└── README.md
```

## License

MIT
