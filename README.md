# 📓 Note AI

A NotebookLM-style research notebook built with **Streamlit** and the **Groq API** (`openai/gpt-oss-20b`).
Add your own sources, then chat with them, generate study material, and plan a video overview, with every answer grounded in and cited to your sources.

## Features

| Tab | What it does |
|---|---|
| **💬 Chat & Guide** | Notebook guide (summary, key topics, clickable starter questions) and a streaming chat that cites the exact passages used. Save any answer to notes. |
| **🎛️ Studio** | One-click briefing doc, study guide, FAQ, timeline, audio-overview podcast script, mind map (rendered graph), interactive quiz with scoring, flashcards, and custom outputs. Notes panel, with "Turn notes into a source". Download everything as Markdown. |
| **📚 Sources** | Add PDF, DOCX, TXT/MD, website URLs, YouTube transcripts and pasted text. Switch sources on/off, per-source summaries, previews, duplicate detection. |
| **🎬 Video Overview** | Script and scene-by-scene storyboard (visual, camera, on-screen text, narration, B-roll, sound) in 5 formats, with a length check at 150 wpm. Export as Markdown, CSV or JSON. |

Sidebar: reasoning effort, context budget, response length, notebook export/import (JSON), reset.

## How it works

1. Sources are extracted, cleaned and split into ~1,200-character overlapping passages.
2. **Chat** retrieves the most relevant passages with TF-IDF (scikit-learn); vague questions fall back to a balanced sample of all sources.
3. **Studio, Guide and Video** use an even sample across all active sources, sized by the context budget.
4. Passages are numbered and sent to `openai/gpt-oss-20b` on Groq with strict grounding instructions; citations like `[3]` map back to the passage.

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
- **Coverage:** Studio outputs read a balanced sample of your sources, not every word of very large notebooks. Raise the context budget (paid tiers) for fuller coverage.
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
