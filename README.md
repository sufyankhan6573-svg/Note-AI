# Note AI – Google NotebookLM‑style assistant on Groq

A minimal, clean Streamlit web app that lets you upload PDFs, DOCX, TXT, web pages, or YouTube videos and then chat with a Groq‑powered LLM about that material. It also provides a **Studio** for summarisation, a **Sources** manager, and a **Video Overview** generator that creates a script and a storyboard.

## Quick start (local)

```bash
# 1️⃣ Clone & cd
git clone https://github.com/your-user/Note-AI.git
cd Note-AI

# 2️⃣ Create a virtual env (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3️⃣ Install deps
pip install -r requirements.txt

# 4️⃣ Add your Groq key
#   Create .streamlit/secrets.toml (git‑ignored) with:
echo 'GROQ_API_KEY = "your-groq-key"' > .streamlit/secrets.toml

# 5️⃣ Run
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Deployment on Streamlit Community Cloud

1. Push the repo to GitHub (include `app.py`, `requirements.txt`, `README.md`; **do not** commit `.streamlit/secrets.toml`).  
2. In Streamlit Cloud → New App → connect the GitHub repo.  
3. Under **Settings → Secrets**, add a key named `GROQ_API_KEY` and paste your Groq secret.  
4. Deploy. The app starts automatically; no further config needed.

## Features

| Tab | What you can do |
|-----|-----------------|
| **Chat & Guide** | Ask questions, get answers grounded in your uploaded material; sidebar guide. |
| **Studio** | Summarise the whole corpus, run custom prompts, export summaries. |
| **Sources** | Add/remove/preview PDFs, URLs, YouTube videos, pasted text; clear all. |
| **Video Overview Script & Storyboard** | One‑click generation of a 3‑minute video script and a markdown‑table storyboard; download both. |

## Tech stack

- **Frontend** – Streamlit (widgets: `st.tabs`, `st.chat_message`, `st.file_uploader`, `st.expander`).  
- **LLM** – Groq API (`llama3‑70b‑8192`) via the `groq` Python client.  
- **Parsing** – `pypdf`, `python‑docx`, `requests`+`beautifulsoup4`, `youtube‑transcript‑api`.  
- **Deployment** – Streamlit Community Cloud; API key stored in the Cloud **Secrets** UI.

## License

MIT – feel free to fork and adapt.
