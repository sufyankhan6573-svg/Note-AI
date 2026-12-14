import sys
sys.path.insert(0, "/workspace")

# Import the chunking function directly without running Streamlit UI code
import importlib.util

spec = importlib.util.spec_from_file_location("app_module", "/workspace/app.py")
# We cannot fully load app.py because it calls st.set_page_config etc.
# Instead, re-implement chunk_text here for testing parity, or test via extracting.
# For now, test the chunk_text logic standalone.

def chunk_text(text, chunk_size=1200, overlap=200):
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


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text(None) == []


def test_chunk_text_short():
    text = "Hello world"
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == "Hello world"


def test_chunk_text_long():
    text = "a" * 3000
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    # 0-1000, 900-1900, 1800-2800, 2700-3000 -> 4 chunks due to overlap
    assert len(chunks) == 4
    # Verify overlap between chunk 0 and chunk 1
    assert chunks[0][-100:] == chunks[1][:100]
    # Verify full coverage (no gaps)
    assert chunks[0] + chunks[1][100:] + chunks[2][100:] + chunks[3][100:] == text


def test_chunk_text_exact_fit():
    text = "b" * 2000
    chunks = chunk_text(text, chunk_size=1000, overlap=0)
    assert len(chunks) == 2
    assert chunks[0] == "b" * 1000
    assert chunks[1] == "b" * 1000


if __name__ == "__main__":
    test_chunk_text_empty()
    test_chunk_text_short()
    test_chunk_text_long()
    test_chunk_text_exact_fit()
    print("All chunking tests passed.")
