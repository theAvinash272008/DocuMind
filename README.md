# DocuMind

DocuMind is a document assistant for uploading PDFs, asking questions grounded in their contents, and generating summaries. It combines a lightweight browser interface with a FastAPI backend, local vector search, OCR, and Google Gemini.

**Demo:** [Watch the DocuMind demo](https://drive.google.com/file/d/1qSdfqaLHm61ZdJdW5snj4slbnNLky95x/view?usp=drivesdk)

## Architecture

```text
Browser UI (frontend/index.html)
        │ HTTP requests
        ▼
FastAPI service (backend/main.py)
   ├── PDF upload, document, summary, and chat endpoints
   ├── SQLite conversation history (backend/chat_db.py)
   └── RAG pipeline (backend/rag.py)
        ├── PyMuPDF text extraction
        ├── OpenCV + Tesseract OCR for scanned pages
        ├── Sentence Transformers embeddings (all-MiniLM-L6-v2)
        ├── Persistent ChromaDB document index
        └── Google Gemini answers and summaries
```

### Request flow

1. The browser sends a PDF to the FastAPI backend. Uploaded PDFs are stored locally, then each page is read with PyMuPDF. Pages with little extractable text go through image preprocessing and Tesseract OCR.
2. Extracted text is split into overlapping chunks. The `all-MiniLM-L6-v2` model embeds each chunk and ChromaDB stores the embedding, source filename, page, and chunk metadata in `chroma_db/`.
3. For a question, the backend embeds the query and retrieves the closest document chunks (optionally filtered to one PDF). Gemini receives the question, conversation context, and retrieved passages to produce an answer with document citations and suggested follow-up questions.
4. Summary requests extract the PDF text and ask Gemini for a short or detailed summary. Long documents are summarized in sections and then combined.
5. Conversation titles and messages are stored in a local SQLite database (`chat_history.db`).

## Project layout

- `backend/main.py` — FastAPI app and HTTP endpoints.
- `backend/rag.py` — PDF extraction/OCR, indexing, retrieval, Gemini generation, and document operations.
- `backend/chat_db.py` — SQLite conversation persistence.
- `frontend/index.html` — single-page browser interface.
- `requirements.txt` — Python dependencies.

## Run locally

Requirements: Python, Tesseract OCR, and a Gemini API key. The current OCR configuration points to `C:\Program Files\Tesseract-OCR\tesseract.exe` in `backend/main.py` and `backend/rag.py`; update those paths if Tesseract is installed elsewhere.

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your Gemini API key. Keep `.env` private; it is ignored by Git.

3. Start the API from the project root:

   ```powershell
   uvicorn backend.main:app --reload
   ```

4. Open `frontend/index.html` in a browser. The page expects the API at `http://127.0.0.1:8000`.

The sentence-transformer model may download on first run. PDFs, the ChromaDB index, and chat history are local runtime data and are excluded from Git.

## Configuration

Set `GEMINI_API_KEY` in `.env`. The backend uses the Google GenAI SDK with the `gemini-3.5-flash-lite` model. Do not commit real credentials, uploaded documents, or local databases.
