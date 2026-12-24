from backend.chat_db import (
    init_chat_db,
    create_conversation,
    save_message,
    get_conversations,
    get_messages,
    delete_conversation
) 
from fastapi.responses import FileResponse
from backend.rag import (
    add_pdf,
    ask_question,
    summarize_pdf,
    show_indexed_sources,
    inspect_temporary_sources,
    inspect_temporary_content,
    compare_pdf_sources,
    remove_duplicate_sources,
    list_uploaded_pdfs,
    delete_pdf,
    get_recent_documents
)
from typing import List
import traceback
import tempfile

import os
import fitz
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
load_dotenv()
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
from fastapi import FastAPI,UploadFile,File
import fitz
from fastapi import FastAPI

app = FastAPI(title="DocuMind API")
init_chat_db()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind!",
        "status": "Backend is running successfully"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}
# ==========================================
# TEXT CLEANING FUNCTION
# ==========================================

import re


def clean_text(text):

    # Remove extra spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove excessive blank lines
    text = re.sub(r'\n+', '\n', text)

    # Remove unwanted special characters
    text = re.sub(r'[^\w\s.,!?():;/%+-]', '', text)

    return text.strip()


# ==========================================
# PDF UPLOAD AND TEXT EXTRACTION
# ==========================================

@app.post("/upload")
async def upload_pdf(files: list[UploadFile] = File(...)):

    results = []

    # Create permanent PDF storage folder
    UPLOAD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "uploaded_pdfs"
    )

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    for file in files:
        saved_pdf_path = None

        try:
            # Get original filename safely
            original_filename = os.path.basename(
                file.filename.replace("\\", "/")
            )

            # Validate file extension
            if not original_filename.lower().endswith(".pdf"):
                raise ValueError(
                    f"{original_filename} is not a PDF"
                )

            # Read uploaded PDF
            content = await file.read()

            # Maximum PDF size: 10 MB
            MAX_FILE_SIZE = 10 * 1024 * 1024

            if not content:
                raise ValueError(
                    f"{original_filename} is empty"
                )

            if len(content) > MAX_FILE_SIZE:
                raise ValueError(
                    f"{original_filename} exceeds the 10 MB upload limit."
                )

            # Validate actual PDF signature
            if not content.startswith(b"%PDF-"):
                raise ValueError(
                    f"{original_filename} is not a valid PDF file"
                )

            # Check for duplicate indexed PDF
            existing_sources = list_uploaded_pdfs()

            if original_filename in existing_sources:
                raise ValueError(
                    f"{original_filename} is already uploaded."
                )

            # Save PDF permanently
            saved_pdf_path = os.path.join(
                UPLOAD_DIR,
                original_filename
            )

            if os.path.exists(saved_pdf_path):
                raise ValueError(
                    f"{original_filename} already exists in storage."
                )

            with open(saved_pdf_path, "wb") as pdf_file:
                pdf_file.write(content)

            print("SAVED PDF:", saved_pdf_path)

            # Index the permanently saved PDF
            result = add_pdf(
                saved_pdf_path,
                source_name=original_filename
            )

            # Handle indexing errors
            if result.get("status") == "error":
                os.remove(saved_pdf_path)
                saved_pdf_path = None

                results.append({
                    "filename": original_filename,
                    "status": "error",
                    "message": result["message"]
                })
                continue

            results.append({
                "filename": original_filename,
                "status": "success",
                "chunks": result["chunks"]
            })

        except Exception as e:
            traceback.print_exc()

            # Remove saved file if processing failed
            if saved_pdf_path and os.path.exists(saved_pdf_path):
                os.remove(saved_pdf_path)

            results.append({
                "filename": file.filename,
                "status": "error",
                "message": str(e)
            })

    return {
        "status": "success",
        "message": "PDF upload processing completed",
        "total_files": len(files),
        "results": results
    }

@app.get("/test-gemini")
async def test_gemini():
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="Introduce yourself in one sentence."
        )

        return {
            "status": "success",
            "response": response.text
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
@app.post("/ask")
async def ask_pdf(
    question: str,
    selected_source: str = None,
    conversation_id: int = None,
    chat_history: str = "[]"
):
    try:
        import json

        # Create a new conversation if this is a new chat
        if conversation_id is None:
            conversation_id = create_conversation(question[:50])

        # Load previous messages from SQLite
        saved_messages = get_messages(conversation_id)

        history = [
            {
                "role": message["role"],
                "content": message["content"]
            }
            for message in saved_messages
        ]

        # Keep compatibility with existing frontend history
        if not history:
            history = json.loads(chat_history)

        # Generate the answer
        result = ask_question(
            question,
            selected_source,
            history
        )

        # Save question and answer
        save_message(conversation_id, "user", question)
        save_message(conversation_id, "assistant", result["answer"])

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "question": question,
            "selected_source": selected_source,
            "answer": result["answer"],
            "sources": result["sources"],
            "follow_up_questions": result.get("follow_up_questions", [])
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
@app.get("/summarize/{filename}")
async def summarize_document(
    filename: str,
    summary_type: str = "detailed"
):
    try:
        if summary_type not in ["short", "detailed"]:
            raise HTTPException(
                status_code=400,
                detail="summary_type must be short or detailed"
            )

        uploaded_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "uploaded_pdfs"
        )

        pdf_path = os.path.join(uploaded_dir, filename)

        if not os.path.isfile(pdf_path):
            raise HTTPException(
                status_code=404,
                detail="PDF file not found"
            )

        summary = summarize_pdf(pdf_path, summary_type)

        return {
            "status": "success",
            "filename": filename,
            "summary_type": summary_type,
            "summary": summary
        }

    except HTTPException:
        raise

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )    
@app.get("/debug-sources")
def debug_sources():
    sources = show_indexed_sources()

    return {
        "status": "success",
        "sources": sources
    }
@app.get("/inspect-temporary-sources")
def inspect_temporary_sources_api():
    sources = inspect_temporary_sources()

    return {
        "status": "success",
        "temporary_sources": sources
    }
@app.get("/inspect-temporary-content")
def inspect_temporary_content_api():
    samples = inspect_temporary_content()

    return {
        "status": "success",
        "samples": samples
    }
@app.get("/compare-pdf-sources")
def compare_pdf_sources_api():
    compare_pdf_sources()

    return {
        "status": "success",
        "message": "PDF source comparison printed in terminal"
    }
@app.delete("/remove-duplicate-sources")
def remove_duplicate_sources_api():
    deleted = remove_duplicate_sources()

    return {
        "status": "success",
        "deleted_sources": deleted
    }
@app.get("/documents")
def get_documents():
    return {
        "status": "success",
        "documents": list_uploaded_pdfs()
    }
@app.get("/documents/{filename}/details")
def get_document_details(filename: str):

    UPLOAD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "uploaded_pdfs"
    )

    safe_filename = os.path.basename(filename).strip()
    pdf_path = os.path.join(UPLOAD_DIR, safe_filename)
    print("UPLOAD DIRECTORY:", UPLOAD_DIR)
    print("SAFE FILENAME:", safe_filename)
    print("PDF PATH:", pdf_path)
    print("FILE EXISTS:", os.path.isfile(pdf_path))

    if not os.path.isfile(pdf_path):
        raise HTTPException(
            status_code=404,
            detail="PDF file not found"
        )

    pdf = fitz.open(pdf_path)

    details = {
        "filename": safe_filename,
        "file_size": round(os.path.getsize(pdf_path) / 1024, 2),
        "pages": len(pdf),
        "uploaded_at": os.path.getctime(pdf_path)
    }

    pdf.close()

    return {
        "status": "success",
        "details": details
    }
@app.get("/recent-documents")
def recent_documents():
    return {
        "status": "success",
        "documents": get_recent_documents()
    }
@app.delete("/documents/{filename}")
def remove_document(filename: str):

    UPLOAD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "uploaded_pdfs"
    )

    safe_filename = os.path.basename(filename)
    pdf_path = os.path.join(UPLOAD_DIR, safe_filename)

    # Delete indexed chunks from ChromaDB
    result = delete_pdf(safe_filename)

    # Delete physical PDF file
    if os.path.isfile(pdf_path):
        os.remove(pdf_path)
        print("PDF FILE DELETED:", pdf_path)
    else:
        print("PDF FILE NOT FOUND:", pdf_path)

    return {
        "status": "success",
        "message": "PDF and indexed data deleted successfully",
        "deleted_file": safe_filename
    }
@app.get("/documents/{filename}/view")
async def view_pdf(filename: str):

    UPLOAD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "uploaded_pdfs"
    )

    safe_filename = os.path.basename(filename)
    pdf_path = os.path.join(UPLOAD_DIR, safe_filename)
    print("LOOKING FOR PDF:",pdf_path)
    print("FILE EXISTS:",os.path.isfile(pdf_path))

    if not os.path.isfile(pdf_path):
        raise HTTPException(
            status_code=404,
            detail="PDF file not found"
        )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_filename}"'
        }
    )
@app.get("/documents/{filename}/download")
async def download_pdf(filename: str):

    UPLOAD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "uploaded_pdfs"
    )

    safe_filename = os.path.basename(filename)
    pdf_path = os.path.join(UPLOAD_DIR, safe_filename)

    if not os.path.isfile(pdf_path):
        raise HTTPException(
            status_code=404,
            detail="PDF file not found"
        )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=safe_filename
    )
# ==============================
# CHAT HISTORY API ENDPOINTS
# ==============================

@app.post("/conversations")
async def create_new_conversation(title: str = "New Chat"):
    try:
        conversation_id = create_conversation(title)

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "title": title
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.get("/conversations")
async def list_conversations():
    try:
        conversations = get_conversations()

        return {
            "status": "success",
            "conversations": conversations
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.get("/conversations/{conversation_id}")
async def load_conversation(conversation_id: int):
    try:
        messages = get_messages(conversation_id)

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "messages": messages
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.delete("/conversations/{conversation_id}")
async def remove_conversation(conversation_id: int):
    try:
        delete_conversation(conversation_id)

        return {
            "status": "success",
            "message": "Conversation deleted successfully."
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
