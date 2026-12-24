import cv2
import numpy as np
import json
import time
import os
import uuid
from pathlib import Path

import chromadb
import fitz
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from dotenv import load_dotenv
from google import genai


# -----------------------------
# PATHS AND CONFIGURATION
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

pytesseract.pytesseract.tesseract_cmd = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# -----------------------------
# INITIALIZE MODELS AND DATABASE
# -----------------------------

chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = chroma_client.get_or_create_collection(
    name="documind_documents_gemini"
)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

gemini_client = genai.Client(api_key=api_key)
def generate_embeddings(texts, task_type):
    response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config={
            "task_type": task_type,
            "output_dimensionality": 768
        }
    )

    return [embedding.values for embedding in response.embeddings]


# -----------------------------
# SPLIT TEXT INTO CHUNKS
# -----------------------------

def split_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -----------------------------
# EXTRACT TEXT FROM PDF
# -----------------------------
def extract_page_text(page):
    text = page.get_text().strip()

    if len(text) < 100:
        pix = None
        image = None
        gray = None
        processed = None
        edges = None

        try:
            # Render PDF page at high resolution.
            pix = page.get_pixmap(
                matrix=fitz.Matrix(3, 3),
                alpha=False
            )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            ).reshape(
                pix.height,
                pix.width,
                pix.n
            )

            # Convert RGB image to grayscale.
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2GRAY
            )

            # Remove small image noise.
            gray = cv2.fastNlMeansDenoising(
                gray,
                None,
                10,
                7,
                21
            )

            # Detect page skew.
            edges = cv2.Canny(
                gray,
                50,
                150,
                apertureSize=3
            )

            lines = cv2.HoughLinesP(
                edges,
                1,
                np.pi / 180,
                threshold=100,
                minLineLength=max(100, pix.width // 5),
                maxLineGap=20
            )

            angles = []

            if lines is not None:
                for line in lines:
                    coordinates = np.asarray(line).reshape(-1)

                    if coordinates.size < 4:
                        continue

                    x1, y1, x2, y2 = coordinates[:4]

                    angle = np.degrees(
                        np.arctan2(
                            y2 - y1,
                            x2 - x1
                        )
                    )

                    if abs(angle) < 15:
                        angles.append(angle)

            skew_angle = 0.0

            if angles:
                skew_angle = float(np.median(angles))

            print(
                f"Detected page skew: {skew_angle:.2f} degrees"
            )

            # Correct page skew.
            if 0.3 < abs(skew_angle) < 15:
                height, width = gray.shape

                center = (
                    width // 2,
                    height // 2
                )

                rotation_matrix = cv2.getRotationMatrix2D(
                    center,
                    skew_angle,
                    1.0
                )

                gray = cv2.warpAffine(
                    gray,
                    rotation_matrix,
                    (width, height),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )

            # Create thresholded image.
            processed = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                11
            )

            # Test different OCR configurations.
            candidates = []

            for image_name, ocr_image in [
                ("Grayscale", gray),
                ("Processed", processed)
            ]:
                for psm in [4, 6, 11, 12]:
                    config = f"--oem 3 --psm {psm}"

                    try:
                      ocr_data = pytesseract.image_to_data(
                       ocr_image,
                       config=config,
                       output_type=pytesseract.Output.DICT
                      )

                      ocr_text = pytesseract.image_to_string(
                        ocr_image,
                        config=config
                      ).strip()

                    except Exception as e:
                        print(f"OCR configuration failed: {image_name}  PSM {psm}: {e}")
                        continue
                    # Count only recognized words.
                    valid_scores = []

                    for word, confidence in zip(
                        ocr_data["text"],
                        ocr_data["conf"]
                    ):
                        if word.strip():
                            try:
                                score = float(confidence)

                                if score >= 0:
                                    valid_scores.append(score)

                            except (ValueError, TypeError):
                                continue

                    word_count = len(valid_scores)

                    average_confidence = (
                        sum(valid_scores) / word_count
                        if word_count > 0
                        else 0
                    )

                    print(
                        f"{image_name} PSM {psm}: "
                        f"{word_count} words, "
                        f"confidence {average_confidence:.2f}"
                    )

                    if ocr_text and word_count > 0:
                        candidates.append({
                            "text": ocr_text,
                            "method": f"{image_name} PSM {psm}",
                            "words": word_count,
                            "confidence": average_confidence
                        })

           # Balance OCR confidence with the number of recognized words.
            if candidates:
                best_result = max(
                 candidates,
                 key=lambda item: (
                   item["confidence"] *
                   (item["words"] ** 0.5)
                 )
                )
                ocr_text = best_result["text"]

                print(
                    f"Selected OCR method: {best_result['method']}"
                )
                print("\n===== ALL OCR CANDIDATES =====")

                for candidate in candidates:
                  print(f"\nMethod: {candidate['method']}")
                  print(candidate["text"])

                print("==============================\n")

                print("\n===== RAW OCR OUTPUT =====")
                print(ocr_text)
                print("==========================\n")

                if len(ocr_text) > len(text):
                    text = ocr_text

            else:
                print(
                    f"No OCR text recognized on page {page.number + 1}"
                )

        except Exception as e:
            print(
                f"OCR failed on page {page.number + 1}: {e}"
            )

        finally:
            del pix
            del image
            del gray
            del processed
            del edges

    return text.strip()

   
def extract_full_pdf_text(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    full_text = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = extract_page_text(page)

            if text.strip():
                full_text.append(
                    f"Page {page_number}:\n{text}"
                )

    if not full_text:
        raise ValueError("No readable text found in PDF.")

    return "\n\n".join(full_text)
def summarize_pdf(pdf_path, summary_type="detailed"):

    if summary_type not in ["short", "detailed"]:
        raise ValueError("summary_type must be short or detailed")

    full_text = extract_full_pdf_text(pdf_path)

    # Small PDFs: Use a single Gemini request.
    MAX_CHARS = 25000

    length_instruction = (
        "Write a concise summary in 1-2 paragraphs or at most 5 bullet points."
        if summary_type == "short"
        else "Write a detailed and well-organized summary with headings."
    )

    def generate_summary(text, instruction):
        prompt = f"""
        You are DocuMind, an expert PDF summarization assistant.

        Summarize the following PDF accurately.

        {instruction}

        Include important topics, facts, figures, dates,
        explanations and conclusions.

        Do not invent information.

        PDF CONTENT:

        {text}
        """

        response = gemini_client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt
        )

        return response.output_text

    # Fast path for smaller PDFs.
    if len(full_text) <= MAX_CHARS:
        return generate_summary(full_text, length_instruction)

    # Large PDFs: Split text into manageable chunks.
    words = full_text.split()
    chunk_size = 4000
    chunks = [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

    chunk_summaries = []

    for index, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {index}/{len(chunks)}")

        chunk_summary = generate_summary(
            chunk,
            "Summarize the important information from this section. "
            "Preserve key facts, figures, names and conclusions."
        )

        chunk_summaries.append(chunk_summary)

    # Combine all chunk summaries into the final summary.
    combined_text = "\n\n".join(chunk_summaries)

    final_summary = generate_summary(
        combined_text,
        length_instruction
    )

    return final_summary
# -----------------------------
# ADD PDF TO DATABASE
# -----------------------------

def add_pdf(pdf_path, source_name=None):
    pdf_path = Path(pdf_path)
    source = source_name or pdf_path.name

    # Check for duplicate PDF
    existing_sources = list_uploaded_pdfs()

    if source in existing_sources:
        return {
            "status": "error",
            "message": f"{source} is already uploaded."
        }

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"\nProcessing PDF: {source}")

    BATCH_SIZE = 100

    all_chunks = []
    all_metadatas = []
    all_ids = []

    uploaded_at = time.time()
    total_chunks = 0

    def save_batch():
        nonlocal total_chunks

        if not all_chunks:
            return

        embeddings = generate_embeddings(
            all_chunks,
            task_type="RETRIEVAL_DOCUMENT"
        )

        collection.upsert(
            ids=all_ids,
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas
        )

        total_chunks += len(all_chunks)

        print(f"Saved {total_chunks} chunks so far...")

        all_chunks.clear()
        all_metadatas.clear()
        all_ids.clear()

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = extract_page_text(page)

            print(
                f"Page {page_number}: "
                f"{len(text)} characters extracted"
            )

            if not text.strip():
                continue

            chunks = split_text(text)

            for chunk_index, chunk in enumerate(chunks):
                all_chunks.append(chunk)

                all_metadatas.append({
                    "source": source,
                    "page": page_number,
                    "chunk": chunk_index,
                    "uploaded_at": uploaded_at
                })

                all_ids.append(str(uuid.uuid4()))

                if len(all_chunks) >= BATCH_SIZE:
                    save_batch()

    # Save any remaining chunks
    save_batch()

    if total_chunks == 0:
        raise ValueError(
            f"No readable text found in PDF: {source}"
        )

    print(f"Successfully indexed: {source}")
    print(f"Chunks added: {total_chunks}")
    print(f"Total chunks in database: {collection.count()}")

    return {
        "status": "success",
        "message": "PDF successfully indexed",
        "filename": source,
        "chunks": total_chunks
    }
# -----------------------------
# ASK QUESTIONS ACROSS PDFs
# -----------------------------

def ask_question(question, selected_source=None, chat_history=None):
    import time
    import re
    import json

    start_time = time.time()

    chat_history = chat_history or []

    history_context = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history[-10:]
    )

    # Find the previous assistant answer
    previous_answer = ""

    for message in reversed(chat_history):
        if message.get("role") == "assistant":
            previous_answer = message.get("content", "")
            break

    # Detect follow-up formatting instructions
    follow_up_patterns = [
        r"for\s+\d+\s*(?:marks?|m)\b",
        r"explain\s+in\s+detail",
        r"make\s+it\s+shorter",
        r"give\s+examples",
        r"in\s+simple\s+words",
        r"write\s+in\s+exam\s+format",
        r"\belaborate\b",
        r"summarize\s+that",
        r"expand\s+that",
        r"explain\s+more"
    ]

    is_follow_up = (
        bool(previous_answer)
        and any(
            re.search(pattern, question.lower())
            for pattern in follow_up_patterns
        )
    )

    retrieved_sources = {}

    # FOLLOW-UP: Reuse the previous answer.
    # Do not embed the question or retrieve PDF chunks.
    if is_follow_up:

        print("Follow-up instruction detected. Skipping PDF retrieval.")

        prompt = f"""
You are DocuMind, an intelligent AI assistant.

The user is giving a follow-up instruction about the previous answer.

PREVIOUS ASSISTANT ANSWER:
{previous_answer}

CONVERSATION HISTORY:
{history_context}

USER'S NEW INSTRUCTION:
{question}

INSTRUCTIONS:

1. Understand the user's instruction using the previous answer.

2. Preserve the original answer's information source:
- If the previous answer was General Knowledge Answer,
  continue using general knowledge.
- If it was Document-based Answer, continue using PDF information.
- If it was Combined Answer (PDF + General Knowledge),
  preserve both sources and distinguish them.

3. For mark-based questions such as "for 10m":
- Expand the previous answer into a detailed exam-style answer.
- Include an introduction, clear headings, explanations,
  relevant examples and a conclusion.
- Provide enough detail appropriate for the requested marks.

4. Preserve existing PDF citations when using PDF information.
   Never invent new citations.

5. Do not retrieve unrelated PDF information.

6. Never invent facts.

ANSWER LABEL RULES:

Begin with exactly ONE appropriate original label:

- Document-based Answer
- Combined Answer (PDF + General Knowledge)
- General Knowledge Answer
- Casual Conversation

Return exactly this format:

ANSWER:
[Your complete answer]

FOLLOW_UP_QUESTIONS:
["Question 1?", "Question 2?", "Question 3?"]

Generate exactly 3 short and relevant follow-up questions.
Return them as a valid JSON array of strings.
"""

    else:

        # NORMAL QUESTION: Generate embedding and retrieve PDF chunks
        query_embedding = generate_embeddings(
            [question],
            task_type="RETRIEVAL_QUERY"
        )[0] 

        print(
            "Embedding time:",
            round(time.time() - start_time, 2),
            "seconds"
        )

        available_sources = list_uploaded_pdfs()
        sources = available_sources

        if selected_source:
            if selected_source not in available_sources:
                return {
                    "answer": "Selected PDF was not found.",
                    "sources": [],
                    "follow_up_questions": []
                }

            sources = [selected_source]

        # Retrieve relevant PDF chunks
        context_parts = []
        source_counter = 1

        # Retrieve the most relevant chunks across all PDFs.
        query_args = {
            "query_embeddings": [query_embedding],
            "n_results": 8,
            "include": ["documents", "metadatas", "distances"]
        }

        # If a specific PDF is selected, search only that PDF.
        if selected_source:
            query_args["where"] = {"source": selected_source}

        results = collection.query(**query_args)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for document, metadata in zip(documents, metadatas):
            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")

            source_id = f"S{source_counter}"
            source_counter += 1

            retrieved_sources[source_id] = {
                "filename": source,
                "page": page
            }

            context_parts.append(
                f"[{source_id}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content:\n{document}"
            )

        context = "\n\n".join(context_parts)

        # Normal hybrid intelligence prompt
        prompt = f"""
You are DocuMind, an intelligent AI assistant with PDF
question-answering capabilities.

Your goal is to provide helpful, accurate and natural answers.

AUTOMATIC INTENT DETECTION:

1. INDEPENDENT ANSWER:
If the user explicitly requests an independent answer,
use general knowledge only. Ignore PDF context and do not cite it.

2. PDF-BASED ANSWER:
If the question can be answered using the PDF,
prioritize PDF information.

3. COMBINED ANSWER:
If the user requests additional information, best practices,
examples, recommendations or explanations beyond what the PDF
provides, combine PDF information with relevant general knowledge.

Clearly distinguish:
- Information supported by the PDF, with citations.
- Additional information from general knowledge, without citations.

4. GENERAL KNOWLEDGE ANSWER:
If the PDF does not contain the answer, use general knowledge.

5. CASUAL CONVERSATION:
Respond naturally to greetings and casual conversation.

IMPORTANT:
- Apply the user's latest instruction.
- Independent-answer requests apply only to that response.
- Return to PDF-first behaviour for the next normal question.
- Never invent information.
- Never claim general knowledge came from a PDF.

CITATION RULES:
- Cite PDF information using supplied reference IDs, such as [S1].
- Cite only passages that support the answer.
- Never invent reference IDs.
- Independent and general knowledge answers must not contain PDF citations.

ANSWER LABEL RULES:

Begin the answer with exactly ONE appropriate label:

- Document-based Answer
- Combined Answer (PDF + General Knowledge)
- General Knowledge Answer
- Casual Conversation

Choose the label according to the information actually used.

PDF CONTEXT:
{context if context else "No PDF context is available."}

CONVERSATION HISTORY:
{history_context if history_context else "No previous conversation."}

USER QUESTION:
{question}

Return exactly this format:

ANSWER:
[Your complete answer, beginning with the appropriate label]

FOLLOW_UP_QUESTIONS:
["Question 1?", "Question 2?", "Question 3?"]

Generate exactly 3 short and relevant follow-up questions.
Do not repeat the original question.
If PDF context is relevant, prefer questions about it.
Return the follow-up questions as a valid JSON array of strings.
"""

    # One Gemini API call for both tasks
    gemini_start = time.time()

    response = gemini_client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt
    )

    print(
        "Combined Gemini generation time:",
        round(time.time() - gemini_start, 2),
        "seconds"
    )

    # Extract answer and follow-up questions
    combined_text = response.output_text.strip()

    answer_match = re.search(
        r"ANSWER:\s*(.*?)\s*FOLLOW_UP_QUESTIONS:",
        combined_text,
        re.DOTALL
    )

    followup_match = re.search(
        r"FOLLOW_UP_QUESTIONS:\s*(\[.*?\])",
        combined_text,
        re.DOTALL
    )

    answer = (
        answer_match.group(1).strip()
        if answer_match
        else combined_text
    )

    follow_up_questions = []

    if followup_match:
        try:
            parsed_questions = json.loads(
                followup_match.group(1)
            )

            if isinstance(parsed_questions, list):
                follow_up_questions = [
                    q.strip()
                    for q in parsed_questions
                    if isinstance(q, str) and q.strip()
                ][:3]

        except json.JSONDecodeError:
            print("Could not parse follow-up questions.")

    # Extract only source IDs cited by Gemini
    cited_ids = set(re.findall(r"S\d+", answer))

    final_sources = []

    for source_id, source_info in retrieved_sources.items():

        if source_id in cited_ids and source_info not in final_sources:
            final_sources.append(source_info)

    # For follow-ups, preserve the previous PDF sources
    if is_follow_up and previous_answer:
        previous_source_lines = re.findall(
            r"📚 Sources\s*\n((?:.*\n?)*)",
            previous_answer
        )

        if previous_source_lines:
            for line in previous_source_lines[0].splitlines():
                match = re.match(r"\s*(.+?)\s+—\s+Page\s+(\d+)", line)

                if match:
                    source_info = {
                        "filename": match.group(1),
                        "page": int(match.group(2))
                    }

                    if source_info not in final_sources:
                        final_sources.append(source_info)

    return {
        "answer": answer,
        "sources": final_sources,
        "follow_up_questions": follow_up_questions
    }
def show_indexed_sources():
    data = collection.get(include=["metadatas"])

    sources = sorted({
        metadata["source"]
        for metadata in data["metadatas"]
        if metadata and "source" in metadata
    })

    print("\nPDF FILES IN CHROMADB:")

    for source in sources:
        print(source)
    return sources    
def inspect_temporary_sources():
    data = collection.get(include=["metadatas"])

    counts = {}

    for metadata in data["metadatas"]:
        if metadata and "source" in metadata:
            source = metadata["source"]

            if source.lower().startswith("tmp"):
                counts[source] = counts.get(source, 0) + 1

    print("\nOLD TEMPORARY PDF RECORDS:")

    for source, count in sorted(counts.items()):
        print(f"{source}: {count} chunks")

    return counts
def inspect_temporary_content():
    data = collection.get(
        include=["documents", "metadatas"]
    )

    samples = {}

    for document, metadata in zip(
        data["documents"],
        data["metadatas"]
    ):
        if metadata and "source" in metadata:
            source = metadata["source"]

            if source.lower().startswith("tmp"):
                if source not in samples:
                    samples[source] = document[:500]

    return samples
def compare_pdf_sources():
    sources = [
        "Project_A_CareerCompass.pdf",
        "tmp08sdozxa.pdf",
        "tmp2qcbwntr.pdf",
        "Project_B_SkillBridge.pdf",
        "tmpgzjjdc6n.pdf",
        "tmpevmtnjcx.pdf"
    ]

    for source in sources:
        results = collection.get(
            where={"source": source},
            include=["documents", "metadatas"]
        )

        print(f"\nSOURCE: {source}")
        print("CHUNKS:", len(results["ids"]))

        for document in results["documents"]:
            print(document[:200])
def remove_duplicate_sources():
    duplicates = [
        "tmp08sdozxa.pdf",
        "tmp2qcbwntr.pdf",
        "tmpgzjjdc6n.pdf",
        "tmpevmtnjcx.pdf"
    ]

    for source in duplicates:
        collection.delete(
            where={"source": source}
        )
        print(f"Deleted duplicate: {source}")

    return duplicates
def list_uploaded_pdfs():
    data = collection.get(include=["metadatas"])

    sources = sorted({
        metadata["source"]
        for metadata in data["metadatas"]
        if metadata and "source" in metadata
    })

    return sources  
def get_recent_documents(limit=1000):
    data = collection.get(include=["metadatas"])

    recent = {}

    for metadata in data["metadatas"]:
        if metadata and "source" in metadata:
            source = metadata["source"]
            uploaded_at = metadata.get("uploaded_at", 0)

            if source not in recent or uploaded_at > recent[source]:
                recent[source] = uploaded_at

    sorted_documents = sorted(
        recent.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {
            "filename": source,
            "uploaded_at": uploaded_at
        }
        for source, uploaded_at in sorted_documents[:limit]
    ]
def delete_pdf(source_name):
    collection.delete(where={"source": source_name})

    return {
        "status": "success",
        "deleted_file": source_name
    }
print("RECENT DOCUMENTS FUNCTION:", get_recent_documents)
