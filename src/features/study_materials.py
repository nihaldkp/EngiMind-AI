import hashlib
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from src.features.document_analyzer import (
    DocumentExtractionError,
    extract_pdf_text,
)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 10
MAX_EXTRACTED_CHARS = 200000


def safe_filename(original_name: str, digest: str) -> str:
    name = Path(original_name or "document").name
    suffix = Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name).stem).strip("-.")
    stem = stem[:80] or "document"
    return f"{digest[:12]}-{stem}{suffix}"


def extract_docx_text(file_obj) -> str:
    try:
        with zipfile.ZipFile(file_obj) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise DocumentExtractionError(
                    "The DOCX file does not contain readable document text."
                )
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except DocumentExtractionError:
        raise
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError, OSError) as exc:
        raise DocumentExtractionError(f"Could not read the DOCX file: {exc}") from exc

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(f"{namespace}p"):
        text = "".join(
            node.text or ""
            for node in paragraph.iter(f"{namespace}t")
        )
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs).strip()


def extract_txt_text(file_obj) -> str:
    try:
        data = file_obj.read()
        if isinstance(data, str):
            text = data
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252", errors="replace")
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read the TXT file: {exc}") from exc
    return text.strip()


def extract_document_text(file_obj, filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            "Unsupported file type. Upload a PDF, DOCX, or TXT document."
        )

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    if suffix == ".pdf":
        text = extract_pdf_text(file_obj)
    elif suffix == ".docx":
        text = extract_docx_text(file_obj)
    else:
        text = extract_txt_text(file_obj)

    text = text.strip()
    if not text:
        raise DocumentExtractionError(
            "No text could be extracted. The document may be empty or scanned."
        )
    if len(text) > MAX_EXTRACTED_CHARS:
        text = text[:MAX_EXTRACTED_CHARS]
    return text


def process_uploaded_document(uploaded_file, storage_dir: Path, existing: list[dict]) -> dict:
    name = getattr(uploaded_file, "name", "") or ""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            "Unsupported file type. Upload a PDF, DOCX, or TXT document."
        )

    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not data:
        raise DocumentExtractionError("The uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DocumentExtractionError(
            f"The document exceeds the {MAX_FILE_SIZE_MB} MB upload limit."
        )

    digest = hashlib.sha256(data).hexdigest()
    for item in existing:
        if item.get("sha256") == digest:
            return {"duplicate": True, "document": item}

    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    stored_name = safe_filename(name, digest)
    stored_path = storage_dir / stored_name
    stored_path.write_bytes(data)

    try:
        text = extract_document_text(io.BytesIO(data), name)
    except DocumentExtractionError:
        stored_path.unlink(missing_ok=True)
        raise

    return {
        "duplicate": False,
        "document": {
            "id": digest,
            "name": name,
            "type": suffix.lstrip(".").upper(),
            "sha256": digest,
            "size": len(data),
            "text": text,
            "status": "Ready",
            "stored_name": stored_name,
        },
    }


def remove_document(document_id: str, documents: list[dict], storage_dir: Path) -> list[dict]:
    remaining = []
    for document in documents:
        if document.get("id") == document_id:
            stored_name = document.get("stored_name")
            if stored_name:
                stored_path = Path(storage_dir) / stored_name
                if stored_path.resolve().parent == Path(storage_dir).resolve() and stored_path.exists():
                    stored_path.unlink()
        else:
            remaining.append(document)
    return remaining


def chunk_text(text: str, chunk_chars: int = 1800, overlap_chars: int = 200) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap_chars
    return chunks


def retrieve_relevant_text(documents: list[dict], query: str = "", max_chars: int = 12000) -> str:
    if not documents:
        return ""

    query_terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z0-9_]+", query)
        if len(term) >= 3
    }
    ranked_chunks = []
    for document in documents:
        text = document.get("text", "")
        for index, chunk in enumerate(chunk_text(text)):
            score = 0
            chunk_lower = chunk.lower()
            for term in query_terms:
                if term in chunk_lower:
                    score += 2
            if not query_terms:
                score = 1
            ranked_chunks.append((score, document.get("name", "Document"), index, chunk))

    ranked_chunks.sort(key=lambda item: (-item[0], item[1], item[2]))
    pieces = []
    used = 0
    for _, name, _, chunk in ranked_chunks:
        piece = f"[Source: {name}]\n{chunk}"
        if used + len(piece) > max_chars:
            remaining = max_chars - used
            if remaining > 200:
                pieces.append(piece[:remaining])
            break
        pieces.append(piece)
        used += len(piece) + 2
    return "\n\n".join(pieces).strip()


def selected_material_context(
    documents: list[dict],
    selected_ids: list[str],
    query: str = "",
    max_chars: int = 12000,
) -> str:
    selected = set(selected_ids)
    ready_documents = [
        document
        for document in documents
        if document.get("id") in selected and document.get("status") == "Ready"
    ]
    return retrieve_relevant_text(ready_documents, query, max_chars)


def grounded_answer_prompt(question: str, context: str) -> str:
    return (
        "Answer only from the uploaded study materials supplied below.\n"
        "If the answer is not present or cannot be supported by the materials, "
        "say exactly: \"The uploaded documents do not contain enough information "
        "to answer this question.\" Do not invent citations or unsupported facts.\n"
        f"Question: {question.strip()}\n\n"
        f"Uploaded material:\n{context}"
    )


def answer_grounded_question(engine, question: str, context: str) -> dict:
    if not context:
        raise ValueError("Select at least one document with extracted text.")
    return engine.generate(grounded_answer_prompt(question, context), "document")
