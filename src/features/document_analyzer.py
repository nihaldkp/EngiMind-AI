from pypdf import PdfReader

class DocumentExtractionError(Exception):
    pass

def extract_pdf_text(uploaded_file) -> str:
    try:
        reader = PdfReader(uploaded_file)
        if reader.is_encrypted:
            raise DocumentExtractionError("The PDF is encrypted and cannot be read.")
        chunks = []
        for page in reader.pages:
            chunks.append(page.extract_text() or "")
        text = "\n".join(chunks).strip()
        if not text:
            raise DocumentExtractionError(
                "No selectable text was found. This may be a scanned PDF and OCR is required."
            )
        return text
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read the PDF: {exc}") from exc
