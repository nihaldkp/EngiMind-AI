import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.ai.ai_engine import AIEngine
from src.ai.gemini_provider import GeminiProvider
from src.features.document_analyzer import DocumentExtractionError
from src.features.study_materials import (
    answer_grounded_question,
    chunk_text,
    extract_docx_text,
    extract_document_text,
    grounded_answer_prompt,
    process_uploaded_document,
    remove_document,
    retrieve_relevant_text,
    selected_material_context,
)


class FakeUpload:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def make_docx_bytes(paragraphs):
    output = io.BytesIO()
    paragraphs_xml = "".join(
        f'<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>'
        for paragraph in paragraphs
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paragraphs_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
    return output.getvalue()


def test_txt_extraction():
    text = extract_document_text(io.BytesIO("  Ohm's law is V = IR  ".encode("utf-8")), "notes.txt")
    assert text == "Ohm's law is V = IR"


def test_docx_extraction():
    data = make_docx_bytes(["Sampling theorem", "A sampled signal needs sufficient bandwidth."])
    text = extract_docx_text(io.BytesIO(data))
    assert "Sampling theorem" in text
    assert "sufficient bandwidth" in text


def test_pdf_extraction():
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.text(0.1, 0.5, "Nyquist sampling theorem")
    pdf = io.BytesIO()
    figure.savefig(pdf, format="pdf")
    plt.close(figure)
    pdf.seek(0)

    text = extract_document_text(pdf, "sampling.pdf")
    assert "Nyquist sampling theorem" in text


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.txt", b"", "empty"),
        ("broken.docx", b"not a zip", "Could not read the DOCX"),
        ("broken.pdf", b"not a pdf", "Could not read the PDF"),
        ("notes.rtf", b"unsupported", "Unsupported file type"),
    ],
)
def test_empty_corrupted_and_unsupported_documents(name, data, message):
    with pytest.raises(DocumentExtractionError, match=message):
        extract_document_text(io.BytesIO(data), name)


def test_multiple_uploads_duplicate_detection_and_removal(tmp_path):
    first = FakeUpload("fourier.txt", b"Fourier series coefficients")
    second = FakeUpload("second.txt", b"A digital filter improves a signal")
    documents = []

    first_result = process_uploaded_document(first, tmp_path, documents)
    documents.append(first_result["document"])
    duplicate_result = process_uploaded_document(
        FakeUpload("copy.txt", b"Fourier series coefficients"),
        tmp_path,
        documents,
    )
    second_result = process_uploaded_document(second, tmp_path, documents)
    documents.append(second_result["document"])

    assert first_result["duplicate"] is False
    assert duplicate_result["duplicate"] is True
    assert len(documents) == 2
    assert len(list(tmp_path.iterdir())) == 2

    remaining = remove_document(first_result["document"]["id"], documents, tmp_path)
    assert len(remaining) == 1
    assert not any(item["id"] == first_result["document"]["id"] for item in remaining)


def test_safe_filename_rejects_path_components():
    from src.features.study_materials import safe_filename

    safe = safe_filename("../../unsafe name.pdf", "abcdef123456")
    assert "/" not in safe
    assert "\\" not in safe
    assert safe.startswith("abcdef123456-")


def test_chunking_and_relevant_context_retrieval():
    text = "Filters remove noise.\n" + ("The Nyquist theorem defines sampling conditions. " * 30)
    chunks = chunk_text(text, chunk_chars=300, overlap_chars=50)
    assert len(chunks) > 1

    documents = [{"name": "signals.txt", "text": text}]
    context = retrieve_relevant_text(documents, "Nyquist sampling", max_chars=500)
    assert "Nyquist" in context
    assert "Source: signals.txt" in context


def test_grounded_prompt_requires_missing_information_disclosure():
    prompt = grounded_answer_prompt(
        "What is the transistor count?",
        "[Source: circuits.txt]\nA resistor limits current.",
    )
    assert "uploaded study materials" in prompt
    assert "do not contain enough information" in prompt
    assert "Do not invent citations" in prompt


def test_selected_material_answer_sends_only_ready_selected_text_to_engine():
    provider = GeminiProvider("test-key", "gemini-3.8-flash")
    provider._client = Mock()
    provider._client.models.generate_content.return_value = SimpleNamespace(
        text="Grounded answer"
    )
    engine = AIEngine(provider)
    documents = [
        {
            "id": "selected",
            "name": "signals.txt",
            "status": "Ready",
            "text": "The Nyquist theorem sets a minimum sampling rate.",
        },
        {
            "id": "unselected",
            "name": "other.txt",
            "status": "Ready",
            "text": "Unselected confidential course text.",
        },
        {
            "id": "unprocessed",
            "name": "scan.pdf",
            "status": "Extraction failed",
            "text": "Text from an unavailable extraction.",
        },
    ]

    context = selected_material_context(documents, ["selected"], "Nyquist sampling")
    result = answer_grounded_question(
        engine,
        "What rate does the theorem require?",
        context,
    )

    assert result == {"text": "Grounded answer", "mode": "live"}
    provider._client.models.generate_content.assert_called_once()
    request = provider._client.models.generate_content.call_args.kwargs
    assert request["model"] == "gemini-3.8-flash"
    prompt = request["contents"]
    assert "The Nyquist theorem sets a minimum sampling rate." in prompt
    assert "Source: signals.txt" in prompt
    assert "Unselected confidential course text" not in prompt
    assert "unavailable extraction" not in prompt
    assert "uploaded documents do not contain enough information" in prompt


def test_grounded_question_does_not_call_engine_without_extracted_context():
    from unittest.mock import Mock

    engine = Mock()

    with pytest.raises(ValueError, match="Select at least one document"):
        answer_grounded_question(engine, "What does this document say?", "")

    engine.generate.assert_not_called()
