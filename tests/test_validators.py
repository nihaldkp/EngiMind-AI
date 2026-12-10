import pytest
from src.utils.validators import validate_text, validate_pdf

def test_validate_text_accepts_valid_text():
    assert validate_text("  Ohm's law  ", "Question") == "Ohm's law"

def test_validate_text_rejects_short_text():
    with pytest.raises(ValueError):
        validate_text("x")

class FakeUpload:
    name = "notes.pdf"
    size = 1024

def test_validate_pdf_accepts_small_pdf():
    validate_pdf(FakeUpload())

def test_validate_pdf_rejects_wrong_extension():
    file = FakeUpload()
    file.name = "notes.txt"
    with pytest.raises(ValueError):
        validate_pdf(file)

def test_validate_pdf_uses_configured_limit():
    file = FakeUpload()
    file.size = 2 * 1024 * 1024
    validate_pdf(file, max_size_mb=2)
    with pytest.raises(ValueError, match="1 MB"):
        validate_pdf(file, max_size_mb=1)
