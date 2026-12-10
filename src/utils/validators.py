from config.settings import MAX_UPLOAD_MB

def validate_text(value: str, label: str = "Input", min_chars: int = 3, max_chars: int = 12000) -> str:
    value = (value or "").strip()
    if len(value) < min_chars:
        raise ValueError(f"{label} must contain at least {min_chars} characters.")
    if len(value) > max_chars:
        raise ValueError(f"{label} cannot exceed {max_chars} characters.")
    return value

def validate_pdf(uploaded_file, max_size_mb: int = MAX_UPLOAD_MB) -> None:
    if uploaded_file is None:
        raise ValueError("Please upload a PDF document.")
    name = (getattr(uploaded_file, "name", "") or "").lower()
    if not name.endswith(".pdf"):
        raise ValueError("Invalid file type. Only PDF documents are supported.")
    size = getattr(uploaded_file, "size", 0)
    if size <= 0:
        raise ValueError("The uploaded PDF is empty.")
    if size > max_size_mb * 1024 * 1024:
        raise ValueError(f"The PDF exceeds the {max_size_mb} MB upload limit.")
