from src.features.quiz_generator import calculate_score
from src.features.flashcards import generate_flashcards
from src.ai.ai_engine import AIEngine
from src.features.document_analyzer import DocumentExtractionError, extract_pdf_text
from src.features.quiz_generator import parse_quiz_questions
import pytest

class MockProvider:
    def __init__(self):
        self._client = object()

    def generate(self, prompt):
        return "Mocked AI response"

def test_quiz_score():
    score, total = calculate_score({"q1": "A", "q2": "C"}, {"q1": "A", "q2": "B"})
    assert (score, total) == (1, 2)

def test_ai_engine_uses_mock_provider():
    provider = MockProvider()
    provider.generate = lambda prompt: "Mocked AI response"
    engine = AIEngine(provider)
    result = engine.generate("Test prompt", "study")
    assert result == {"text": "Mocked AI response", "mode": "live"}

def test_live_ai_errors_are_not_replaced_with_alternate_answers():
    provider = MockProvider()
    provider.generate = lambda prompt: (_ for _ in ()).throw(RuntimeError("API failed"))
    with pytest.raises(RuntimeError, match="API failed"):
        AIEngine(provider).generate("Test prompt")

def test_quiz_response_parsing_hides_answer_in_question_data():
    response = """{"questions":[{"question":"Which is true?","type":"multiple_choice",
    "options":{"A":"Correct","B":"No","C":"No","D":"No"},
    "answer":"A","explanation":"Explanation"}]}"""
    questions = parse_quiz_questions(response, 1)
    assert questions[0]["answer"] == "A. Correct"
    assert questions[0]["objective"] is True

def test_quiz_parser_rejects_malformed_live_response():
    with pytest.raises(ValueError, match="valid JSON"):
        parse_quiz_questions("Not JSON", 1)

def test_live_flashcards_are_parsed_from_mocked_ai():
    provider = MockProvider()
    provider.generate = lambda prompt: '{"cards":[{"question":"Q","answer":"A"}]}'
    result = generate_flashcards(AIEngine(provider), "DSP")
    assert result["mode"] == "live"
    assert result["cards"] == [{"question": "Q", "answer": "A"}]

def test_pdf_extraction_rejects_malformed_document():
    from io import BytesIO
    with pytest.raises(DocumentExtractionError):
        extract_pdf_text(BytesIO(b"not a pdf"))

def test_pdf_extraction_reads_text_from_a_pdf():
    from io import BytesIO
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.text(0.1, 0.5, "Engineering Study Text")
    document = BytesIO()
    figure.savefig(document, format="pdf")
    plt.close(figure)
    document.seek(0)
    assert "Engineering Study Text" in extract_pdf_text(document)
