import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from config import settings
from src.ai.ai_engine import AIEngine
from src.ai.gemini_provider import GeminiProvider
from src.ai.prompt_templates import document_prompt
from src.ai.request_limiter import GeminiRequestLimitError
from src.features.code_assistant import generate_code_help
from src.features.flashcards import generate_flashcards
from src.features.notes_generator import generate_notes
from src.features.numerical_solver import generate_numerical_solution
from src.features.quiz_generator import generate_quiz
from src.features.study_assistant import generate_study_answer


class MockGeminiError(Exception):
    def __init__(self, message, status_code=None, code=None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def configured_gemini_provider():
    provider = GeminiProvider("test-gemini-key", "gemini-3.8-flash", 17)
    provider._client = Mock()
    return provider


def test_gemini_provider_uses_configured_model_and_parses_text():
    provider = configured_gemini_provider()
    provider._client.models.generate_content.return_value = SimpleNamespace(
        text="  Actual response  "
    )

    answer = provider.generate("Explain a signal.")

    assert answer == "Actual response"
    provider._client.models.generate_content.assert_called_once_with(
        model="gemini-3.8-flash",
        contents="Explain a signal.",
    )


def test_gemini_provider_configures_timeout(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(gemini_module.genai, "Client", factory)

    provider = GeminiProvider("test-key", "gemini-3.8-flash", 17)

    options = factory.call_args.kwargs["http_options"]
    assert options.timeout == 17000
    assert provider.is_configured


def test_gemini_provider_retries_503_then_succeeds(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = [
        MockGeminiError("503 UNAVAILABLE", status_code=503, code="UNAVAILABLE"),
        SimpleNamespace(text="Recovered response"),
    ]
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)
    monkeypatch.setattr(gemini_module.random, "uniform", Mock(return_value=0.25))

    answer = provider.generate("Explain a signal.")

    assert answer == "Recovered response"
    assert provider._client.models.generate_content.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_gemini_provider_stops_after_three_503_errors(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = MockGeminiError(
        "503 UNAVAILABLE", status_code=503, code="UNAVAILABLE"
    )
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)
    jitter = Mock(side_effect=[0.25, 0.5])
    monkeypatch.setattr(gemini_module.random, "uniform", jitter)

    with pytest.raises(RuntimeError, match="temporary error \\(HTTP 503\\) after 3"):
        provider.generate("Explain a signal.")

    assert provider._client.models.generate_content.call_count == 3
    assert sleep.call_args_list == [
        call(0.25),
        call(0.5),
    ]
    assert jitter.call_args_list == [call(0.0, 0.5), call(0.0, 1.0)]


@pytest.mark.parametrize(
    ("status_code", "code", "message", "expected_error"),
    [
        (
            401,
            "UNAUTHENTICATED",
            "401 authentication failed",
            "Gemini authentication or access was denied (HTTP 401). "
            "Check the configured API key, API access, and project restrictions.",
        ),
        (
            429,
            "RESOURCE_EXHAUSTED",
            "429 quota exhausted",
            "Gemini rate limit reached (HTTP 429). No automatic retry was made. "
            "Please wait for the countdown before trying again.",
        ),
        (
            403,
            "PERMISSION_DENIED",
            "403 access denied",
            "Gemini authentication or access was denied (HTTP 403). "
            "Check the configured API key, API access, and project restrictions.",
        ),
    ],
)
def test_gemini_provider_does_not_retry_auth_or_quota_errors(
    monkeypatch, status_code, code, message, expected_error
):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = MockGeminiError(
        message, status_code=status_code, code=code
    )
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)

    with pytest.raises(RuntimeError) as error:
        provider.generate("Explain a signal.")

    assert str(error.value) == expected_error
    assert provider._client.models.generate_content.call_count == 1
    sleep.assert_not_called()
    if status_code == 429:
        assert isinstance(error.value, GeminiRequestLimitError)
        assert error.value.wait_seconds == 60.0


def test_gemini_provider_respects_retry_after_header(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    unavailable = MockGeminiError(
        "503 UNAVAILABLE", status_code=503, code="UNAVAILABLE"
    )
    unavailable.response = SimpleNamespace(
        status_code=503,
        headers={"retry-after": "2"},
    )
    provider._client.models.generate_content.side_effect = [
        unavailable,
        SimpleNamespace(text="Recovered response"),
    ]
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)
    monkeypatch.setattr(gemini_module.random, "uniform", Mock(return_value=0.25))

    assert provider.generate("Explain a signal.") == "Recovered response"

    sleep.assert_called_once_with(2.0)
    assert provider._client.models.generate_content.call_count == 2


def test_gemini_provider_does_not_retry_429_and_shares_retry_after(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    limiter = Mock()
    provider = GeminiProvider(
        "test-key",
        "gemini-3.8-flash",
        request_limiter=limiter,
    )
    provider._client = Mock()
    rate_limited = MockGeminiError(
        "429 RESOURCE_EXHAUSTED", status_code=429, code="RESOURCE_EXHAUSTED"
    )
    rate_limited.response = SimpleNamespace(
        status_code=429,
        headers={"Retry-After": "12"},
    )
    provider._client.models.generate_content.side_effect = rate_limited
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)

    with pytest.raises(GeminiRequestLimitError) as error:
        provider.generate("Explain a signal.")

    assert error.value.wait_seconds == 12.0
    provider._client.models.generate_content.assert_called_once()
    limiter.acquire.assert_called_once()
    limiter.set_cooldown.assert_called_once_with(12.0)
    sleep.assert_not_called()


def test_gemini_provider_does_not_cool_down_for_daily_quota_errors():
    limiter = Mock()
    provider = GeminiProvider(
        "test-key",
        "gemini-3.8-flash",
        request_limiter=limiter,
    )
    provider._client = Mock()
    provider._client.models.generate_content.side_effect = MockGeminiError(
        "429 daily quota exhausted",
        status_code=429,
        code="RESOURCE_EXHAUSTED",
    )

    with pytest.raises(GeminiRequestLimitError) as error:
        provider.generate("Explain a signal.")

    assert error.value.wait_seconds == 0.0
    assert "daily quota limit" in str(error.value)
    provider._client.models.generate_content.assert_called_once()
    limiter.set_cooldown.assert_not_called()


def test_gemini_provider_reserves_a_slot_for_each_transient_retry(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    limiter = Mock()
    provider = GeminiProvider(
        "test-key",
        "gemini-3.8-flash",
        request_limiter=limiter,
    )
    provider._client = Mock()
    provider._client.models.generate_content.side_effect = [
        MockGeminiError("503 UNAVAILABLE", status_code=503, code="UNAVAILABLE"),
        SimpleNamespace(text="Recovered response"),
    ]
    monkeypatch.setattr(gemini_module.time, "sleep", Mock())
    monkeypatch.setattr(gemini_module.random, "uniform", Mock(return_value=0.0))

    assert provider.generate("Explain a signal.") == "Recovered response"

    assert provider._client.models.generate_content.call_count == 2
    assert limiter.acquire.call_count == 2


def test_gemini_provider_reads_retry_after_from_genai_server_error():
    from google.genai.errors import ServerError

    provider = configured_gemini_provider()
    response = SimpleNamespace(
        status_code=503,
        headers={"Retry-After": "3"},
    )
    error = ServerError(
        503,
        {"error": {"status": "UNAVAILABLE", "message": "Service unavailable"}},
        response,
    )

    assert provider._status_code(error) == 503
    assert provider._is_retryable_error(error)
    assert provider._retry_after_seconds(error) == 3.0


def test_gemini_provider_defers_long_retry_after_without_extra_requests(
    monkeypatch,
):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    unavailable = MockGeminiError(
        "503 UNAVAILABLE", status_code=503, code="UNAVAILABLE"
    )
    unavailable.response = SimpleNamespace(
        status_code=503,
        headers={"Retry-After": "60"},
    )
    provider._client.models.generate_content.side_effect = unavailable
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="retry delay of at least 60 seconds"):
        provider.generate("Explain a signal.")

    assert provider._client.models.generate_content.call_count == 1
    sleep.assert_not_called()


def test_gemini_provider_retries_network_timeouts(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = [
        TimeoutError("connection timed out"),
        SimpleNamespace(text="Recovered response"),
    ]
    sleep = Mock()
    monkeypatch.setattr(gemini_module.time, "sleep", sleep)
    monkeypatch.setattr(gemini_module.random, "uniform", Mock(return_value=0.25))

    assert provider.generate("Explain a signal.") == "Recovered response"

    assert provider._client.models.generate_content.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_gemini_provider_explains_network_failure_after_retry_limit(monkeypatch):
    import src.ai.gemini_provider as gemini_module

    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = TimeoutError(
        "connection timed out"
    )
    monkeypatch.setattr(gemini_module.time, "sleep", Mock())
    monkeypatch.setattr(gemini_module.random, "uniform", Mock(return_value=0.25))

    with pytest.raises(RuntimeError, match="Gemini network request failed after 3"):
        provider.generate("Explain a signal.")

    assert provider._client.models.generate_content.call_count == 3


def test_gemini_provider_rejects_empty_response():
    provider = configured_gemini_provider()
    provider._client.models.generate_content.return_value = SimpleNamespace(text=" ")

    with pytest.raises(RuntimeError, match="empty response"):
        provider.generate("Question")


def test_gemini_provider_error_redacts_credentials():
    provider = GeminiProvider("test-gemini-key", "gemini-3.8-flash")
    provider._client = Mock()
    provider._client.models.generate_content.side_effect = Exception(
        "request failed with test-gemini-key"
    )

    with pytest.raises(RuntimeError) as error:
        provider.generate("Question")
    assert "test-gemini-key" not in str(error.value)


def test_gemini_provider_error_redacts_key_shaped_tokens():
    provider = GeminiProvider("configured-key", "gemini-3.8-flash")
    provider._client = Mock()
    provider._client.models.generate_content.side_effect = Exception(
        "Invalid API key: AQ.secret-token-value"
    )

    with pytest.raises(RuntimeError) as error:
        provider.generate("Question")
    assert "AQ.secret-token-value" not in str(error.value)
    assert "[credential redacted]" in str(error.value)


def test_engine_is_gemini_only(monkeypatch):
    monkeypatch.setattr(settings, "AI_PROVIDER", "openai")

    with pytest.raises(RuntimeError, match="Gemini as its only AI provider"):
        AIEngine()


def test_missing_gemini_key_is_an_error_not_a_fallback(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    engine = AIEngine()

    with pytest.raises(RuntimeError, match="Set GEMINI_API_KEY"):
        engine.generate("Answer this")


def test_gemini_live_errors_are_not_replaced_with_alternate_output():
    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = RuntimeError("mock failure")
    engine = AIEngine(provider)

    with pytest.raises(RuntimeError, match="mock failure"):
        engine.generate("Answer this")


def test_all_ai_feature_services_route_through_gemini():
    provider = configured_gemini_provider()
    provider._client.models.generate_content.side_effect = [
        SimpleNamespace(text="study answer"),
        SimpleNamespace(text="numerical answer"),
        SimpleNamespace(text="notes answer"),
        SimpleNamespace(text=json.dumps({"questions": [{
            "question": "Select the correct answer.",
            "type": "multiple_choice",
            "options": {"A": "Correct", "B": "No", "C": "No", "D": "No"},
            "answer": "A",
            "explanation": "Mock explanation",
        }]})),
        SimpleNamespace(text='{"cards":[{"question":"Q","answer":"A"}]}'),
        SimpleNamespace(text="code answer"),
        SimpleNamespace(text="document answer"),
        SimpleNamespace(text="prompt studio answer"),
    ]
    engine = AIEngine(provider)

    assert generate_study_answer(
        engine, "DSP", "Beginner", "Simple", "Explain sampling.", []
    )["text"] == "study answer"
    assert generate_numerical_solution(
        engine, "DSP", "Find the signal frequency."
    )["text"] == "numerical answer"
    assert generate_notes(
        engine, "DSP", "Sampling theorem", "Short notes"
    )["text"] == "notes answer"
    assert generate_quiz(
        engine, "DSP", "Sampling", "MCQ", "Beginner", 1
    )["mode"] == "live"
    assert generate_flashcards(engine, "Sampling")["mode"] == "live"
    assert generate_code_help(
        engine, "Python", "Explain code", "print(2)"
    )["text"] == "code answer"
    assert engine.generate(
        document_prompt("Document excerpt", "Summarize"), "document"
    )["text"] == "document answer"
    assert engine.generate("Compare prompt variants", "study")["text"] == "prompt studio answer"

    assert provider._client.models.generate_content.call_count == 8
    assert all(
        call.kwargs["model"] == "gemini-3.8-flash"
        for call in provider._client.models.generate_content.call_args_list
    )
