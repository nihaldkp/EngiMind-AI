from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import random
import re
import time

from google import genai
from google.genai import types

from .request_limiter import GeminiRequestLimitError, GeminiRequestLimiter


class GeminiProvider:
    MAX_ATTEMPTS = 3
    RETRY_BASE_DELAY_SECONDS = 0.5
    MAX_RETRY_DELAY_SECONDS = 5.0
    MAX_RETRY_AFTER_SECONDS = 30.0
    RATE_LIMIT_FALLBACK_COOLDOWN_SECONDS = 60.0
    RETRYABLE_STATUS_CODES = {500, 502, 503, 504}
    RATE_LIMIT_MARKERS = (
        "RATE_LIMIT",
        "RATE LIMIT",
        "RESOURCE_EXHAUSTED",
        "QUOTA",
        "BILLING",
        "DAILY_LIMIT",
        "PER_DAY",
    )

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: int = 30,
        request_limiter: GeminiRequestLimiter | None = None,
    ):
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.request_limiter = request_limiter
        self._client = (
            genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
            )
            if api_key
            else None
        )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _status_code(self, exc: Exception) -> int | None:
        response = getattr(exc, "response", None)
        status_code = getattr(exc, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "code", None)
        try:
            return int(status_code) if status_code is not None else None
        except (TypeError, ValueError):
            return None

    def _error_markers(self, exc: Exception) -> str:
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None)
        return f"{code} {status} {exc}".upper()

    def _is_auth_error(self, exc: Exception) -> bool:
        markers = self._error_markers(exc)
        return (
            self._status_code(exc) in {401, 403}
            or "UNAUTHENTICATED" in markers
            or "PERMISSION_DENIED" in markers
        )

    def _is_quota_error(self, exc: Exception) -> bool:
        markers = self._error_markers(exc)
        return (
            self._status_code(exc) == 429
            or any(marker in markers for marker in self.RATE_LIMIT_MARKERS)
        )

    def _is_daily_limit_error(self, exc: Exception) -> bool:
        markers = self._error_markers(exc)
        return any(marker in markers for marker in ("DAILY", "PER_DAY", "RPD"))

    def _is_network_error(self, exc: Exception) -> bool:
        if isinstance(exc, (ConnectionError, OSError, TimeoutError)):
            return True
        return any(
            any(
                marker in cls.__name__.lower()
                for marker in ("timeout", "connection", "network", "connecterror")
            )
            for cls in type(exc).__mro__
        )

    def _is_retryable_error(self, exc: Exception) -> bool:
        if self._is_quota_error(exc) or self._is_auth_error(exc):
            return False

        status_code = self._status_code(exc)
        if status_code is not None:
            return status_code in self.RETRYABLE_STATUS_CODES

        markers = self._error_markers(exc)
        if any(
            marker in markers
            for marker in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED")
        ):
            return True
        return self._is_network_error(exc)

    def _retry_after_seconds(self, exc: Exception) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None:
            return None

        value = headers.get("Retry-After", headers.get("retry-after"))
        if value is None:
            return None
        try:
            delay = float(value)
            return max(0.0, delay) if math.isfinite(delay) else None
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_at - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                return None

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        backoff_ceiling = min(
            self.RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1)),
            self.MAX_RETRY_DELAY_SECONDS,
        )
        delay = random.uniform(0.0, backoff_ceiling)
        return max(delay, retry_after or 0.0)

    def _sanitize_message(self, exc: Exception) -> str:
        message = str(exc)
        if self._api_key:
            message = message.replace(self._api_key, "[redacted]")
        message = re.sub(
            r"(?i)(api[_ -]?key(?: provided)?\s*[:=]\s*)[^,\s}'\"]+",
            r"\1[credential redacted]",
            message,
        )
        message = re.sub(
            r"\b(?:AIza|AQ\.)[A-Za-z0-9._*-]{10,}",
            "[credential redacted]",
            message,
        )
        return message[:1000]

    def generate(self, prompt: str) -> str:
        if not self._client:
            raise RuntimeError("Gemini API key is not configured.")

        last_error: Exception | None = None
        attempts_made = 0
        deferred_retry_after: float | None = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            attempts_made = attempt
            if self.request_limiter is not None:
                self.request_limiter.acquire()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                text = (getattr(response, "text", "") or "").strip()
                if not text:
                    raise RuntimeError("The Gemini API returned an empty response.")
                return text
            except Exception as exc:
                last_error = exc
                if (
                    not self._is_retryable_error(exc)
                    or attempt == self.MAX_ATTEMPTS
                ):
                    break
                retry_after = self._retry_after_seconds(exc)
                if (
                    retry_after is not None
                    and retry_after > self.MAX_RETRY_AFTER_SECONDS
                ):
                    deferred_retry_after = retry_after
                    break
                time.sleep(self._retry_delay(attempt, retry_after))

        if last_error is None:
            raise RuntimeError("Gemini request failed without an error response.")

        if self._is_quota_error(last_error):
            retry_after = self._retry_after_seconds(last_error)
            status_code = self._status_code(last_error)
            if self._is_daily_limit_error(last_error):
                if retry_after is not None and retry_after > 0:
                    if self.request_limiter is not None:
                        self.request_limiter.set_cooldown(retry_after)
                    raise GeminiRequestLimitError(
                        "Gemini's daily quota limit has been reached. No automatic "
                        "retry was made. Please wait for the countdown before "
                        "trying again.",
                        retry_after,
                    ) from None
                raise GeminiRequestLimitError(
                    "Gemini's daily quota limit has been reached. No automatic "
                    "retry was made. Check the project's daily usage limit and "
                    "retry after it resets."
                ) from None

            if retry_after is None:
                retry_after = self.RATE_LIMIT_FALLBACK_COOLDOWN_SECONDS
            if retry_after > 0 and self.request_limiter is not None:
                self.request_limiter.set_cooldown(retry_after)
            if retry_after is not None:
                wait_instruction = (
                    "Please wait for the countdown before trying again."
                    if retry_after > 0
                    else "Check the project's usage limits before trying again."
                )
                raise GeminiRequestLimitError(
                    f"Gemini rate limit reached "
                    f"({f'HTTP {status_code}' if status_code else 'quota limit'}). "
                    f"No automatic retry was made. {wait_instruction}",
                    retry_after,
                ) from None

        if self._is_auth_error(last_error):
            status_code = self._status_code(last_error)
            raise RuntimeError(
                f"Gemini authentication or access was denied (HTTP {status_code}). "
                "Check the configured API key, API access, and project restrictions."
            ) from None

        status_code = self._status_code(last_error)
        if status_code in self.RETRYABLE_STATUS_CODES or (
            status_code is None
            and any(
                marker in self._error_markers(last_error)
                for marker in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED")
            )
        ):
            retry_message = ""
            if deferred_retry_after is not None:
                retry_message = (
                    f" Gemini requested a retry delay of at least "
                    f"{deferred_retry_after:g} seconds; automatic retries were "
                    "paused to avoid blocking this request."
                )
            raise RuntimeError(
                f"Gemini service returned a temporary error "
                f"(HTTP {status_code or 'UNAVAILABLE'}) after {attempts_made} "
                f"attempt(s). Please try again later.{retry_message}"
            ) from None

        if self._is_network_error(last_error):
            raise RuntimeError(
                f"Gemini network request failed after {attempts_made} attempt(s) "
                f"({type(last_error).__name__}). Check your internet connection "
                "and any firewall or proxy settings, then retry."
            ) from None

        message = self._sanitize_message(last_error)
        status_text = f", HTTP {status_code}" if status_code is not None else ""
        raise RuntimeError(
            f"Gemini request failed ({type(last_error).__name__}{status_text}): "
            f"{message}"
        ) from None
