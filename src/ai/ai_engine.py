from config import settings
from .gemini_provider import GeminiProvider
from .request_limiter import GeminiRequestLimiter


class AIEngine:
    def __init__(self, provider=None, *, api_key=None, model=None,
                 timeout_seconds=None,
                 request_limiter: GeminiRequestLimiter | None = None):
        self.provider_name = settings.AI_PROVIDER
        if self.provider_name != "gemini":
            raise RuntimeError("This application uses Gemini as its only AI provider.")
        timeout = timeout_seconds or settings.AI_TIMEOUT_SECONDS
        configured_key = settings.GEMINI_API_KEY if api_key is None else api_key
        self.provider = provider or GeminiProvider(
            configured_key,
            model or settings.GEMINI_MODEL,
            timeout,
            request_limiter=request_limiter,
        )
        self._provider_configured = bool(
            getattr(self.provider, "is_configured", True)
        )

    @property
    def provider_configured(self) -> bool:
        return self._provider_configured

    def generate(self, prompt: str, feature: str = "study") -> dict:
        if not self._provider_configured:
            raise RuntimeError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in .env "
                "and restart the application."
            )
        return {"text": self.provider.generate(prompt), "mode": "live"}
