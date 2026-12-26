"""Groq LLM client using the OpenAI Python SDK against Groq's compatible API."""

from __future__ import annotations

from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from config import (
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MAX_TOKENS,
    DEFAULT_GROQ_MODEL,
    DEFAULT_GROQ_TIMEOUT_SECONDS,
    is_placeholder_api_key,
)
from models import LLMResponse


class LLMClientError(RuntimeError):
    """Base error for Groq LLM integration failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when GROQ_API_KEY is missing or still set to a placeholder."""


class LLMAuthenticationError(LLMClientError):
    """Raised when Groq rejects the provided API credentials."""


class LLMRateLimitError(LLMClientError):
    """Raised when Groq rate limits or quota errors occur."""


class LLMModelUnavailableError(LLMClientError):
    """Raised when the requested Groq model is unavailable or invalid."""


class LLMConnectionError(LLMClientError):
    """Raised on network timeouts or connectivity failures."""


class LLMEmptyResponseError(LLMClientError):
    """Raised when Groq returns an empty completion payload."""


def _validate_api_key(api_key: str | None) -> str:
    """Validate API key presence without ever printing or echoing its value."""
    if is_placeholder_api_key(api_key):
        raise MissingAPIKeyError(
            "GROQ_API_KEY is missing or set to a placeholder value. "
            "Copy `.env.example` to `.env` and set a valid GROQ_API_KEY before asking questions."
        )
    assert api_key is not None
    return api_key.strip()


class GroqLLMClient:
    """OpenAI-SDK client configured for Groq's OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_GROQ_MODEL,
        base_url: str = DEFAULT_GROQ_BASE_URL,
        timeout_seconds: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
        max_tokens: int = DEFAULT_GROQ_MAX_TOKENS,
        _client_override: Any | None = None,
    ) -> None:
        self._api_key = _validate_api_key(api_key)
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self._client = (
            _client_override
            if _client_override is not None
            else OpenAI(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            )
        )

    def __repr__(self) -> str:
        """Never leak the API key in repr or debug output."""
        return (
            f"GroqLLMClient(model={self.model!r}, base_url={self.base_url!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, max_tokens={self.max_tokens!r})"
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send chat completion messages to Groq and validate the response."""
        if not messages:
            raise ValueError("messages list must not be empty.")
        token_limit = max_tokens if max_tokens is not None else self.max_tokens

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=token_limit,
            )
        except AuthenticationError as exc:
            raise LLMAuthenticationError(
                "Groq authentication failed. Verify that GROQ_API_KEY in `.env` is valid and active."
            ) from exc
        except RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq API rate limit exceeded. Wait briefly and retry your request."
            ) from exc
        except NotFoundError as exc:
            raise LLMModelUnavailableError(
                f"Groq model '{self.model}' was not found or is unavailable. "
                "Check GROQ_MODEL in `.env`."
            ) from exc
        except BadRequestError as exc:
            msg = str(exc)
            if "model" in msg.lower():
                raise LLMModelUnavailableError(
                    f"Groq rejected model '{self.model}'. Verify GROQ_MODEL in `.env`."
                ) from exc
            raise LLMClientError(f"Groq rejected the request: {msg}") from exc
        except (APITimeoutError, APIConnectionError) as exc:
            raise LLMConnectionError(
                f"Unable to reach Groq API at '{self.base_url}' (timeout or network error)."
            ) from exc
        except APIStatusError as exc:
            if exc.status_code == 401:
                raise LLMAuthenticationError(
                    "Groq authentication failed (HTTP 401). Verify GROQ_API_KEY in `.env`."
                ) from exc
            if exc.status_code == 429:
                raise LLMRateLimitError(
                    "Groq API rate limit exceeded (HTTP 429). Wait briefly and retry."
                ) from exc
            if exc.status_code == 404:
                raise LLMModelUnavailableError(
                    f"Groq model '{self.model}' is unavailable (HTTP 404)."
                ) from exc
            raise LLMClientError(
                f"Groq API returned HTTP error {exc.status_code}."
            ) from exc
        except Exception as exc:
            raise LLMClientError(f"Unexpected Groq client error: {exc}") from exc

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMEmptyResponseError("Groq API returned zero completion choices.")

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) if message is not None else None
        cleaned_content = content.strip() if isinstance(content, str) else ""
        if not cleaned_content:
            raise LLMEmptyResponseError(
                "Groq API returned an empty response. Consider increasing GROQ_MAX_TOKENS."
            )

        usage = getattr(response, "usage", None)
        return LLMResponse(
            content=cleaned_content,
            model=str(getattr(response, "model", None) or self.model),
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
        )
