"""HTTP requests and transient failure handling."""

import time
from typing import Any

import httpx


class SteadyLLMError(Exception):
    """Base error for steadyllm."""


class ConfigurationError(SteadyLLMError):
    """Invalid settings or missing credentials."""


class ProviderError(SteadyLLMError):
    """The provider failed to return a usable reply."""


class RetryExhausted(ProviderError):
    """All attempts failed with transient errors."""


def post(url: str, headers: dict[str, str], payload: dict[str, Any],
         timeout: float, max_retries: int) -> Any:
    """Return decoded JSON, retrying transient errors after 1, 2, 4... seconds."""
    for attempt in range(max_retries + 1):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.TimeoutException:
            reason = "request timed out"
        except httpx.TransportError:
            reason = "connection failed"
        else:
            status = response.status_code
            if response.is_success:
                try:
                    return response.json()
                except ValueError:
                    raise ProviderError("Provider returned invalid JSON.") from None
            reason = f"HTTP {status}"
            if status not in (408, 429) and not 500 <= status < 600:
                hint = " Check your API key." if status in (401, 403) else " Check your model and request."
                raise ProviderError(f"Provider rejected request ({reason}).{hint}")
        if attempt == max_retries:
            raise RetryExhausted(f"Request failed after {attempt + 1} attempt(s): {reason}.")
        time.sleep(2 ** min(attempt, 5))
    raise ConfigurationError("max_retries must be non-negative.")
