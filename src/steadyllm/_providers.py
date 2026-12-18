"""Provider-specific authentication, payloads and response formats."""

import os
from dataclasses import dataclass
from typing import Any, Callable

from ._transport import ConfigurationError, ProviderError, post


def _anthropic_text(data: Any) -> str:
    """Collect text blocks from an Anthropic message."""
    return "".join(block["text"] for block in data["content"] if block["type"] == "text")


def _openai_text(data: Any) -> str:
    """Read the first OpenAI chat completion."""
    return data["choices"][0]["message"]["content"]


@dataclass(frozen=True)
class Provider:
    """Describe a chat API that accepts user messages."""

    url: str
    key_env: str
    default_model: str
    headers: Callable[[str], dict[str, str]]
    extra: dict[str, Any]
    extract: Callable[[Any], str]

    def complete(self, prompt: str, model: str | None, timeout: float, retries: int) -> str:
        """Send one prompt and check the provider's response format."""
        key = os.getenv(self.key_env, "").strip()
        if not key:
            raise ConfigurationError(f"Set {self.key_env} before calling ask().")
        payload = {
            "model": model or self.default_model,
            "messages": [{"role": "user", "content": prompt}],
            **self.extra,
        }
        data = post(self.url, self.headers(key), payload, timeout, retries)
        try:
            text = self.extract(data)
            if isinstance(text, str) and text.strip():
                return text
        except (KeyError, TypeError, IndexError):
            pass
        raise ProviderError("No usable text in the provider response. Check model support or refusal.")


PROVIDERS = {
    "anthropic": Provider(
        "https://api.anthropic.com/v1/messages",
        "ANTHROPIC_API_KEY",
        "claude-sonnet-4-6",
        lambda key: {"x-api-key": key, "anthropic-version": "2023-06-01"},
        {"max_tokens": 4096},
        _anthropic_text,
    ),
    "openai": Provider(
        "https://api.openai.com/v1/chat/completions",
        "OPENAI_API_KEY",
        "gpt-4.1-mini",
        lambda key: {"Authorization": f"Bearer {key}"},
        {},
        _openai_text,
    ),
}
