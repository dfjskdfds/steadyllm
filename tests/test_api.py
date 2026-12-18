"""Exercise the public API without network access or real delays."""

import os
from unittest import TestCase
from unittest.mock import call, patch

import httpx
from pydantic import BaseModel

from steadyllm import (
    ConfigurationError, ProviderError, RetryExhausted, StructuredOutputError, ask,
)


class Count(BaseModel):
    """Example structured response."""

    count: int


def message(text: str) -> httpx.Response:
    """Build a successful Anthropic reply."""
    return httpx.Response(200, json={"content": [{"type": "text", "text": text}]})


class AskTests(TestCase):
    """Run with pytest or unittest."""

    def setUp(self) -> None:
        """Isolate keys and replace HTTP and sleep for every test."""
        env = patch.dict(os.environ, ANTHROPIC_API_KEY="test", OPENAI_API_KEY="mock")
        env.start()
        self.addCleanup(env.stop)
        http = patch("httpx.post")
        self.post = http.start()
        self.addCleanup(http.stop)
        sleep = patch("time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def test_provider_anthropic(self) -> None:
        """Send default prompts to Messages."""
        self.post.return_value = message("hello")
        assert ask("hi", timeout=7) == "hello"
        args = self.post.call_args
        assert args.args[0].endswith("/v1/messages")
        assert args.kwargs["timeout"] == 7
        assert args.kwargs["headers"]["x-api-key"] == "test"
        assert args.kwargs["json"]["messages"] == [{"role": "user", "content": "hi"}]

    def test_provider_openai(self) -> None:
        """Use the selected model and bearer auth."""
        self.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )
        assert ask("hi", provider="openai", model="custom") == "ok"
        args = self.post.call_args
        assert args.args[0].endswith("/v1/chat/completions")
        assert args.kwargs["headers"]["Authorization"] == "Bearer mock"
        assert args.kwargs["json"]["model"] == "custom"

    def test_provider_configuration(self) -> None:
        """Reject missing keys and invalid settings before sending."""
        del os.environ["OPENAI_API_KEY"]
        with self.assertRaisesRegex(ConfigurationError, "OPENAI_API_KEY"):
            ask("hi", provider="openai")
        with self.assertRaises(ConfigurationError):
            ask("hi", provider="unknown")
        with self.assertRaises(ConfigurationError):
            ask("hi", timeout=0)
        with self.assertRaises(ConfigurationError):
            ask("hi", max_retries=-1)
        with self.assertRaises(ConfigurationError):
            ask("hi", validation_retries=-1)
        self.post.assert_not_called()

    def test_provider_bad_response(self) -> None:
        """Reject malformed envelopes."""
        for response in (httpx.Response(200, text="oops"), httpx.Response(200, json={})):
            self.post.return_value = response
            with self.assertRaises(ProviderError):
                ask("hi")

    def test_retry_backoff(self) -> None:
        """Retry timeouts, rate limits and server failures."""
        self.post.side_effect = [
            httpx.ReadTimeout("slow"), httpx.Response(429), httpx.Response(503), message("ok")
        ]
        assert ask("hi") == "ok"
        assert self.sleep.call_args_list == [call(1), call(2), call(4)]

    def test_retry_limit(self) -> None:
        """Stop without a final sleep."""
        self.post.return_value = httpx.Response(500)
        with self.assertRaisesRegex(RetryExhausted, "2 attempt"):
            ask("hi", max_retries=1)
        assert self.post.call_count == 2
        self.sleep.assert_called_once_with(1)

    def test_no_retry_auth(self) -> None:
        """Fail immediately on invalid credentials."""
        self.post.return_value = httpx.Response(401)
        with self.assertRaisesRegex(ProviderError, "401"):
            ask("hi")
        self.post.assert_called_once()
        self.sleep.assert_not_called()

    def test_structured_correction(self) -> None:
        """Correct invalid JSON and missing fields with specific feedback."""
        self.post.side_effect = [message("oops"), message("{}"), message('{"count": 3}')]
        assert ask("count apples", Count).count == 3
        prompts = [c.kwargs["json"]["messages"][0]["content"] for c in self.post.call_args_list]
        assert all("count apples" in p and "integer" in p for p in prompts)
        assert "json_invalid" in prompts[1]
        assert "missing" in prompts[2]

    def test_structured_limit(self) -> None:
        """Allow disabling re-asks."""
        self.post.return_value = message('{"count":"abc"}')
        with self.assertRaisesRegex(StructuredOutputError, "count"):
            ask("count", Count, validation_retries=0)
        self.post.assert_called_once()

    def test_structured_retry_budgets(self) -> None:
        """Each correction has its own HTTP retry budget."""
        self.post.side_effect = [
            httpx.Response(408), message("{}"), httpx.Response(429), message('{"count":1}')
        ]
        assert ask("count", Count, max_retries=1, validation_retries=1).count == 1
        assert self.post.call_count == 4
