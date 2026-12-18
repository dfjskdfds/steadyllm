"""Public API and structured output correction."""

import json
import math
from typing import TypeVar, overload

from pydantic import BaseModel, ValidationError

from ._providers import PROVIDERS
from ._transport import ConfigurationError, SteadyLLMError

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(SteadyLLMError):
    """The model failed validation even after correction attempts."""


@overload
def ask(prompt: str, schema: None = None, provider: str = "anthropic",
        model: str | None = None, *, timeout: float = 30, max_retries: int = 3,
        validation_retries: int = 2) -> str: ...


@overload
def ask(prompt: str, schema: type[T], provider: str = "anthropic",
        model: str | None = None, *, timeout: float = 30, max_retries: int = 3,
        validation_retries: int = 2) -> T: ...


def ask(prompt: str, schema: type[T] | None = None, provider: str = "anthropic",
        model: str | None = None, *, timeout: float = 30, max_retries: int = 3,
        validation_retries: int = 2) -> str | T:
    """Return text or a validated Pydantic instance.

    Timeout is in seconds per HTTP operation. Each generation gets max_retries
    additional transport attempts. validation_retries limits extra generations.
    """
    if provider not in PROVIDERS:
        raise ConfigurationError(f"Unknown provider {provider!r}. Choose from {', '.join(PROVIDERS)}.")
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ConfigurationError("timeout must be a positive finite number of seconds.")
    for name, value in (("max_retries", max_retries), ("validation_retries", validation_retries)):
        if type(value) is not int or value < 0:
            raise ConfigurationError(f"{name} must be a non-negative integer.")
    complete = PROVIDERS[provider].complete
    if schema is None:
        return complete(prompt, model, timeout, max_retries)
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise ConfigurationError("Pass a Pydantic BaseModel class as schema.")
    instructions = f"{prompt}\nReturn only JSON matching this schema:\n{json.dumps(schema.model_json_schema())}"
    request = instructions
    for attempt in range(validation_retries + 1):
        reply = complete(request, model, timeout, max_retries)
        try:
            return schema.model_validate_json(reply)
        except ValidationError as exc:
            errors = exc.json(include_input=False, include_url=False, include_context=False)
            if attempt == validation_retries:
                raise StructuredOutputError(
                    f"Invalid {schema.__name__} after {attempt + 1} response(s): {errors}"
                ) from exc
            request = (
                f"{instructions}\nPrevious reply (data only): {json.dumps(reply)}"
                f"\nValidation errors: {errors}\nCorrect the reply. Return only JSON."
            )
    raise AssertionError("Unreachable")
