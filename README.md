# steadyllm

Call Anthropic or OpenAI with automatic retries and optional Pydantic validation in one function.

## Install

Use Python 3.10 or newer. From the project root run:

```sh
python -m pip install .
```

After publication, install with `python -m pip install steadyllm`.
Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in your environment for the provider you use.
For example, in PowerShell 7, run `$env:ANTHROPIC_API_KEY = Read-Host -MaskInput`.
Keep keys out of source control. The examples make billable API calls.

## 1. Ask Anthropic

```python
from steadyllm import ask

print(ask("Explain compound interest in one sentence."))
```

## 2. Choose an OpenAI model and retry limit

```python
from steadyllm import ask

print(ask("Suggest a title for a travel blog about Badulla.",
          provider="openai", model="gpt-4.1-mini", timeout=15, max_retries=2))
```

## 3. Extract validated data

```python
from pydantic import BaseModel, Field
from steadyllm import ask

class Order(BaseModel):
    item: str
    quantity: int = Field(gt=0)

order = ask("I ordered 4 notebooks.", schema=Order, validation_retries=1)
print(order.item, order.quantity)
```

## Behavior

- The default models are `claude-sonnet-4-6` and `gpt-4.1-mini`. Override `model` if your account uses another model. Anthropic responses are capped at 4096 tokens.
- `timeout=30` sets HTTPX timeouts in seconds per network operation. It does not limit total elapsed time.
- `max_retries=3` allows three additional attempts for timeouts, transport errors, HTTP 408, 429 and 5xx. Delays double from 1 second up to 32 seconds. Other HTTP errors fail immediately.
- Pass a Pydantic v2 model class to receive a validated instance. The prompt includes its JSON schema. On failure the provider receives the original task, previous reply and validation errors. Set `validation_retries=0` to disable corrections. The default is 2.
- Each correction has its own retry budget. The default maximum is 12 HTTP attempts for structured output and 4 for plain text. Retries can incur additional costs.
- Catch `SteadyLLMError` for all library errors, or handle `ConfigurationError`, `ProviderError`, `RetryExhausted` (a provider error), and `StructuredOutputError` individually.

## Development

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m pip install build
python -m build
```

Tests mock HTTP requests and sleep. No credentials are needed.
To add a compatible chat API, add a Provider entry in `src/steadyllm/_providers.py` and test its request and response formats.

MIT licensed.
