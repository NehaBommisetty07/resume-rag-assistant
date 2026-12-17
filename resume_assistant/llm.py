"""Thin wrapper around the Groq chat API with friendly errors and a test double."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Protocol


class LLMError(RuntimeError):
    """An error that is safe to show to the user as-is."""


class LLM(Protocol):
    model: str

    def complete(self, messages: list[dict], *, json_mode: bool = False,
                 max_tokens: int = 1500, temperature: float = 0.1) -> str: ...

    def stream(self, messages: list[dict], *, max_tokens: int = 1500,
               temperature: float = 0.1) -> Iterator[str]: ...

    def chat_tools(self, messages: list[dict], tools: list[dict], *, max_tokens: int = 4000,
                   temperature: float = 0.0, tool_choice: str = "auto") -> dict: ...


# Groq models that are not general chat models.
_NON_CHAT = ("whisper", "orpheus", "guard", "tts", "allam", "playai", "compound")


def filter_chat_models(model_ids: list[str], preferred: list[str]) -> list[str]:
    """Order available chat models: preferred ones first, then the rest."""
    chat = [m for m in model_ids if not any(x in m.lower() for x in _NON_CHAT)]
    return [m for m in preferred if m in chat] + sorted(m for m in chat if m not in preferred)


def list_chat_models(api_key: str, preferred: list[str]) -> list[str]:
    """Ask Groq which chat models this key can use. Returns [] on failure."""
    try:
        from groq import Groq

        ids = [m.id for m in Groq(api_key=api_key, timeout=15).models.list().data]
    except Exception:
        return []
    return filter_chat_models(ids, preferred)


def model_params(model: str, analysis: bool = False) -> dict:
    """Extra request parameters some model families need."""
    if model.startswith("openai/gpt-oss"):
        # Reasoning is returned separately; keep it short for snappy chat.
        return {"reasoning_effort": "medium" if analysis else "low"}
    if "qwen" in model:
        return {"reasoning_format": "hidden"}
    return {}


class GroqLLM:
    """Groq chat client. If the chosen model is rate-limited or retired, the next
    model in `fallbacks` is tried, since Groq meters each model separately."""

    def __init__(self, api_key: str, model: str, fallbacks: list[str] | tuple[str, ...] = ()):
        if not api_key:
            raise LLMError("No Groq API key. Add GROQ_API_KEY to .env or paste a key in the sidebar.")
        from groq import Groq

        self.model = model
        self.fallbacks = [m for m in fallbacks if m != model]
        self.used_model = model  # the model that produced the last reply
        # One quick retry per model; then move on to the next model instead of waiting.
        self.client = Groq(api_key=api_key, max_retries=1, timeout=60)

    def _wrap(self, exc: Exception) -> LLMError:
        import groq

        if isinstance(exc, groq.AuthenticationError):
            return LLMError("Groq rejected the API key. Check GROQ_API_KEY.")
        if isinstance(exc, groq.RateLimitError):
            return LLMError("Groq's free-tier rate limit was reached on every available model. Wait a minute and try again.")
        if isinstance(exc, groq.NotFoundError):
            return LLMError(f"Model '{self.model}' is not available on Groq. Pick another model in the sidebar.")
        if isinstance(exc, groq.APIConnectionError):
            return LLMError("Could not reach Groq. Check your internet connection.")
        if isinstance(exc, groq.APIStatusError):
            return LLMError(f"Groq returned an error ({exc.status_code}): {exc.message}")
        return LLMError(f"Unexpected error from the model: {exc}")

    def _create(self, *, analysis: bool = False, **kwargs):
        import groq

        last: Exception | None = None
        for model in [self.model, *self.fallbacks]:
            try:
                resp = self.client.chat.completions.create(
                    model=model, **model_params(model, analysis=analysis), **kwargs
                )
                self.used_model = model
                return resp
            except (groq.RateLimitError, groq.NotFoundError) as exc:
                last = exc  # try the next model
            except Exception as exc:
                raise self._wrap(exc) from exc
        raise self._wrap(last) from last

    # Reasoning models spend part of max_tokens thinking, so limits are generous.
    def complete(self, messages, *, json_mode=False, max_tokens=4000, temperature=0.1) -> str:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._create(analysis=json_mode, messages=messages, max_tokens=max_tokens,
                            temperature=temperature, **extra)
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if not text and choice.finish_reason == "length":
            raise LLMError("The model ran out of tokens before answering. Try again or pick another model.")
        return text

    def chat_tools(self, messages, tools, *, max_tokens=4000, temperature=0.0,
                   tool_choice: str = "auto") -> dict:
        """One tool-calling turn. Returns {"content": str, "tool_calls": [{id, name, arguments}]}."""
        resp = self._create(messages=messages, tools=tools, tool_choice=tool_choice,
                            max_tokens=max_tokens, temperature=temperature)
        msg = resp.choices[0].message
        calls = [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
            for c in (msg.tool_calls or [])
        ]
        return {"content": (msg.content or "").strip(), "tool_calls": calls}

    def stream(self, messages, *, max_tokens=3000, temperature=0.1) -> Iterator[str]:
        events = self._create(messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True)
        try:
            for event in events:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    yield delta
        except Exception as exc:
            raise self._wrap(exc) from exc


class FakeLLM:
    """Returns scripted replies and records prompts. Used by tests and the eval dry run."""

    model = "fake"

    def __init__(self, replies: list[str] | None = None):
        self.replies = list(replies or [])
        self.calls: list[list[dict]] = []

    def _next(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else "OK"

    def chat_tools(self, messages, tools, *, max_tokens=4000, temperature=0.0, tool_choice="auto") -> dict:
        """Scripted replies may be a string (final answer) or a dict with tool_calls."""
        reply = self._next(messages)
        if isinstance(reply, dict):
            return {"content": reply.get("content", ""), "tool_calls": reply.get("tool_calls", [])}
        return {"content": reply, "tool_calls": []}

    def complete(self, messages, *, json_mode=False, max_tokens=1500, temperature=0.1) -> str:
        return self._next(messages)

    def stream(self, messages, *, max_tokens=1500, temperature=0.1) -> Iterator[str]:
        text = self._next(messages)
        for i in range(0, len(text), 12):
            yield text[i : i + 12]


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating code fences or chatter."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError("The model returned malformed JSON. Try again.")
