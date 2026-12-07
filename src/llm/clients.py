"""Chat clients for open-weight models (and, optionally, Claude).

Every client exposes ``chat(system, prompt, schema=None) -> str`` and returns the model's final text
(reasoning traces such as ``<think>...</think>`` are removed). When ``schema`` is given the server is
asked to constrain decoding to that JSON schema where it supports it; the caller still parses the text
with :func:`parse_json_response`, which tolerates code fences and surrounding prose.

Providers
---------
``ollama``       Ollama's native ``/api/chat`` (easiest on a Windows/Linux workstation). Uses the
                 ``format`` JSON-schema constraint and sets ``num_ctx`` (Ollama's default context is
                 small and silently truncates long papers).
``openai``       Any OpenAI-compatible ``/v1/chat/completions`` server: vLLM, SGLang, llama.cpp
                 ``llama-server``, LM Studio, TGI, or a hosted endpoint (Hugging Face router, Together,
                 ...). Uses ``response_format`` = ``json_schema``.
``transformers`` In-process Hugging Face ``transformers`` generation (no server; slow, needs a GPU for
                 anything above ~8B parameters). No decoding constraint; JSON is parsed from text.
``anthropic``    Claude via the Anthropic API, kept as an optional alternative for any role.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

from ..utils import get_logger, optional_import

log = get_logger(__name__)


class LLMError(RuntimeError):
    """A model call failed for this request only (bad output, timeout); the pipeline moves on."""


class LLMFatalError(LLMError):
    """A failure every later call would repeat (server down, model not pulled, bad credentials)."""


class ChatClient(Protocol):
    name: str

    def chat(self, system: str, prompt: str, schema: dict | None = None) -> str: ...


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Drop reasoning traces some open models (Qwen3, DeepSeek-R1 distills) put in the answer."""
    text = _THINK.sub("", text)
    if "</think>" in text:  # opening tag consumed by the chat template
        text = text.split("</think>", 1)[1]
    return text.strip()


def parse_json_response(text: str) -> Any:
    """Parse JSON from a model response, tolerating reasoning, code fences and surrounding prose."""
    text = strip_reasoning(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1] if end > start else text[start:])


def _http_post(url: str, payload: dict, headers: dict | None, timeout: float, what: str) -> dict:
    try:
        r = requests.post(url, json=payload, headers=headers or {}, timeout=timeout)
    except requests.ConnectionError as exc:
        raise LLMFatalError(f"Cannot reach {what} at {url}. Is the server running? ({exc})") from exc
    except requests.Timeout as exc:
        raise LLMError(f"{what} timed out after {timeout:.0f}s") from exc
    if r.status_code in (401, 403):
        raise LLMFatalError(f"{what} refused the request ({r.status_code}): check the API key. {r.text[:300]}")
    if r.status_code == 404:
        raise LLMFatalError(f"{what} returned 404: {r.text[:300]}")
    if r.status_code >= 400:
        raise LLMError(f"{what} error {r.status_code}: {r.text[:500]}")
    return r.json()


@dataclass
class OllamaClient:
    model: str
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    num_ctx: int = 32768
    max_tokens: int = 4096
    think: bool | str | None = None   # Qwen3: True/False; gpt-oss: "low" | "medium" | "high"
    timeout: float = 900
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"ollama:{self.model}"

    def chat(self, system: str, prompt: str, schema: dict | None = None) -> str:
        payload: dict = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        if schema is not None:
            payload["format"] = schema
        if self.think is not None:
            payload["think"] = self.think
        try:
            data = _http_post(f"{self.host.rstrip('/')}/api/chat", payload, None, self.timeout, "Ollama")
        except LLMFatalError as exc:
            if "404" in str(exc) or "not found" in str(exc).lower():
                raise LLMFatalError(f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}") from exc
            raise
        return strip_reasoning(data.get("message", {}).get("content", ""))


@dataclass
class OpenAICompatibleClient:
    model: str
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str | None = None     # e.g. HF_TOKEN for the Hugging Face router; None for local servers
    temperature: float = 0.0
    max_tokens: int = 4096
    reasoning_effort: str | None = None  # gpt-oss on vLLM: low | medium | high
    timeout: float = 900
    extra_body: dict = field(default_factory=dict)
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"openai:{self.model}"

    def chat(self, system: str, prompt: str, schema: dict | None = None) -> str:
        payload: dict = {
            "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            **self.extra_body,
        }
        if schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "output", "schema": schema, "strict": True}}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise LLMFatalError(f"Environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        data = _http_post(f"{self.base_url.rstrip('/')}/chat/completions", payload, headers, self.timeout,
                          f"OpenAI-compatible server ({self.model})")
        try:
            content = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected response: {str(data)[:300]}") from exc
        return strip_reasoning(content)


@dataclass
class TransformersClient:
    model: str
    max_tokens: int = 4096
    device_map: str = "auto"
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"hf:{self.model}"
        self._pipe = None

    def chat(self, system: str, prompt: str, schema: dict | None = None) -> str:
        if self._pipe is None:
            transformers = optional_import("transformers", "llm-local")
            self._pipe = transformers.pipeline("text-generation", model=self.model, device_map=self.device_map,
                                               torch_dtype="auto")
        if schema is not None:  # no constrained decoding here: describe the schema instead
            prompt += f"\n\nReply with JSON matching this schema:\n{json.dumps(schema)}"
        out = self._pipe([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                         max_new_tokens=self.max_tokens, do_sample=False)
        msg = out[0]["generated_text"][-1]
        return strip_reasoning(msg["content"] if isinstance(msg, dict) else str(msg))


@dataclass
class AnthropicClient:
    model: str = "claude-opus-5-5"
    effort: str = "low"
    max_tokens: int = 8000
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"anthropic:{self.model}"
        self._client = None

    def chat(self, system: str, prompt: str, schema: dict | None = None) -> str:
        if self._client is None:
            self._client = optional_import("anthropic", "claude").Anthropic()
        output_config: dict = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        try:
            resp = self._client.beta.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
                output_config=output_config, messages=[{"role": "user", "content": prompt}])
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            if code in (401, 403) or (code == 400 and "credit balance" in str(exc).lower()):
                raise LLMFatalError(str(exc)) from exc
            raise
        if resp.stop_reason == "refusal":
            raise LLMError("Model declined the request")
        return "".join(b.text for b in resp.content if b.type == "text")


PROVIDERS = {"ollama": OllamaClient, "openai": OpenAICompatibleClient, "transformers": TransformersClient,
             "anthropic": AnthropicClient}


def make_client(spec: dict) -> ChatClient:
    """Build a client from a config mapping: ``{"provider": "ollama", "model": "qwen3:30b", ...}``."""
    spec = dict(spec)
    provider = spec.pop("provider", "ollama")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{provider}'. Use one of: {', '.join(PROVIDERS)}")
    cls = PROVIDERS[provider]
    known = {k: v for k, v in spec.items() if k in cls.__dataclass_fields__ and v is not None}
    unknown = set(spec) - set(known) - {"role", "description"}
    if unknown:
        log.debug("Ignoring settings %s for provider %s", sorted(unknown), provider)
    return cls(**known)


def chat_json(client: ChatClient, system: str, prompt: str, schema: dict | None, retries: int = 1) -> Any:
    """Call ``client`` and parse JSON; on unparseable output, ask once more for valid JSON."""
    text = client.chat(system, prompt, schema)
    for attempt in range(retries + 1):
        try:
            return parse_json_response(text)
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt == retries:
                raise LLMError(f"{client.name} did not return valid JSON: {text[:200]!r}") from exc
            log.info("%s returned invalid JSON; asking again", client.name)
            text = client.chat(system, prompt + "\n\nYour previous reply was not valid JSON. "
                                                "Reply with the JSON object only.", schema)
    raise AssertionError("unreachable")
