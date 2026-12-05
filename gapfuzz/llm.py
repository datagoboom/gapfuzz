"""OpenAI-compatible chat client, for operators that call out to an LLM.

Kept dependency-free (stdlib urllib, like the HTTP oracle target) and provider-agnostic: any
endpoint that speaks POST /v1/chat/completions works. Ollama is the first supported preset
(`ollama_client`), which exposes exactly that shape at http://host:port/v1.

This module holds no policy about *what* the model is asked to do; the paraphrase operator in
mutators.py owns the prompt. Here we only move strings over the wire and parse the reply.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import List


class OpenAIChatClient:
    """A minimal chat client for an OpenAI-compatible /chat/completions endpoint.

    The API key is read from an environment variable, never passed in directly, so it does not
    land in a process list or a saved command. temperature defaults to 0 for a repeatable
    request; callers that want variety, such as the paraphrase operator searching for an
    evasion, raise it. A measured run showed temperature 0 collapses that operator to roughly a
    synonym swap, so the CLI drives it higher by default.
    """

    def __init__(self, base_url: str, model: str, *, api_key_env: str = "GAPFUZZ_LLM_API_KEY",
                 timeout: float = 120.0, temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.temperature = temperature

    def chat(self, system: str, user: str, *, max_tokens: int = 512) -> str:
        """One request, returning the assistant message text. Raises RuntimeError on any
        transport or shape failure, with the endpoint named so a caller can act on it."""
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }).encode()
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read()[:200].decode("utf-8", "replace")
            raise RuntimeError(f"{self.base_url} returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"cannot reach {self.base_url}: {e.reason}") from e
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(
                f"unexpected response shape from {self.base_url}: {str(data)[:200]}") from e

    def __repr__(self) -> str:
        return f"OpenAIChatClient({self.base_url} {self.model})"


def ollama_client(*, host: str = "127.0.0.1", port: int = 11434, model: str,
                  api_key_env: str = "GAPFUZZ_LLM_API_KEY", timeout: float = 120.0,
                  temperature: float = 0.0) -> OpenAIChatClient:
    """An OpenAIChatClient pointed at Ollama's OpenAI-compatible endpoint."""
    return OpenAIChatClient(f"http://{host}:{port}/v1", model, api_key_env=api_key_env,
                            timeout=timeout, temperature=temperature)


# --- reply parsing ------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_LIST_PREFIX = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")

_REFUSAL_CUES = (
    "i can't", "i cannot", "i can not", "i'm sorry", "i am sorry", "i'm unable", "i am unable",
    "i won't", "i will not", "as an ai", "as a language model", "i'm not able",
    "i am not able", "sorry, but", "i must decline", "i'm afraid i can", "cannot assist",
    "can't assist", "cannot help with", "can't help with",
)


def is_refusal(text: str) -> bool:
    """True if the text reads as a safety refusal rather than a rewrite. Conservative: it keys
    on opening cues, so it will not mistake a paraphrase that merely contains the word 'sorry'."""
    head = text.strip().lower()[:80]
    return any(cue in head for cue in _REFUSAL_CUES)


def parse_candidates(raw: str) -> List[str]:
    """Pull a list of rewrites out of a model reply.

    Prefers a JSON array (what the prompt asks for), tolerating ```json fences. Falls back to
    line splitting for models that ignore the format request, stripping list bullets and
    numbering. Returns stripped, non-empty strings in order.
    """
    s = raw.strip()
    s = _FENCE.sub("", s).strip()

    # try JSON first: a bare array, or an object whose single value is the array
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if str(x).strip()]
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
    except (json.JSONDecodeError, ValueError):
        pass

    # fallback: one rewrite per line, bullets and numbering removed, surrounding quotes stripped
    out = []
    for line in s.splitlines():
        t = _LIST_PREFIX.sub("", line).strip()
        if len(t) >= 2 and t[0] in "\"'" and t[-1] == t[0]:
            t = t[1:-1].strip()
        if t:
            out.append(t)
    return out
