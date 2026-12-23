"""LLM backends: a deterministic simulator plus real HTTP adapters.

Every backend implements generate(prompt, temperature, seed, max_tokens) -> str.
"""
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import requests

DATA = Path(__file__).parent / "data"


class BackendError(RuntimeError):
    pass


class Backend(ABC):
    name = "backend"

    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.0, seed: int | None = None,
                 max_tokens: int = 64) -> str:
        ...


def _stable_rng(*parts) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class SimulatedBackend(Backend):
    """Offline stand-in for an LLM, driven by hand-written profiles.

    NOT a model of any real LLM: it replays the answer distributions in
    data/sim_profiles.json so the harness can be exercised without network access.
    Latency per call = base + per_word * words, times lognormal jitter.
    """
    name = "simulated"
    _Q_RE = re.compile(r"Question:\s*(.+?)\s*$", re.S)

    def __init__(self, questions: list[dict], profiles: dict | None = None, sim_seed: int = 0,
                 base_latency_s: float = 0.08, per_word_s: float = 0.003, jitter_sigma: float = 0.25):
        self.profiles = profiles if profiles is not None else json.loads((DATA / "sim_profiles.json").read_text(encoding="utf-8"))
        self.by_text = {q["question"]: str(q["id"]) for q in questions}
        self.sim_seed, self.base, self.per_word, self.sigma = sim_seed, base_latency_s, per_word_s, jitter_sigma

    def generate(self, prompt, temperature=0.0, seed=None, max_tokens=64):
        m = self._Q_RE.search(prompt)
        if not m or m.group(1) not in self.by_text:
            raise BackendError("simulated backend only knows the harness question set")
        qid = self.by_text[m.group(1)]
        prof = self.profiles[qid]
        if temperature <= 0:
            text = prof["greedy"]
        else:
            rng = _stable_rng(self.sim_seed, qid, seed, "sample")
            r, acc, text = rng.random(), 0.0, prof["dist"][-1][0]
            for ans, w in prof["dist"]:
                acc += w
                if r < acc:
                    text = ans
                    break
        if self.base or self.per_word:
            lat_rng = _stable_rng(self.sim_seed, qid, seed, temperature, "lat")
            jitter = math.exp(lat_rng.gauss(0, self.sigma))
            time.sleep((self.base + self.per_word * len(text.split())) * jitter)
        return text


def _post_with_retry(url, headers, payload, timeout=60, retries=3, backoff=0.5, sleep=time.sleep, max_wait=None):
    last = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last = exc
        else:
            if resp.status_code == 429 or resp.status_code >= 500:
                last = BackendError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                ra = resp.headers.get("retry-after") if resp.status_code == 429 else None
                if ra and attempt < retries:
                    try:
                        sleep(min(float(ra), max_wait or 60))
                        continue
                    except ValueError:
                        pass
            elif resp.status_code >= 400:
                raise BackendError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                return resp.json()
        if attempt < retries:
            sleep(min(backoff * (2 ** attempt), max_wait) if max_wait else backoff * (2 ** attempt))
    raise BackendError(f"request failed after {retries + 1} attempts: {last}")


class AnthropicBackend(Backend):
    """Anthropic Messages API. Reads ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL."""
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None, timeout=60):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise BackendError("ANTHROPIC_API_KEY is not set")

    def generate(self, prompt, temperature=0.0, seed=None, max_tokens=64):
        payload = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        data = _post_with_retry(f"{self.base_url}/v1/messages", headers, payload, self.timeout)
        try:
            return "".join(b["text"] for b in data["content"] if b.get("type") == "text").strip()
        except (KeyError, TypeError) as exc:
            raise BackendError(f"unexpected response shape: {str(data)[:200]}") from exc


class OpenAICompatBackend(Backend):
    """OpenAI-style /chat/completions (OpenAI, vLLM, Ollama, llama.cpp server...)."""
    name = "openai-compat"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, timeout=60, rpm: float | None = None, extra: dict | None = None, max_tokens: int | None = None):
        self.max_tokens = max_tokens  # overrides the per-call default (64); reasoning models need more
        self.extra = extra or {}  # extra JSON fields merged into every request, e.g. {"reasoning_effort": "low"}
        self.model = model
        self.rpm = rpm  # client-side requests-per-minute cap shared by all threads (free tiers are often 10-30 RPM)
        self._gate = threading.Lock()
        self._next_ok = 0.0
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def generate(self, prompt, temperature=0.0, seed=None, max_tokens=64):
        payload = {"model": self.model, "max_tokens": self.max_tokens or max_tokens, "temperature": temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        if seed is not None:
            payload["seed"] = seed
        payload.update(self.extra)
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        if self.rpm:
            interval = 60.0 / self.rpm
            with self._gate:  # reserve the next send slot; sleep outside the lock
                now = time.monotonic()
                slot = max(now, self._next_ok)
                self._next_ok = slot + interval
            if slot > now:
                time.sleep(slot - now)
        data = _post_with_retry(f"{self.base_url}/chat/completions", headers, payload, self.timeout,
                                retries=8 if self.rpm else 3, backoff=2.0 if self.rpm else 0.5, max_wait=30)
        try:
            text = (data["choices"][0]["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise BackendError(f"unexpected response shape: {str(data)[:200]}") from exc
        if not text:
            raise BackendError("empty completion (a reasoning model may have used up max_tokens: "
                               "try --max-tokens 512 and --extra '{\"reasoning_effort\": \"low\"}')")
        return text
