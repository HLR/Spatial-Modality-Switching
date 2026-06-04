"""Unified LLM clients used by every experiment.

Two backends, one tiny interface each returning ``(text, token_info)`` where
``token_info`` is a dict with ``prompt_tokens`` / ``completion_tokens`` /
``reasoning_tokens`` / ``total_tokens`` / ``elapsed_s`` / ``ok``:

  - :class:`VLLMClient`            an OpenAI-compatible vLLM server (the local
                                   reasoning model: Qwen3 / Llama-3.1, ...).
  - :class:`OpenAIResponsesClient` OpenAI ``responses`` API (GPT-5-mini), used
                                   for paraphrase / flip / hard-language / coref
                                   feature generation inside the switching core.
  - :class:`GPT51ChatModel`        OpenAI ``chat.completions`` (GPT-5.1) with a
                                   shared USD cost ledger, used as a drop-in
                                   reasoning model for the grid experiments.

The call bodies are byte-for-byte equivalent to the originals that lived inside
each driver; only the *location* changed.  No API key is ever hard-coded: the
key is read from ``OPENAI_API_KEY`` and a single warning is printed if missing.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

_warned_no_key = False


def get_openai_key() -> str:
    """Return the OpenAI key from the environment (never from source files)."""
    global _warned_no_key
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key and not _warned_no_key:
        print("[WARN] OPENAI_API_KEY is not set — GPT calls will return empty strings.")
        _warned_no_key = True
    return key


_shared_openai: Optional[OpenAI] = None
_openai_lock = threading.Lock()


def get_openai_client() -> Optional[OpenAI]:
    """Lazily build a process-wide OpenAI client (None if no key)."""
    global _shared_openai
    with _openai_lock:
        if _shared_openai is None:
            key = get_openai_key()
            if not key:
                return None
            _shared_openai = OpenAI(api_key=key)
        return _shared_openai


# ============================================================
# vLLM (local reasoning model)
# ============================================================
@dataclass
class VLLMConfig:
    base_url: str = "http://localhost:8016/v1"
    model: str = "Qwen/Qwen3-8B-FP8"
    temperature: float = 0.7
    max_tokens_think: int = 6000
    max_tokens_nothink: int = 1200
    timeout_s: int = 600
    # Qwen3 accepts the chat-template ``enable_thinking`` kwarg; Llama-3.1 does
    # not, and sending it errors. Set False for non-thinking models.
    supports_thinking: bool = True


class VLLMClient:
    """Single-call wrapper around an OpenAI-compatible vLLM endpoint."""

    def __init__(self, cfg: VLLMConfig):
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key="EMPTY", timeout=cfg.timeout_s)

    def call(self, prompt: str, think: bool = True) -> Tuple[str, Dict[str, Any]]:
        """``think=True`` enables Qwen thinking mode (more tokens, deeper
        reasoning); ``think=False`` disables it (cheaper, better for
        direct-answer prompts).  Returns ``(cleaned_text, token_info)``."""
        cfg = self.cfg
        t0 = time.perf_counter()
        max_tokens = cfg.max_tokens_think if think else cfg.max_tokens_nothink
        # Only pass the thinking kwarg to models whose chat template supports it
        # (Qwen3). For Llama-3.1 etc. the `think` flag is a no-op.
        kwargs: Dict[str, Any] = {}
        if cfg.supports_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": bool(think)}}
        try:
            resp = self.client.chat.completions.create(
                model=cfg.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=cfg.temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            elapsed = time.perf_counter() - t0
            u = resp.usage
            pt = int(getattr(u, "prompt_tokens", 0) or 0)
            ct = int(getattr(u, "completion_tokens", 0) or 0)
            tt = int(getattr(u, "total_tokens", 0) or (pt + ct))
            rt = 0
            try:
                details = getattr(u, "completion_tokens_details", None)
                if details is not None:
                    rt = int(getattr(details, "reasoning_tokens", 0) or 0)
            except Exception:
                rt = 0
            text = resp.choices[0].message.content or ""
            cleaned = _THINK_BLOCK_RE.sub("", text).strip()
            return cleaned, {
                "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt,
                "total_tokens": tt, "elapsed_s": round(elapsed, 4), "ok": True,
            }
        except Exception as e:  # noqa: BLE001 — never raise into the pipeline
            elapsed = time.perf_counter() - t0
            return "", {
                "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                "total_tokens": 0, "elapsed_s": round(elapsed, 4), "ok": False,
                "error": str(e)[:300],
            }


# ============================================================
# OpenAI responses API (GPT-5-mini helper for the switching core)
# ============================================================
class OpenAIResponsesClient:
    """GPT-5-mini via the ``responses`` API — paraphrase / negation / keyword
    extraction helper used by the switching pipeline."""

    SYSTEM = ("You are a helpful NLP assistant used for paraphrasing, negation, "
              "and keyword extraction.")

    def __init__(self, model: str = "gpt-5-mini"):
        self.model = model

    def call(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        client = get_openai_client()
        if client is None:
            return "", {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                        "total_tokens": 0, "elapsed_s": 0.0, "ok": False, "error": "no_api_key"}
        try:
            resp = client.responses.create(
                model=self.model,
                input=[
                    {"role": "system",
                     "content": [{"type": "input_text", "text": self.SYSTEM}]},
                    {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
                ],
            )
            elapsed = time.perf_counter() - t0
            text = (resp.output_text or "").strip()
            pt = int(getattr(resp.usage, "input_tokens", 0) or 0)
            ct = int(getattr(resp.usage, "output_tokens", 0) or 0)
            return text, {
                "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": 0,
                "total_tokens": pt + ct, "elapsed_s": round(elapsed, 4), "ok": True,
            }
        except Exception as e:  # noqa: BLE001
            elapsed = time.perf_counter() - t0
            return "", {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                        "total_tokens": 0, "elapsed_s": round(elapsed, 4), "ok": False,
                        "error": str(e)[:300]}


# ============================================================
# GPT-5.1 chat-completions model with a shared USD cost ledger
# ============================================================
class GPT51ChatModel:
    """Drop-in reasoning model that mirrors the vLLM chat interface but talks to
    OpenAI ``gpt-5.1`` via ``chat.completions``.  A shared on-disk ledger caps
    total spend across sequential stages.  Used by the grid experiments."""

    def __init__(self, model: str = "gpt-5.1", default_max_tokens: int = 4096,
                 effort: Optional[str] = None):
        self.model = model
        self.client = get_openai_client()
        self.default_max_tokens = default_max_tokens
        self.effort = effort if effort is not None else os.environ.get("GPT51_EFFORT", "low")
        self._supports_effort = True
        self._tls = threading.local()
        self._ledger = os.environ.get("GPT51_LEDGER", "gpt51_cost_ledger.txt")
        self._usd_cap = float(os.environ.get("GPT51_USD_CAP", "1e9"))
        self._price_in = float(os.environ.get("GPT51_PRICE_IN", "1.25"))
        self._price_cached = float(os.environ.get("GPT51_PRICE_CACHED", "0.125"))
        self._price_out = float(os.environ.get("GPT51_PRICE_OUT", "10.0"))
        self._cost_lock = threading.Lock()
        self._base_u, self._base_ca, self._base_o = self._ledger_baseline()
        self._proc = [0, 0, 0]  # uncached_in, cached_in, out

    # ---- cost ledger ----
    def _ledger_baseline(self) -> Tuple[int, int, int]:
        u = ca = o = 0
        try:
            with open(self._ledger) as f:
                for line in f:
                    a = line.split()
                    if len(a) == 3:
                        u += int(a[0]); ca += int(a[1]); o += int(a[2])
        except FileNotFoundError:
            pass
        return u, ca, o

    def _spend_usd(self) -> float:
        return (((self._base_u + self._proc[0]) / 1e6) * self._price_in
                + ((self._base_ca + self._proc[1]) / 1e6) * self._price_cached
                + ((self._base_o + self._proc[2]) / 1e6) * self._price_out)

    def _record(self, uncached: int, cached: int, out: int) -> None:
        with self._cost_lock:
            self._proc[0] += uncached; self._proc[1] += cached; self._proc[2] += out
            try:
                with open(self._ledger, "a") as f:
                    f.write(f"{uncached} {cached} {out}\n")
            except Exception:
                pass

    # ---- thread-local token log (same shape the grid runners expect) ----
    def _log(self):
        if not hasattr(self._tls, "log"):
            self._tls.log = []
        return self._tls.log

    def reset_log(self):
        self._tls.log = []

    def log_size(self):
        return len(self._log())

    def log_slice(self, start, end=None):
        lg = self._log()
        return list(lg[start: end if end is not None else len(lg)])

    @staticmethod
    def summarize(calls):
        return {
            "prompt_tokens": sum(c.get("prompt", 0) for c in calls),
            "completion_tokens": sum(c.get("completion", 0) for c in calls),
            "total_tokens": sum(c.get("total", 0) for c in calls),
            "elapsed_s": round(sum(c.get("elapsed_s", 0.0) for c in calls), 4),
            "n_calls": len(calls),
        }

    def push_thinking_budget(self, budget):  # no-op for GPT-5.1
        pass

    def pop_thinking_budget(self):
        pass

    def _max_tokens(self) -> int:
        try:
            return int(os.environ.get("GPT51_MAX_TOKENS", str(self.default_max_tokens)))
        except Exception:
            return self.default_max_tokens

    def _call(self, prompt, use_effort):
        kw = dict(model=self.model, messages=[{"role": "user", "content": prompt}],
                  max_completion_tokens=self._max_tokens())
        if use_effort and self.effort:
            kw["reasoning_effort"] = self.effort
        return self.client.chat.completions.create(**kw)

    def invoke(self, prompt: str) -> str:
        t0 = time.time()
        last_err = ""
        if self.client is None:
            self._log().append({"prompt": 0, "completion": 0, "total": 0, "elapsed_s": 0.0,
                                "error": "no_api_key"})
            return ""
        if self._spend_usd() >= self._usd_cap:
            self._log().append({"prompt": 0, "completion": 0, "total": 0, "elapsed_s": 0.0,
                                "capped": True})
            return ""
        for attempt in range(5):
            try:
                resp = self._call(prompt, self._supports_effort)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if self._supports_effort and ("reasoning_effort" in msg or "unsupported" in msg.lower()):
                    self._supports_effort = False
                    continue
                last_err = msg[:200]
                time.sleep(min(2 ** attempt, 30))
                continue
            elapsed = time.time() - t0
            u = resp.usage
            pt = getattr(u, "prompt_tokens", 0) or 0
            ct = getattr(u, "completion_tokens", 0) or 0
            cached = 0
            try:
                d = getattr(u, "prompt_tokens_details", None)
                if d is not None:
                    cached = int(getattr(d, "cached_tokens", 0) or 0)
            except Exception:
                cached = 0
            self._record(max(0, pt - cached), cached, ct)
            self._log().append({"prompt": pt, "completion": ct, "cached": cached,
                                "total": getattr(u, "total_tokens", 0) or 0,
                                "elapsed_s": round(elapsed, 4)})
            text = resp.choices[0].message.content or ""
            return _THINK_BLOCK_RE.sub("", text).strip()
        self._log().append({"prompt": 0, "completion": 0, "total": 0,
                            "elapsed_s": round(time.time() - t0, 4), "error": last_err})
        return ""
