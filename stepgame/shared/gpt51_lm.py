"""
GPT-5.1 drop-in replacement for grid_pipeline.VLLMChatModel.

Same interface (invoke / reset_log / log_size / log_slice / summarize /
push_thinking_budget / pop_thinking_budget) so it can be assigned to
grid_pipeline.lm2 and every existing mode runner uses GPT-5.1 instead of vLLM.

Calls OpenAI gpt-5.1 via chat.completions with:
  - max_completion_tokens (NOT max_tokens; gpt-5.1 rejects max_tokens)
  - reasoning_effort (env GPT51_EFFORT, default "low"); auto-dropped if rejected
  - retries with backoff; never raises (returns "" on persistent failure)
Per-call token usage is logged thread-locally in the same shape vLLM used.
"""
import os, re, time, threading
from openai import OpenAI

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# ----- global cost cap shared across sequential stages via a ledger file -----
# Ledger: one line "uncached_in cached_in out" per real call. gpt-5.1 pricing.
_LEDGER = os.environ.get("GPT51_LEDGER", "gpt51_cost_ledger.txt")
_USD_CAP = float(os.environ.get("GPT51_USD_CAP", "1e9"))
_PRICE_IN = float(os.environ.get("GPT51_PRICE_IN", "1.25"))       # $/1M uncached input
_PRICE_CACHED = float(os.environ.get("GPT51_PRICE_CACHED", "0.125"))  # $/1M cached input
_PRICE_OUT = float(os.environ.get("GPT51_PRICE_OUT", "10.0"))     # $/1M output
_cost_lock = threading.Lock()

def _ledger_baseline():
    u = ca = o = 0
    try:
        with open(_LEDGER) as f:
            for line in f:
                a = line.split()
                if len(a) == 3:
                    u += int(a[0]); ca += int(a[1]); o += int(a[2])
    except FileNotFoundError:
        pass
    return u, ca, o

_base_u, _base_ca, _base_o = _ledger_baseline()
_proc_u = [0]; _proc_ca = [0]; _proc_o = [0]

def _spend_usd():
    return (((_base_u + _proc_u[0]) / 1e6) * _PRICE_IN
            + ((_base_ca + _proc_ca[0]) / 1e6) * _PRICE_CACHED
            + ((_base_o + _proc_o[0]) / 1e6) * _PRICE_OUT)

def _over_budget():
    return _spend_usd() >= _USD_CAP

def _record(uncached, cached, out):
    with _cost_lock:
        _proc_u[0] += uncached; _proc_ca[0] += cached; _proc_o[0] += out
        try:
            with open(_LEDGER, "a") as f:
                f.write(f"{uncached} {cached} {out}\n")
        except Exception:
            pass

def _read_key():
    # Key comes from the environment only (never scraped from source files).
    return os.environ.get("OPENAI_API_KEY", "")

class GPT51ChatModel:
    def __init__(self, model="gpt-5.1", default_max_tokens=4096, effort=None):
        self.model = model
        key = _read_key()
        if not key:
            print("[WARN] OPENAI_API_KEY not set — GPT-5.1 calls will fail.")
        self.client = OpenAI(api_key=key)
        self.default_max_tokens = default_max_tokens
        self.effort = effort if effort is not None else os.environ.get("GPT51_EFFORT", "low")
        self._supports_effort = True
        self._tls = threading.local()

    # ---- thread-local token log (identical shape to VLLMChatModel) ----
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
    # thinking-budget hooks are no-ops for GPT-5.1
    def push_thinking_budget(self, budget):
        pass
    def pop_thinking_budget(self):
        pass

    def _max_tokens(self):
        try:
            return int(os.environ.get("GPT51_MAX_TOKENS", str(self.default_max_tokens)))
        except Exception:
            return self.default_max_tokens

    def _call(self, prompt, use_effort):
        kw = dict(model=self.model,
                  messages=[{"role": "user", "content": prompt}],
                  max_completion_tokens=self._max_tokens())
        if use_effort and self.effort:
            kw["reasoning_effort"] = self.effort
        return self.client.chat.completions.create(**kw)

    def invoke(self, prompt):
        t0 = time.time()
        last_err = ""
        # HARD COST CAP: stop spending once budget is hit
        if _over_budget():
            self._log().append({"prompt": 0, "completion": 0, "total": 0,
                                "elapsed_s": 0.0, "capped": True})
            return ""
        for attempt in range(5):
            try:
                resp = self._call(prompt, self._supports_effort)
            except Exception as e:
                msg = str(e)
                if self._supports_effort and ("reasoning_effort" in msg or "unsupported" in msg.lower()):
                    self._supports_effort = False  # drop and retry immediately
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
            _record(max(0, pt - cached), cached, ct)
            self._log().append({
                "prompt": pt, "completion": ct, "cached": cached,
                "total": getattr(u, "total_tokens", 0) or 0,
                "elapsed_s": round(elapsed, 4),
            })
            text = resp.choices[0].message.content or ""
            return _THINK_BLOCK_RE.sub("", text).strip()
        # persistent failure: log a zero-cost empty call so downstream parses to ""
        self._log().append({"prompt": 0, "completion": 0, "total": 0,
                            "elapsed_s": round(time.time() - t0, 4), "error": last_err})
        return ""
