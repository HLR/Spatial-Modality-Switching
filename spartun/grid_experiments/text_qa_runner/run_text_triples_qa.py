"""
Unified Qwen 3 32B reasoning runner. Three pipelines, all on the same data,
with independent ON/OFF toggles so you can compare apples-to-apples:

   --run-text-only        text-only baseline       (prompts from textonly.ipynb)
   --run-triples          text + extracted triples (prompts from textonly.ipynb)
   --run-grid             3-prompt grid pipeline    (prompts_lib_quat + grid)

Plus the iteration controls you asked for:

   --skip N               skip the first N records
   --limit N              process only N records after the skip

Each pipeline writes its own per-question entry to the output JSONL so you can
score them independently afterwards.

Settings (matches your spartqa_exp notebook):

   OLLAMA_MODEL_NAME = "qwen3:32b"
   OLLAMA_TEMPERATURE = 0.7
   OLLAMA_NUM_PREDICT = 5000

Override via CLI:
   --model qwen3:32b   --temperature 0.7   --num-predict 5000

Example:

   python3 -m gridfix.grid_pipeline \
       --input gridfix/grid_repaired.jsonl \
       --grid-field full_grid_used__repaired \
       --out gridfix/qwen32b_compare.jsonl \
       --skip 0 --limit 10 \
       --run-text-only --run-triples --run-grid
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gridfix.text_prompts import (
    build_yn_text_only_prompt,
    build_yn_text_relations_prompt,
    build_yn_triples_only_prompt,
    build_fr_text_only_prompt,
    build_fr_text_relations_prompt,
    build_fr_triples_only_prompt,
)
from gridfix.prompts_direct import build_direct_yn, build_direct_fr
from gridfix.prompts_semantic import (
    build_direct_yn as build_semantic_yn,
    build_direct_fr as build_semantic_fr,
)


DEFAULT_MODEL = "Qwen/Qwen3-32B-FP8"
DEFAULT_BASE_URL = "http://localhost:8016/v1"
DEFAULT_API_KEY = "EMPTY"            # vLLM ignores it but the SDK requires one
DEFAULT_TEMP = 0.7
DEFAULT_NUM_PREDICT = 5000           # mapped to max_tokens
DEFAULT_FR_CANDIDATES = ["above", "below", "left", "right",
                         "front", "behind", "near", "far",
                         "dc", "ec", "po",
                         "tpp", "ntpp", "tppi", "ntppi"]


# ---------------------------------------------------------------------------
# vLLM client wrapper (OpenAI-compatible)
# ---------------------------------------------------------------------------

class _VLLMClient:
    """vLLM (OpenAI-compatible) shim. `.invoke(prompt)` returns the text and
    stashes the latest token usage on `self.last_usage` (thread-local)."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float, max_tokens: int,
                 enable_thinking: bool = False):
        from openai import OpenAI
        import threading
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        # `last_usage` is per-thread so concurrency doesn't trample it.
        self._tls = threading.local()

    @property
    def last_usage(self) -> Dict[str, int]:
        return getattr(self._tls, "usage", {}) or {}

    def invoke(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": bool(self.enable_thinking),
                },
            },
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self._tls.usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            }
        else:
            self._tls.usage = {}
        return resp.choices[0].message.content or ""


def _make_llm(model: str, base_url: str, api_key: str,
              temperature: float, max_tokens: int,
              enable_thinking: bool = False) -> _VLLMClient:
    return _VLLMClient(base_url=base_url, api_key=api_key, model=model,
                       temperature=temperature, max_tokens=max_tokens,
                       enable_thinking=enable_thinking)


def _import_prompts_lib():
    import importlib
    return importlib.import_module("prompts_lib_quat")


# ---------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------

def _strip_code_fences(t: str) -> str:
    t = re.sub(r"^```(?:json)?\s*", "", (t or "").strip(), flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _strip_think_tags(t: str) -> str:
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.DOTALL).strip()


def try_parse_json_dict(text: str) -> Dict[str, Any]:
    if not text:
        return {"error": "empty"}
    t = _strip_think_tags(text)
    t = _strip_code_fences(t)
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        return {"error": "no_json", "raw": t[:1000]}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"error": "json_parse_fail", "raw": t[:1000]}


def _stable_id(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _check_multi(selected, gold) -> Optional[bool]:
    if selected is None or gold is None:
        return None
    sel = selected if isinstance(selected, list) else [selected]
    g = gold if isinstance(gold, list) else [gold]
    sel = {str(x).strip().lower() for x in sel if x is not None}
    g = {str(x).strip().lower() for x in g if x is not None}
    if not sel or not g:
        return None
    return bool(sel & g)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            return json.load(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, obj: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Single-prompt runner with retry
# ---------------------------------------------------------------------------

def _ollama_with_retry(lm, prompt: str, max_retries: int = 2
                       ) -> Tuple[str, Dict[str, Any], float, Dict[str, int]]:
    """Call vLLM, retrying on:
       - HTTP / connection errors (caught & retried with backoff),
       - empty `selected_option` (parse failure or model didn't answer).
    Returns (raw_text, parsed_dict, total_time_s, usage_dict)."""
    raw = ""
    parsed: Dict[str, Any] = {}
    t_total = 0.0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
             "n_calls": 0, "errors": 0, "last_error": ""}
    for attempt in range(max_retries + 1):
        t0 = time.time()
        try:
            raw = lm.invoke(prompt)
        except Exception as e:
            usage["errors"] += 1
            usage["last_error"] = repr(e)
            t_total += time.time() - t0
            # exponential backoff for HTTP/connection errors
            time.sleep(min(2 ** attempt, 30))
            continue
        t_total += time.time() - t0
        u = getattr(lm, "last_usage", {}) or {}
        usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        usage["completion_tokens"] += u.get("completion_tokens", 0)
        usage["total_tokens"] += u.get("total_tokens", 0)
        usage["n_calls"] += 1
        parsed = try_parse_json_dict(raw)
        sel = parsed.get("selected_option")
        # treat None, empty list, empty string as "no answer" → keep retrying
        if sel is not None and not (isinstance(sel, (list, str)) and len(sel) == 0):
            break
    return raw, parsed, t_total, usage


# ---------------------------------------------------------------------------
# 3-prompt grid pipeline (matches your existing notebook setup)
# ---------------------------------------------------------------------------

def _accumulate_usage(u: Dict[str, int], lm) -> None:
    """Add this client's last_usage into the running totals dict."""
    last = getattr(lm, "last_usage", {}) or {}
    u["prompt_tokens"] = u.get("prompt_tokens", 0) + last.get("prompt_tokens", 0)
    u["completion_tokens"] = u.get("completion_tokens", 0) + last.get("completion_tokens", 0)
    u["total_tokens"] = u.get("total_tokens", 0) + last.get("total_tokens", 0)
    u["n_calls"] = u.get("n_calls", 0) + 1


def run_three_prompt_grid(P, lm, grid_text: str, question: str,
                          candidates: List[str], q_type: str,
                          small: bool = False,
                          max_retries: int = 2) -> Dict[str, Any]:
    timing: Dict[str, float] = {}
    tokens_by_phase: Dict[str, Dict[str, int]] = {
        "grid_interp": {"prompt_tokens": 0, "completion_tokens": 0,
                        "total_tokens": 0, "n_calls": 0},
        "question_plan": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0, "n_calls": 0},
        "answer": {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0, "n_calls": 0},
    }

    if small:
        p1 = P.build_prompt_grid_small_interpretation(grid_text)
    else:
        p1 = P.build_prompt_grid_interpretation(grid_text)

    t = time.time()
    interp_raw = lm.invoke(p1)
    timing["grid_interp_s"] = time.time() - t
    _accumulate_usage(tokens_by_phase["grid_interp"], lm)

    is_yn = str(q_type or "").upper() == "YN"
    if is_yn:
        p2 = P.build_prompt_question_plan_yn(question)
    else:
        p2 = P.build_prompt_question_interpretation(question, candidates)

    t = time.time()
    qplan_raw = lm.invoke(p2)
    timing["question_plan_s"] = time.time() - t
    _accumulate_usage(tokens_by_phase["question_plan"], lm)

    if is_yn:
        p3 = P.build_prompt_grid_answer_yn(
            interp_text=interp_raw, question_plan_json=qplan_raw,
            question=question)
    else:
        p3 = P.build_prompt_grid_answer_from_interp_and_question_plan(
            interp_text=interp_raw, question_plan_json=qplan_raw,
            candidate_answers=candidates)

    ans_raw, ans_parsed, t_ans, ans_usage = _ollama_with_retry(lm, p3, max_retries)
    timing["answer_s"] = t_ans
    # ans_usage already accumulates retry calls
    tokens_by_phase["answer"] = ans_usage

    # totals across the 3 phases
    totals = {"prompt_tokens": 0, "completion_tokens": 0,
              "total_tokens": 0, "n_calls": 0}
    for phase in tokens_by_phase.values():
        for k in totals:
            totals[k] += phase.get(k, 0)

    return {
        "interp_raw": interp_raw,
        "question_plan_raw": qplan_raw,
        "question_plan_parsed": try_parse_json_dict(qplan_raw),
        "answer_raw": ans_raw,
        "answer_parsed": ans_parsed,
        "selected_option": ans_parsed.get("selected_option"),
        "justification": ans_parsed.get("justification"),
        "prompt_ids": {
            "grid_interp": _stable_id(p1),
            "question_plan": _stable_id(p2),
            "answer": _stable_id(p3),
        },
        "timing": timing,
        "tokens_by_phase": tokens_by_phase,
        "tokens": totals,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-field", default="full_grid_used__repaired",
                    help="Field to read grid from (falls back to full_grid_used).")
    ap.add_argument("--small-grid-field", default="pruned_grid_used")
    ap.add_argument("--story-field", default="story")
    ap.add_argument("--relations-field",
                    default="predicted_relations_coref_fixed",
                    help="Field for the extracted triples used by --run-triples.")
    ap.add_argument("--question-list-key", default="questions")

    # iteration controls
    ap.add_argument("--skip", type=int, default=0,
                    help="Skip the first N records.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N records after the skip.")
    ap.add_argument("--limit-questions-per-record", type=int, default=None)

    # the toggles
    ap.add_argument("--run-text-only", action="store_true")
    ap.add_argument("--run-triples", action="store_true",
                    help="Run text + extracted triples baseline.")
    ap.add_argument("--run-triples-only", action="store_true",
                    help="Run extracted triples (NO story) baseline.")
    ap.add_argument("--run-grid", action="store_true",
                    help="Run the 3-prompt grid pipeline on --grid-field.")
    ap.add_argument("--run-pruned-grid", action="store_true",
                    help="Also run the small/pruned grid pipeline.")
    ap.add_argument("--grid-pipeline", choices=("three-prompt", "direct", "both"),
                    default="three-prompt",
                    help="`three-prompt` uses prompts_lib_quat (default). "
                         "`direct` uses the gridfix/prompts_direct.py one-shot "
                         "prompt. `both` runs both pipelines on each question and "
                         "stores them as grid_full_three_prompt / grid_full_direct.")
    ap.add_argument("--grid-format", choices=("sparta", "semantic"),
                    default="sparta",
                    help="`sparta` (default): SPaRT-style Row(k) Col(c) grid; "
                         "answer prompt is prompts_direct. `semantic`: the "
                         "README-style nested-tree + RELATIONS-block grid; "
                         "answer prompt is prompts_semantic (no Row/Col).")

    # model knobs (vLLM-backed by default; talks via OpenAI-compatible API)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                    help="vLLM /v1 endpoint (OpenAI-compatible).")
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMP)
    ap.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT,
                    help="Maps to max_tokens for chat completion.")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=12,
                    help="Number of questions processed in parallel via a "
                         "thread pool.")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Pass chat_template_kwargs={'enable_thinking': True} "
                         "to vLLM. Default: off.")
    ap.add_argument("--resume", action="store_true",
                    help="If the output JSONL already exists, skip questions "
                         "whose pipelines all succeeded and re-run only the "
                         "missing or crashed pipelines.")
    ap.add_argument("--no-resume", action="store_false", dest="resume",
                    help="Always start fresh — delete the output file first.")
    ap.set_defaults(resume=True)

    args = ap.parse_args()

    if not (args.run_text_only or args.run_triples or args.run_triples_only
            or args.run_grid or args.run_pruned_grid):
        ap.error("Pick at least one of --run-text-only / --run-triples / "
                 "--run-triples-only / --run-grid / --run-pruned-grid.")

    lm = _make_llm(args.model, args.base_url, args.api_key,
                   args.temperature, args.num_predict,
                   enable_thinking=args.enable_thinking)
    needs_quat = (args.run_grid or args.run_pruned_grid) and \
        args.grid_pipeline in ("three-prompt", "both")
    P = _import_prompts_lib() if needs_quat else None

    rows = _read_jsonl(args.input)
    if args.skip:
        rows = rows[args.skip:]
    if args.limit is not None:
        rows = rows[: args.limit]

    out_path = Path(args.out)

    # ---- RESUME: read whatever is already in the output JSONL ----
    # Key = (identifier, q_id). Value = the most-recent entry dict.
    # Lets us skip questions whose pipelines all succeeded, and re-run only the
    # missing/failed pipelines for partially-done ones.
    existing: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    if args.resume and out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                k = (e.get("identifier"), e.get("q_id"))
                existing[k] = e   # later lines override earlier
        if existing:
            print(f"[RESUME] loaded {len(existing)} prior entries from {out_path}")
    elif out_path.exists():
        out_path.unlink()

    def _entry_pipeline_ok(entry: Dict[str, Any], key: str) -> bool:
        """A pipeline counts as done iff selected_option is not None."""
        block = entry.get(key)
        if not isinstance(block, dict):
            return False
        return block.get("selected_option") is not None

    counters: Dict[str, Dict[str, int]] = {
        "text_only": {"ran": 0, "correct": 0},
        "text_triples": {"ran": 0, "correct": 0},
        "triples_only": {"ran": 0, "correct": 0},
        "grid_full": {"ran": 0, "correct": 0},
        "grid_full_three_prompt": {"ran": 0, "correct": 0},
        "grid_full_direct": {"ran": 0, "correct": 0},
        "grid_pruned": {"ran": 0, "correct": 0},
    }
    total_questions = 0
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    counters_lock = threading.Lock()
    write_lock = threading.Lock()
    print_lock = threading.Lock()

    # ----- collect every (record, q_idx, q) job up front -----
    jobs: List[Dict[str, Any]] = []
    for rec_idx, rec in enumerate(rows):
        identifier = rec.get("identifier") or rec.get("Context_id") \
            or f"rec_{rec_idx}"
        story = rec.get(args.story_field, [])
        if isinstance(story, str):
            story = [story]
        relations = rec.get(args.relations_field) or []
        full_grid = rec.get(args.grid_field) or rec.get("full_grid_used") or ""
        pruned_grid = rec.get(args.small_grid_field) or ""
        questions = rec.get(args.question_list_key) or []
        if not questions:
            continue
        for q_idx, q in enumerate(questions):
            if args.limit_questions_per_record \
                    and q_idx >= args.limit_questions_per_record:
                break
            jobs.append({
                "rec_idx": rec_idx, "identifier": identifier,
                "story": story, "relations": relations,
                "full_grid": full_grid, "pruned_grid": pruned_grid,
                "q_idx": q_idx, "q": q,
            })
    total_questions = len(jobs)
    print(f"[INFO] total questions to process: {total_questions}  "
          f"(concurrency={args.concurrency}, thinking={'on' if args.enable_thinking else 'off'})")

    def process_question(job: Dict[str, Any]) -> Dict[str, Any]:
        identifier = job["identifier"]
        story = job["story"]; relations = job["relations"]
        full_grid = job["full_grid"]; pruned_grid = job["pruned_grid"]
        q_idx = job["q_idx"]; q = job["q"]
        q_type = q.get("q_type", "YN")
        is_yn = str(q_type).upper() == "YN"
        question = q.get("question") or ""
        gold = q.get("answer")
        candidates = q.get("candidate_answers") \
            or (["Yes", "No"] if is_yn else list(DEFAULT_FR_CANDIDATES))

        # Start from prior entry if resuming.
        prior = existing.get((identifier, q.get("q_id", q_idx)), {})
        entry: Dict[str, Any] = dict(prior) if prior else {}
        entry.update({
            "identifier": identifier,
            "q_id": q.get("q_id", q_idx),
            "q_type": q_type,
            "question": question,
            "gold": gold,
            "candidate_answers": candidates,
            "backend": {
                "backend": "vllm",
                "base_url": args.base_url,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.num_predict,
                "enable_thinking": args.enable_thinking,
            },
        })

        with print_lock:
            tag = " [RESUME]" if prior else ""
            print(f"[{job['rec_idx']+args.skip+1}] {identifier} q{q_idx} ({q_type}){tag} "
                  f"-- {question[:70]}")

        def _bump(name: str, correct: Any):
            with counters_lock:
                counters[name]["ran"] += 1
                counters[name]["correct"] += int(bool(correct))

        def _need(name: str) -> bool:
            """True if this pipeline still needs to run for this question."""
            return not _entry_pipeline_ok(entry, name)

        def _safe(label: str, runner):
            """Run `runner()` inside a try/except so a crashed pipeline doesn't
            kill the whole question. Returns True if it produced an answer."""
            try:
                runner()
                return True
            except Exception as exc:
                with print_lock:
                    print(f"  [{identifier} q{q_idx}] {label} CRASHED: {exc!r}")
                entry.setdefault("_crashes", {})[label] = repr(exc)
                return False

        # ---------------- text only ----------------
        if args.run_text_only and _need("text_only"):
            def _r():
                if is_yn:
                    p = build_yn_text_only_prompt(story, question, candidates)
                else:
                    p = build_fr_text_only_prompt(story, question, candidates)
                raw, parsed, t, usage = _ollama_with_retry(lm, p, args.max_retries)
                sel = parsed.get("selected_option")
                ok = _check_multi(sel, gold)
                entry["text_only"] = {
                    "selected_option": sel, "justification": parsed.get("justification"),
                    "raw": raw, "correct": ok, "time_s": t, "tokens": usage,
                }
                _bump("text_only", ok)
            _safe("text_only", _r)

        if args.run_triples_only and _need("triples_only"):
            def _r():
                if is_yn:
                    p = build_yn_triples_only_prompt(relations, question, candidates)
                else:
                    p = build_fr_triples_only_prompt(relations, question, candidates)
                raw, parsed, t, usage = _ollama_with_retry(lm, p, args.max_retries)
                sel = parsed.get("selected_option")
                ok = _check_multi(sel, gold)
                entry["triples_only"] = {
                    "selected_option": sel, "justification": parsed.get("justification"),
                    "raw": raw, "correct": ok, "time_s": t, "tokens": usage,
                }
                _bump("triples_only", ok)
            _safe("triples_only", _r)

        if args.run_triples and _need("text_triples"):
            def _r():
                if is_yn:
                    p = build_yn_text_relations_prompt(story, relations, question, candidates)
                else:
                    p = build_fr_text_relations_prompt(story, relations, question, candidates)
                raw, parsed, t, usage = _ollama_with_retry(lm, p, args.max_retries)
                sel = parsed.get("selected_option")
                ok = _check_multi(sel, gold)
                entry["text_triples"] = {
                    "selected_option": sel, "justification": parsed.get("justification"),
                    "raw": raw, "correct": ok, "time_s": t, "tokens": usage,
                }
                _bump("text_triples", ok)
            _safe("text_triples", _r)

        if args.run_grid and full_grid.strip():
            want_three = args.grid_pipeline in ("three-prompt", "both")
            want_direct = args.grid_pipeline in ("direct", "both")
            if want_three and _need("grid_full_three_prompt"):
                def _r():
                    run = run_three_prompt_grid(P, lm, full_grid, question,
                                                 candidates, q_type,
                                                 small=False,
                                                 max_retries=args.max_retries)
                    ok = _check_multi(run.get("selected_option"), gold)
                    entry["grid_full_three_prompt"] = {**run, "correct": ok}
                    _bump("grid_full_three_prompt", ok)
                _safe("grid_full_three_prompt", _r)
            if want_direct and _need("grid_full_direct"):
                def _r():
                    if args.grid_format == "semantic":
                        yn_b, fr_b = build_semantic_yn, build_semantic_fr
                    else:
                        yn_b, fr_b = build_direct_yn, build_direct_fr
                    if is_yn:
                        p = yn_b(full_grid, question, candidates)
                    else:
                        p = fr_b(full_grid, question, candidates)
                    raw, parsed, tdir, usage = _ollama_with_retry(lm, p, args.max_retries)
                    sel = parsed.get("selected_option")
                    ok = _check_multi(sel, gold)
                    entry["grid_full_direct"] = {
                        "selected_option": sel, "justification": parsed.get("justification"),
                        "raw": raw, "correct": ok, "time_s": tdir, "tokens": usage,
                    }
                    _bump("grid_full_direct", ok)
                _safe("grid_full_direct", _r)
            if args.grid_pipeline == "three-prompt":
                entry["grid_full"] = entry.get("grid_full_three_prompt", {})
            elif args.grid_pipeline == "direct":
                entry["grid_full"] = entry.get("grid_full_direct", {})

        if args.run_pruned_grid and pruned_grid.strip() and _need("grid_pruned"):
            def _r():
                run = run_three_prompt_grid(P, lm, pruned_grid, question,
                                             candidates, q_type, small=True,
                                             max_retries=args.max_retries)
                ok = _check_multi(run.get("selected_option"), gold)
                entry["grid_pruned"] = {**run, "correct": ok}
                _bump("grid_pruned", ok)
            _safe("grid_pruned", _r)

        with write_lock:
            _append_jsonl(out_path, entry)
        return entry

    # ----- run all jobs through a thread pool -----
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = [ex.submit(process_question, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                e = fut.result()
                completed += 1
                if completed % 10 == 0 or completed == len(jobs):
                    with print_lock:
                        print(f"  [progress] {completed}/{len(jobs)} questions done")
            except Exception as exc:
                with print_lock:
                    print(f"  [ERROR] question raised: {exc!r}")

    # ---- aggregate token & time accounting from the output JSONL ----
    token_totals: Dict[str, Dict[str, int]] = {}
    time_totals: Dict[str, float] = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                for k in ("text_only", "text_triples", "triples_only",
                          "grid_full_three_prompt", "grid_full_direct"):
                    block = e.get(k)
                    if not isinstance(block, dict):
                        continue
                    tok = block.get("tokens") or {}
                    tt = token_totals.setdefault(
                        k, {"prompt_tokens": 0, "completion_tokens": 0,
                            "total_tokens": 0, "n_calls": 0})
                    for tk in tt:
                        tt[tk] += tok.get(tk, 0)
                    if "time_s" in block:
                        time_totals[k] = time_totals.get(k, 0.0) + float(block["time_s"])
                    elif "timing" in block and isinstance(block["timing"], dict):
                        time_totals[k] = time_totals.get(k, 0.0) + sum(
                            float(v) for v in block["timing"].values())

    print("\n" + "=" * 78)
    print(f"records processed   : {len(rows)} (skipped {args.skip})")
    print(f"questions processed : {total_questions}")
    print(f"{'pipeline':<24s} {'correct':<12s} {'rate':<8s} "
          f"{'time(s)':<10s} {'prompt_tok':<12s} {'compl_tok':<11s} {'total_tok'}")
    for k, v in counters.items():
        if not v["ran"]:
            continue
        tot = token_totals.get(k, {})
        ts = time_totals.get(k, 0.0)
        print(f"  {k:<22s} {v['correct']}/{v['ran']:<10d} "
              f"{100*v['correct']/v['ran']:5.1f}%   "
              f"{ts:8.1f}   "
              f"{tot.get('prompt_tokens',0):<12d}"
              f"{tot.get('completion_tokens',0):<11d}"
              f"{tot.get('total_tokens',0)}")
    print(f"wrote : {out_path}")


if __name__ == "__main__":
    main()
