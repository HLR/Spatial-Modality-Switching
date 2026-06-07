"""
The SpaRTUN switching pipeline and command-line entry point. For each instance it computes
trust from a faithfulness check (Q1) and a paraphrase/flip check (Q2), computes complexity
(Q3) with the Table-5 weights, applies the short-circuit, and routes the answer to text or
grid. call_ollama_llama() and call_gpt_5_1() are the model calls,
run_spartun_dataset_one_pretty_json() runs a whole dataset, and the __main__ block tunes the
thresholds on validation and gates the test split.
"""

import os
import sys
import json
import re
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, Future

from openai import OpenAI

# Make the repo root importable so the shared switching core can be used.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.switching.config import COMPLEXITY_CONFIGS          # noqa: E402
from common.switching.complexity import sat, weighted_complexity  # noqa: E402
from common.switching.shortcircuit import (                      # noqa: E402
    GRID, TEXT, after_complexity, after_faithfulness, final_route,
)
from common.switching.trust import trustworthiness              # noqa: E402

# OpenAI client for GPT-5-mini calls (paraphrase / complexity).
# The key is read from OPENAI_API_KEY only (never embedded in source).
_OAI_KEY = os.environ.get("OPENAI_API_KEY", "")
client = OpenAI(api_key=_OAI_KEY) if _OAI_KEY else None
if client is None:
    print("[WARN] OPENAI_API_KEY not set and no fallback — GPT calls will return empty.")

# vLLM (OpenAI-compatible) client for the reasoning model
_VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1")
_VLLM_API_KEY  = os.environ.get("VLLM_API_KEY",  "EMPTY")
_vllm_client = OpenAI(base_url=_VLLM_BASE_URL, api_key=_VLLM_API_KEY)
_VLLM_MODEL_DEFAULT = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-32B-FP8")

# Thread-local that holds the token usage of the most recent model call on this
# worker thread. _timed_call reads it right after the call returns (same thread)
# so per-sub-call token counts can be stored in the JSON records.
import threading as _threading_for_usage
_usage_tls = _threading_for_usage.local()

# --- GPT-5.1 (reasoning=none) helper: when SWITCH_ALL_GPT51=1, route BOTH the
# reasoning calls (call_ollama_llama) and the signal calls (call_gpt_5_1) here. ---
_GPT51_MODEL  = os.environ.get("SWITCH_GPT_MODEL", "gpt-5.1")
_GPT51_EFFORT = os.environ.get("SWITCH_GPT_EFFORT", "none")
_GPT51_MAXOUT = int(os.environ.get("SWITCH_GPT_MAXOUT", "2000"))
def _gpt51_responses(prompt: str) -> str:
    if client is None:
        return ""
    try:
        r = client.responses.create(model=_GPT51_MODEL, input=prompt,
                                    reasoning={"effort": _GPT51_EFFORT},
                                    max_output_tokens=_GPT51_MAXOUT)
        u = getattr(r, "usage", None)
        it = getattr(u, "input_tokens", None) if u else None
        ot = getattr(u, "output_tokens", None) if u else None
        _usage_tls.last = {"prompt_tokens": it, "completion_tokens": ot,
                           "total_tokens": (it+ot) if (it is not None and ot is not None) else None}
        return (r.output_text or "").strip()
    except Exception as e:
        print(f"GPT-5.1 call failed: {e}")
        _usage_tls.last = None
        return '{"justification":"gpt call failed","answer":""}'


def call_ollama_llama(prompt: str,
                      model: str = "llama3.1:8b",
                      temperature: float = 0.0,
                      thinking: Optional[bool] = None) -> str:
    """
    Originally an Ollama wrapper; here re-pointed at our vLLM server
    (Qwen 3 32B FP8) via OpenAI-compatible chat.completions, keeping the same
    signature so downstream callsites do not need to change.

    Thinking mode: pass `thinking=True/False` to override per-call.
    If `thinking is None` we fall back to the VLLM_ENABLE_THINKING env var
    (default: enabled).
    """
    # Route reasoning calls to GPT-5.1 (reasoning=none) when requested.
    if os.environ.get("SWITCH_ALL_GPT51", "").strip() not in ("", "0", "false", "False"):
        return _gpt51_responses(prompt)
    # If caller passed a bare ollama-style model tag (e.g. "qwen3:14b"), ignore
    # it and use the vLLM model instead.
    use_model = _VLLM_MODEL_DEFAULT
    max_tokens = int(os.environ.get("VLLM_MAX_TOKENS", "6000"))
    if thinking is None:
        enable_thinking = os.environ.get("VLLM_ENABLE_THINKING", "1").strip() not in ("0", "false", "False", "")
    else:
        enable_thinking = bool(thinking)
    try:
        t0 = time.perf_counter()
        resp = _vllm_client.chat.completions.create(
            model=use_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}} if enable_thinking else {},
        )
        t1 = time.perf_counter()
        out = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        in_tok  = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        # Record usage on a thread-local so _timed_call can return it (same worker thread).
        _usage_tls.last = {
            "prompt_tokens": in_tok, "completion_tokens": out_tok,
            "total_tokens": (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None,
        }
        elapsed = t1 - t0
        print(
            f"  [vLLM {use_model.split('/')[-1]}] {len(out)} chars "
            f"| in_tok={in_tok} | out_tok={out_tok} | {elapsed:.2f}s"
        )
        return out
    except Exception as e:
        print(f"vLLM call failed: {e}")
        _usage_tls.last = None
        return '{"justification": "vllm call failed", "answer": ""}'


def call_gpt_5_1(prompt: str, model: str = "gpt-5-mini") -> str:
    # Optional backend override: route the "GPT" auxiliary calls (Q2 paraphrase/
    # flip generation, Q3 complexity feature extraction) to the vLLM Llama model
    # instead of GPT-5-mini. Enables the all-Llama signal ablation.
    if os.environ.get("SWITCH_ALL_GPT51", "").strip() not in ("", "0", "false", "False"):
        return _gpt51_responses(prompt)
    if os.environ.get("SWITCH_GPT_AS_LLAMA", "").strip() not in ("", "0", "false", "False"):
        return call_ollama_llama(prompt, model=_VLLM_MODEL_DEFAULT, temperature=0.0, thinking=False)
    if client is None:
        return ""
    try:
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "You are a helpful NLP assistant used for paraphrasing, "
                                "negation, and keyword extraction."
                            ),
                        }
                    ],
                },
                {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
            ],
        )
        u = getattr(response, "usage", None)
        it = getattr(u, "input_tokens", None) if u else None
        ot = getattr(u, "output_tokens", None) if u else None
        _usage_tls.last = {
            "prompt_tokens": it, "completion_tokens": ot,
            "total_tokens": (it + ot) if (it is not None and ot is not None) else None,
        }
        return response.output_text.strip()
    except Exception as e:
        print(f"GPT call failed: {e}")
        _usage_tls.last = None
        return ""


# ============================================================
# 0) TIMING HELPERS
# ============================================================

def _now() -> float:
    return time.perf_counter()

def _secs(t0: float, t1: float) -> float:
    return float(max(0.0, t1 - t0))

def _timed_call(fn, *args, **kwargs):
    t0 = _now()
    out = fn(*args, **kwargs)
    t1 = _now()
    return out, _secs(t0, t1)

def _timed_call_u(fn, *args, **kwargs):
    """Like _timed_call but also returns token usage of the model call
    (captured on the worker thread via _usage_tls). Returns (out, dt, usage)."""
    _usage_tls.last = None
    t0 = _now()
    out = fn(*args, **kwargs)
    t1 = _now()
    usage = getattr(_usage_tls, "last", None)
    return out, _secs(t0, t1), usage

_pool = ThreadPoolExecutor(max_workers=int(os.environ.get("SWITCH_POOL_WORKERS", "12")))

def _submit(fn, *args, **kwargs) -> Future:
    """Submit a timed call and return a Future whose result is (output, dt)."""
    return _pool.submit(_timed_call_u, fn, *args, **kwargs)


def _load_q3_cache():
    """Optional Q3 reuse: if SWITCH_Q3_CACHE points to a prior trust-eval file,
    load {(dataset_id, index): Q3.complexity} so the expensive complexity
    feature-extraction (GPT-5-mini) is reused instead of recomputed."""
    path = os.environ.get("SWITCH_Q3_CACHE", "").strip()
    if not path or not os.path.exists(path):
        return None
    s = open(path).read().strip()
    try:
        recs = json.loads(s); recs = recs if isinstance(recs, list) else [recs]
    except Exception:
        dec = json.JSONDecoder(); recs = []; i = 0; n = len(s)
        while i < n:
            while i < n and s[i] in ' \t\r\n': i += 1
            if i >= n: break
            o, j = dec.raw_decode(s, i); recs.append(o); i = j
    cache = {}
    for r in recs:
        m = r.get("meta", {}) or {}
        comp = (r.get("Q3") or {}).get("complexity")
        if comp is not None and m.get("dataset_id") is not None and m.get("index") is not None:
            cache[(str(m.get("dataset_id")), int(m.get("index")))] = comp
    print(f"[Q3CACHE] loaded {len(cache)} cached complexities from {os.path.basename(path)}")
    return cache

_Q3CACHE = _load_q3_cache()


# ============================================================
# 1) GENERAL NORMALIZATION / PARSING
# ============================================================

def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def normalize_answer_any(ans: str) -> str:
    a = _norm_space(ans).lower()
    a = a.replace("_", " ").replace("-", " ")
    a = re.sub(r"\s+", " ", a).strip()

    if a in {"yes", "y"}:
        return "yes"
    if a in {"no", "n"}:
        return "no"

    a = a.replace("dontknow", "dont know").replace("don't know", "dont know")
    a = re.sub(r"\s+", " ", a).strip()
    return a


def normalize_answer_set(ans: Any) -> frozenset:
    """Normalize a YN/FR answer to a frozenset of label tokens.
    Accepts string ("yes"), list (["above","dc"]), JSON-encoded list,
    or comma-separated string."""
    if ans is None:
        return frozenset()
    if isinstance(ans, list):
        return frozenset(normalize_answer_any(str(x)) for x in ans if str(x).strip())
    s = str(ans).strip()
    if not s:
        return frozenset()
    # Try JSON list
    if s.startswith("[") and s.endswith("]"):
        try:
            j = json.loads(s)
            if isinstance(j, list):
                return frozenset(normalize_answer_any(str(x)) for x in j if str(x).strip())
        except Exception:
            pass
    # Try comma-split
    if "," in s:
        parts = [normalize_answer_any(p) for p in s.split(",") if p.strip()]
        # If most parts look like single-word labels, treat as multi-label
        if len(parts) > 1 and all(len(p.split()) <= 3 for p in parts):
            return frozenset(p for p in parts if p)
    return frozenset({normalize_answer_any(s)})

def extract_json_object(raw: str) -> Dict[str, Any]:
    raw = (raw or "").strip()

    try:
        out = json.loads(raw)
        if isinstance(out, dict):
            return out
    except Exception:
        pass

    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return {"_parse_error": True, "_raw": raw}

    block = m.group(0)
    try:
        return json.loads(block)
    except Exception:
        block2 = re.sub(r",\s*([\]}])", r"\1", block)
        try:
            return json.loads(block2)
        except Exception:
            return {"_parse_error": True, "_raw": raw, "_json_block": block}

def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 2) SPaRTUN HELPERS (story/questions/objects/relations)
# ============================================================

def story_to_text(story_field: Any) -> str:
    if isinstance(story_field, list):
        return " ".join([str(s).strip() for s in story_field if str(s).strip()]).strip()
    return str(story_field or "").strip()

def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]

def objects_id_to_name(objects_info: Dict[str, Any], obj_id: str) -> str:
    oi = (objects_info or {}).get(str(obj_id), None)
    if isinstance(oi, dict):
        fn = str(oi.get("full_name", "")).strip()
        if fn:
            return fn
        gn = str(oi.get("general_name", "")).strip()
        if gn:
            return gn
    return str(obj_id)

def convert_relations_to_readable(
    relations: List[Dict[str, Any]],
    objects_info: Dict[str, Any]
) -> List[Dict[str, Any]]:
    out = []
    for r in relations or []:
        if not isinstance(r, dict):
            continue
        hid = str(r.get("head_id", "")).strip()
        tid = str(r.get("tail_id", "")).strip()
        rel = normalize_answer_any(str(r.get("relation", "")).strip())
        if not hid or not tid or not rel:
            continue
        out.append({
            "head": objects_id_to_name(objects_info, hid),
            "tail": objects_id_to_name(objects_info, tid),
            "relation": rel,
            "head_id": hid,
            "tail_id": tid,
        })
    return out

def relations_to_sentences_verbatim(relations: List[Dict[str, Any]]) -> str:
    lines = []
    for r in relations or []:
        if not isinstance(r, dict):
            continue
        h = str(r.get("head", "")).strip()
        t = str(r.get("tail", "")).strip()
        rel = normalize_answer_any(str(r.get("relation", "")).strip())
        if h and t and rel:
            lines.append(f"- {h} is {rel} of {t}")
    return "\n".join(lines) if lines else "- (none)"


# ============================================================
# 3) MATCH SUPPORT SENTENCES ROBUSTLY
# ============================================================

def _norm_for_match(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s\.\!\?]", "", s)
    return s.strip()

def match_support_sentences_to_story(story_text: str, support_sentences: List[str]) -> List[str]:
    story_sents = split_sentences(story_text)
    story_norm = [_norm_for_match(x) for x in story_sents]

    matched = []
    for ss in support_sentences or []:
        ssn = _norm_for_match(ss)
        if not ssn:
            continue

        if ssn in story_norm:
            matched.append(story_sents[story_norm.index(ssn)])
            continue

        best_i = None
        for i, sn in enumerate(story_norm):
            if ssn in sn or sn in ssn:
                best_i = i
                break
        if best_i is not None:
            matched.append(story_sents[best_i])

    out, seen = [], set()
    for s in matched:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def match_selected_support_sentences(
    candidate_sentences: List[str],
    selected_sentences: List[str],
    max_sentences: int = 2,
) -> List[str]:
    cleaned_candidates = [s.strip() for s in (candidate_sentences or []) if isinstance(s, str) and s.strip()]
    cleaned_selected = [s.strip() for s in (selected_sentences or []) if isinstance(s, str) and s.strip()]

    if not cleaned_candidates:
        return []
    if not cleaned_selected:
        return cleaned_candidates[:max_sentences]

    candidate_norm = [_norm_for_match(s) for s in cleaned_candidates]
    matched = []
    for sentence in cleaned_selected:
        sent_norm = _norm_for_match(sentence)
        if not sent_norm:
            continue
        if sent_norm in candidate_norm:
            matched.append(cleaned_candidates[candidate_norm.index(sent_norm)])
            continue
        for idx, cand_norm in enumerate(candidate_norm):
            if sent_norm in cand_norm or cand_norm in sent_norm:
                matched.append(cleaned_candidates[idx])
                break

    out, seen = [], set()
    for sentence in matched:
        if sentence not in seen:
            out.append(sentence)
            seen.add(sentence)
        if len(out) >= max_sentences:
            break

    if not out:
        return cleaned_candidates[:max_sentences]
    return out[:max_sentences]


# ============================================================
# 4) ABLATION (remove support sentences)
# ============================================================

def build_ablated_story_remove_sentences(story_text: str, support_sentences: List[str]) -> Tuple[str, Dict[str, Any]]:
    sents = split_sentences(story_text)
    support_set = [ss.strip() for ss in (support_sentences or []) if isinstance(ss, str) and ss.strip()]

    if not support_set:
        return story_text, {"removed_any": False, "removed_indices": [], "removed_sentences": []}

    removed_indices, removed_sentences, keep = [], [], []
    for i, s in enumerate(sents):
        if any(ss == s for ss in support_set):
            removed_indices.append(i)
            removed_sentences.append(s)
        else:
            keep.append(s)

    ablated = " ".join(keep).strip()
    return ablated, {
        "removed_any": bool(removed_indices),
        "removed_indices": removed_indices,
        "removed_sentences": removed_sentences
    }


# ============================================================
# 5) PROMPTS (SPaRTUN-aligned)
# ============================================================

SEMANTICS_BLOCK = r"""
Relations (X relative to Y):
- left/right/above/below/front/behind: directions.
- near/far: proximity.
- dc: disconnected. ec: touching. po: partial overlap.
- ntpp: X strictly inside Y (no boundary contact). tpp: X inside Y AND touching boundary.
- ntppi: X contains Y (no boundary contact). tppi: X contains Y AND touching boundary.
- "X is in Y" / "Y covers X" / "Y has X" without touch cue => ntpp (default: no touch).
- "X is inside and touching Y" / "X is within and touches Y" => tpp (boundary contact).
- ONLY choose tpp/tppi when the text EXPLICITLY says "touching", "inside and touching", or "touching boundary". Otherwise default to ntpp/ntppi.
- "C has O" = "O is in C" (same fact, different direction).
""".strip()


def prompt_q1_baseline_and_support_sentences_spartun(
    story_text: str,
    question: str,
    candidate_answers: List[str]
) -> str:
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    options_list = ", ".join(sorted(set(cand)))
    return f"""
Return EXACTLY this JSON:
{{
  "support_sentences": ["<verbatim STORY sentence>", "..."]
  "justification": "<reason using ONLY STORY>",
  "answer": "<Choose all the options that fit from here: {options_list}>",
}}

Rules:
- USE ONLY the STORY below.
- support_sentences MUST be copied verbatim as full sentences from STORY.
- List every sentence you actually consulted to arrive at your answer.
  Even a sentence you only glanced at for context counts.  Small cues that
  help interpret a relation, establish what an entity refers to, or tell
  you the layout of a container all matter — include those.  Pick more
  than just a few.
- The kinds of sentences that usually deserve inclusion:
  * Sentences that directly state the asked relation or fact.
  * Sentences that resolve coreferences (when a relevant sentence uses
    "this box", "it", "the object", "that one", "the medium yellow apple",
    also include the sentence that introduces or names the referent).
  * Sentences establishing containment or nesting (e.g., "X is in Y",
    "Y covers Z") when the question reasons through containers.
  * For quantifier questions ("all", "every", "any", "no", "a" + noun),
    sentences mentioning entities of the quantified type — pick the
    ones that meaningfully affect the count.
  * For multi-hop questions, sentences along the reasoning chain,
    including intermediate links.
- At the same time, DO leave out sentences that play no role at all —
  truly unrelated facts about entities the question never asks about.
  We need the selection to be a meaningful subset of the story, not the
  whole story; only the sentences you actually used should appear.
- Do NOT invent sentences.
- The answer MUST be exactly one option from the list.
- You MUST always provide a concrete answer from the options. Do NOT leave answer empty or blank.
- Even if the reasoning is complex, commit to the best-supported option.

{SEMANTICS_BLOCK}

STORY:
<<<STORY>>>
{story_text}
<<<END STORY>>>

QUESTION:
{question}
""".strip()

def prompt_answer_only_allow_dontknow_spartun(
    text_block: str,
    question: str,
    candidate_answers: List[str]
) -> str:
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    opts = sorted(set(cand + ["dont know"]))
    options_list = ", ".join(opts)
    return f"""
Return EXACTLY this JSON:
{{
  "justification": "<short reasoning using ONLY the provided text>",
  "answer": "<Choose all the options that fit of: {options_list}>"
}}

Rules:
- USE ONLY the given text.
- If insufficient to determine a unique answer, return "dont know".
- Do NOT guess.

{SEMANTICS_BLOCK}

TEXT:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()

def prompt_answer_forced_spartun(
    text_block: str,
    question: str,
    candidate_answers: List[str]
) -> str:
    """Sufficiency prompt: forces model to pick from candidate answers (no 'dont know').
    Used for Q1-S to test whether support sentences are sufficient."""
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    options_list = ", ".join(sorted(set(cand)))
    return f"""
Return EXACTLY this JSON:
{{
  "justification": "<short reasoning using ONLY the provided text>",
  "answer": "<one of: {options_list}>"
}}

Rules:
- USE ONLY the given text.
- You MUST pick exactly one of the listed options based on the text.
- Reason carefully from what the text states or implies.

{SEMANTICS_BLOCK}

TEXT:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()

def build_symbolic_QA_prompt_spartun(
    story_text: str,
    question_text: str,
    candidate_answers: List[str]
) -> str:
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    options_list = ", ".join(sorted(set(cand)))
    options_json = json.dumps(sorted(set(cand)), ensure_ascii=False)

    return f"""
Return EXACTLY this JSON:
{{
  "justification": "<give your reason>",
  "selected_option": <one option for YES/NO questions, OR a JSON list of every label that holds for this specific subject↔reference pair on multi-label fill-in questions>
}}

Rules:
- USE ONLY the STORY.
- Containment: "X is in Y" => X is ntpp/tpp of Y. "Y has X" => Y is ntppi/tppi of X.
- If no boundary-touch cue, prefer ntpp/ntppi.
- dc=disconnected, ec=touching, po=partial overlap.
- For YES/NO style questions (options = yes/no): return a single string.
- For fill-in spatial questions ("where is X relative to/regarding Y?",
  "what is the position of X relative to Y?", multi-label option set):
  return a JSON list. Two things to balance:
    (i)  If the question is asking for the relations/position between a
         specific subject and reference pair, CHECK whether more than one
         label applies simultaneously. Spatial relations are often
         co-occurring (e.g., a box can be ABOVE + RIGHT + DC from another
         object at the same time). Include EVERY such label that genuinely
         holds for THIS pair from the story — don't truncate.
    (ii) Be selective: a label that "might" apply in general but you cannot
         verify from the story should be omitted. Prefer a shorter accurate
         list to a longer speculative one. A single label is the right
         answer when only one truly holds.
  If a containment label (tpp/ntpp/tppi/ntppi) holds, do NOT also list any
  directional label.
- You MUST always produce a concrete answer. Do NOT leave selected_option empty or blank.
- Even if the reasoning requires multi-hop inference, commit to the best-supported answer.

STORY:
{story_text}

Question:
{question_text}


{SEMANTICS_BLOCK}

Options: {options_json}
""".strip()

def build_text_only_with_relations_prompt_from_inst_spartun(inst: Dict[str, Any]) -> str:
    cand = [normalize_answer_any(x) for x in (inst.get("candidate_answers") or []) if str(x).strip()]
    options_list = ", ".join(sorted(set(cand)))
    options_json = json.dumps(sorted(set(cand)), ensure_ascii=False)

    rels_block = relations_to_sentences_verbatim(inst.get("relations", []))
    story = str(inst.get("story", "") or "").strip()
    question = str(inst.get("question", "") or "").strip()

    return f"""
Return EXACTLY this JSON:
{{
  "justification": "<reason using ONLY the RELATIONS list (story only if tie-break)>",
  "selected_option": <one option for YES/NO questions, OR a JSON list of every label that holds for this specific subject↔reference pair on multi-label fill-in questions>
}}

Source of truth:
- USE ONLY the RELATIONS list below to answer. Ignore the STORY unless a tie-break is needed.
- If relations are insufficient, use STORY only to break ties; otherwise abstain from guessing and pick the best supported.
- For YES/NO style questions (options = yes/no): return a single string.
- For fill-in spatial questions ("where is X relative to/regarding Y?",
  "what is the position of X relative to Y?", multi-label option set):
  return a JSON list. Two things to balance:
    (i)  Spatial relations often co-occur for the same pair (e.g., ABOVE +
         RIGHT + DC + FAR can ALL hold between two objects simultaneously).
         If the question is asking for the relations between a specific
         subject and reference pair, CHECK whether multiple labels apply
         and include EVERY label that genuinely holds for THIS pair
         from the relations list — don't truncate.
    (ii) Be selective: a label that "might" apply in general but you cannot
         verify from the RELATIONS list should be omitted. Prefer a shorter
         accurate list to a longer speculative one. A single label is the
         right answer when only one truly holds.
  If a containment label (tpp/ntpp/tppi/ntppi) holds, do NOT also list any
  directional label.
- You MUST always produce a concrete answer. Do NOT leave selected_option empty or blank.
- Even if multi-hop reasoning is needed, commit to the best-supported answer.

RELATIONS:
{rels_block}

STORY (ignore unless needed):
{story}

Question:
{question}

{SEMANTICS_BLOCK}

How to compute BEFORE you output (brief internal steps, do not include in JSON):
1) Understand all relations.
2) Determine the asked relation/answer for the subject↔reference pair.
3) Pick the single yes/no, or the list of confidently-applicable labels from {options_json}.
4) Output ONLY the JSON.
""".strip()

def prompt_unified_paraphrase_and_flip(
    support_sentences: List[str],
    question: str,
    story_text: str = ""
) -> str:
    """Unified GPT prompt: generates 3 paraphrase levels + flipped question in one call."""
    support_text = " ".join([s.strip() for s in (support_sentences or []) if isinstance(s, str) and s.strip()]).strip()
    support_list = "\n".join(
        [f"- {s.strip()}" for s in (support_sentences or []) if isinstance(s, str) and s.strip()]
    ).strip() or "- (none)"
    story_block = (story_text or "").strip()
    return f"""
Rewrite the SUPPORT TEXT and QUESTION into 3 paraphrase levels, generate a flipped variant, choose up to 2 support sentences for answering the flipped question, and provide the expected answer.

Return ONLY JSON:
{{
  "support": {{
    "simple": "...",
    "hinted": "...",
    "canonical": "..."
  }},
  "question": {{
    "simple": "...",
    "hinted": "...",
    "canonical": "..."
  }},
  "flip_support_sentences": ["<verbatim support sentence>", "..."],
  "flipped_question": "<entity-swapped or negated question>",
  "flip_type": "entity_swap | yesno_negation | none",
  "flip_expected_answer": "<the correct answer to the flipped question given ONLY the flip_support_sentences>"
}}

Rules:
- Do NOT add or remove facts.
- Paraphrases must preserve semantics.
- Flipped question must preserve semantics but swap the two queried entities.
- For YES/NO questions: negate the question.

Flip support sentence selection (CRITICAL):
- Choose at most 2 support sentences for the flip question.
- flip_support_sentences MUST be copied verbatim from the support sentence list below.
- Pick the minimal set needed to answer the flipped question.
- The selected sentences MUST be self-contained: a reader seeing ONLY those 1-2 sentences (and nothing else) must be able to answer the flipped question.
- AVOID sentences that rely on coreferences (pronouns like "it", "they", "the object") whose antecedent is in a different sentence you did NOT select. If a sentence uses a pronoun, either pick the antecedent sentence too (within the 2-sentence limit) or pick a different sentence that names entities explicitly.
- If no 2-sentence subset is self-contained enough, pick the best available and note this.

Flip expected answer (CRITICAL FORMAT):
- After selecting the flip_support_sentences and flipped_question, answer the flipped question.
- For entity_swap: invert the spatial relation (left↔right, above↔below, front↔behind, ntpp↔ntppi, tpp↔tppi). Relations dc, ec, po, near, far stay the same.
- For yesno_negation: flip yes↔no.
- flip_expected_answer MUST use ONLY these formal relation terms:
  dc, ec, po, ntpp, ntppi, tpp, tppi, left, right, above, below, front, behind, near, far, yes, no
- Map natural language to formal terms:
  "covered by" / "inside" / "within" / "in" → ntpp
  "covers" / "contains" / "has" → ntppi
  "inside and touching" / "within and touches" → tpp
  "contains and touches boundary" → tppi
  "disconnected" → dc; "touching" → ec; "overlaps" → po
- If TWO or more options are BOTH valid (e.g., "disconnected and far"), return as a JSON list: ["dc", "far"]
- NEVER use natural language phrases like "covered by", "is inside", "within" as the answer.
- Preserve containment direction strictly.

SUPPORT:
<<<SUPPORT>>>
{support_text}
<<<END SUPPORT>>>

SUPPORT SENTENCE LIST:
<<<SUPPORT SENTENCES>>>
{support_list}
<<<END SUPPORT SENTENCES>>>

QUESTION:
<<<QUESTION>>>
{question}
<<<END QUESTION>>>

FULL STORY (use for additional context when determining flip_expected_answer):
<<<STORY>>>
{story_block}
<<<END STORY>>>
""".strip()
def prompt_q2_answer_from_text_spartun(text_block: str, question: str, candidate_answers: List[str]) -> str:
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    opts = sorted(set(cand + ["dont know"]))
    options_list = ", ".join(opts)
    return f"""
Return EXACTLY this JSON:
{{
  "answer": "<one of: {options_list}>",
  "justification": "<short reasoning using ONLY the text>"
}}

Rules:
- USE ONLY the TEXT.
- Think step-by-step: identify every entity mentioned, then trace the spatial chain carefully.
- If the question swaps entities compared to what the text states, invert the relation accordingly (e.g. "A is below B" means "B is above A").
- You MUST commit to a concrete spatial answer whenever the text provides ANY relevant information. Reason through it even if it requires multi-hop inference.
- Only return "dont know" as an absolute last resort when the text contains genuinely NO information about either entity.
- Treat containment paraphrases as equivalent: "C has O" == "O is in C" (keep container/object direction correct).

{SEMANTICS_BLOCK}

TEXT:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()


def prompt_q2_answer_no_dontknow_spartun(text_block: str, question: str, candidate_answers: List[str]) -> str:
    """Q2 paraphrase prompt: forces model to pick from candidate answers (no 'dont know').
    Used to measure paraphrase stability without the model escaping to 'dont know'."""
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    opts = sorted(set(cand))
    options_list = ", ".join(opts)
    return f"""
Return EXACTLY this JSON:
{{
  "answer": "<one of: {options_list}>",
  "justification": "<short reasoning using ONLY the text>"
}}

Rules:
- USE ONLY the TEXT.
- You MUST pick exactly one of the listed options.
- Reason carefully and pick the best-supported answer.
- Treat containment paraphrases as equivalent: "C has O" == "O is in C" (keep container/object direction correct).

QUANTIFIER GUIDANCE (apply when the question uses "all", "every", "any",
"no", or an indefinite article like "a"/"an" before a noun phrase):
- Translate the question into ∀ / ∃ form before answering.
    "Are ALL X P Y?"   → for every X, predicate P with Y must hold.
    "Is ANY X P Y?"    → at least one X satisfies P with Y.
    "Is X P A Y?"      → at least one Y witness exists (∃).
    "Are ALL X P ALL Y?" → for every (X, Y) pair, P must hold.
- To answer YES to a ∀ claim, you must justify it for EVERY element
  in scope.  A single counterexample makes the answer NO.
- To answer NO to an ∃ claim, you must rule out EVERY candidate.
  A single witness makes the answer YES.
- For "X south of A Y of the same type", the witness MUST be a different
  entity from X — X cannot be its own witness.

{SEMANTICS_BLOCK}

TEXT:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()


def prompt_flip_question_rewrite_spartun(
    original_question: str,
    entity_a_name: str,
    entity_b_name: str
) -> str:
    return f"""
You will rewrite a spatial question by swapping the two queried entities.

Return ONLY JSON:
{{
  "flipped_question": "<question with entities swapped>",
  "note": "<short note about what you did>"
}}

Key semantics (especially containment):
{SEMANTICS_BLOCK}

Rules:
- Keep the question type the same (Yes/No remains Yes/No; free-response remains free-response).
- Do NOT change facts or add new facts.
- ONLY swap which entity is the reference vs target.
- Use these exact entity surface forms when possible:
  EntityA: "{entity_a_name}"
  EntityB: "{entity_b_name}"

Containment correctness (MUST follow):
- If the meaning is “X contains Y” (has/contains/covers/includes; ntppi/tppi), keep X as the container and Y as the contained object.
- If the meaning is “Y is in X” (ntpp/tpp), keep Y as the inside object and X as the container.
- Equivalent forms are allowed and should be treated as consistent:
  “Is Y in X?” ⇔ “Does X contain Y?” ⇔ “Does X have Y?”
- Forbidden: accidentally reversing container/object (“Is X in Y?”) unless the original said so.

Original question:
<<<Q>>>
{original_question}
<<<END Q>>>
""".strip()

def prompt_negate_yesno_question_spartun(original_question: str) -> str:
    return f"""
You will rewrite a YES/NO question into its NEGATED form so that the correct answer flips (yes <-> no).

Return ONLY JSON:
{{
  "negated_question": "<negated yes/no question>",
  "note": "<short note>"
}}

Key semantics (especially containment):
{SEMANTICS_BLOCK}

Rules:
- Preserve meaning except for adding/removing negation so the answer flips.
- Keep it a yes/no question.
- Do NOT add new facts.
- If the question is "Is there X in Y?" you may rewrite as:
  - "Is there NOT X in Y?" OR "Does Y NOT have X?"
- If the question already contains negation, remove it (double-negation cancellation) so that the answer flips.
- Keep entity mentions and containers the same.
- IMPORTANT: use containment equivalences correctly:
  "Y has X" ⇔ "X is in Y" (do NOT reverse container/object).

Original question:
<<<Q>>>
{original_question}
<<<END Q>>>
""".strip()




# ============================================================
# 6) Q2 FLIP EXPECTATION LOGIC (inverse vs same)
# ============================================================

INVERSE_REL = {
    "left": "right", "right": "left",
    "above": "below", "below": "above",
    "front": "behind", "behind": "front",
    "tpp": "tppi", "tppi": "tpp",
    "ntpp": "ntppi", "ntppi": "ntpp",
}
SAME_ON_FLIP = {"dc", "ec", "po", "near", "far"}  # symmetric under swap

def _parse_multi_answer(expected: str) -> set:
    """Parse expected answer which may be single or list like '["dc", "far"]'."""
    if not expected or not isinstance(expected, str):
        return set()
    e = expected.strip()
    # Try parsing as JSON list
    if e.startswith("["):
        try:
            items = json.loads(e)
            if isinstance(items, list):
                return {normalize_answer_any(str(x)) for x in items if str(x).strip()}
        except Exception:
            pass
    # Try comma-separated
    if "," in e:
        parts = [normalize_answer_any(p.strip()) for p in e.split(",") if p.strip()]
        if len(parts) > 1:
            return {p for p in parts if p}
    # Single answer
    n = normalize_answer_any(e)
    return {n} if n else set()

def expected_flipped_answer(original: str) -> Tuple[Optional[str], str]:
    o = normalize_answer_any(original)
    if o in INVERSE_REL:
        return INVERSE_REL[o], "inverse"
    if o in SAME_ON_FLIP:
        return o, "same"
    return None, "unsupported"


# ============================================================
# 7) SCORING HELPERS
# ============================================================

def _extract_selected_option_any(raw_or_dict: Any) -> str:
    if isinstance(raw_or_dict, dict):
        for k in ["selected_option", "answer"]:
            v = raw_or_dict.get(k, None)
            if isinstance(v, str) and v.strip():
                return normalize_answer_any(v)
        return ""

    if isinstance(raw_or_dict, str) and raw_or_dict.strip():
        obj = extract_json_object(raw_or_dict)
        if isinstance(obj, dict):
            for k in ["selected_option", "answer"]:
                v = obj.get(k, None)
                if isinstance(v, str) and v.strip():
                    return normalize_answer_any(v)
    return ""

def compute_correct_spartun(selected: str, gt: str, candidate_answers: List[str]) -> Optional[bool]:
    gt_n = normalize_answer_any(gt)
    sel_n = normalize_answer_any(selected)
    if not gt_n:
        return None

    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    cand_set = set(cand + ["dont know"])

    if sel_n not in cand_set:
        return False
    return bool(sel_n == gt_n)

def stability_maxfreq(answers: List[Any]) -> float:
    """Compute stability via set-equality of answers (supports multi-label).
    Each answer is normalized to a frozenset of labels; two answers count as
    the same when their sets are equal."""
    cleaned = []
    for a in answers:
        s = normalize_answer_set(a)
        if s:
            cleaned.append(s)
    if not cleaned:
        return 0.0
    counts: Dict[frozenset, int] = {}
    for s in cleaned:
        counts[s] = counts.get(s, 0) + 1
    maxf = max(counts.values())
    return float(maxf / len(cleaned))

def _bool_to_float(x: Optional[bool]) -> float:
    if x is True:
        return 1.0
    if x is False:
        return 0.0
    return 0.0

# ---------- NEW: YES/NO detection + inversion ----------
def _is_yesno_candidate_set(candidate_answers: List[str]) -> bool:
    cand = [normalize_answer_any(x) for x in (candidate_answers or []) if str(x).strip()]
    s = set(cand)
    return s.issubset({"yes", "no"}) and (("yes" in s) or ("no" in s))

def _invert_yesno(ans: str) -> Optional[str]:
    a = normalize_answer_any(ans)
    if a == "yes":
        return "no"
    if a == "no":
        return "yes"
    return None

# ---------- NEW: deterministic entity swap (no “didn’t really flip”) ----------
def deterministic_swap_entities_in_question(question: str, a_name: str, b_name: str) -> Optional[str]:
    """
    Swaps occurrences of a_name and b_name in question using placeholders (case-insensitive).
    Returns swapped question if both appear; else None.
    """
    if not question or not a_name or not b_name:
        return None

    q = question
    # find both (case-insensitive)
    if re.search(re.escape(a_name), q, flags=re.IGNORECASE) is None:
        return None
    if re.search(re.escape(b_name), q, flags=re.IGNORECASE) is None:
        return None

    A = "__ENT_A__"
    B = "__ENT_B__"

    q1 = re.sub(re.escape(a_name), A, q, flags=re.IGNORECASE)
    q2 = re.sub(re.escape(b_name), B, q1, flags=re.IGNORECASE)
    q3 = q2.replace(A, b_name).replace(B, a_name)
    return q3


# ============================================================
# 8) COMPLEXITY VIA GPT-5-mini (entities + hard language + coref burden)
#    FIX: calibrate difficulty ranges + post-process caps
# ============================================================

def prompt_complexity_spartun_via_gpt(
    story_text: str,
    question: str,
    support_sentences: List[str]
) -> str:
    support_text = " ".join([s.strip() for s in (support_sentences or []) if isinstance(s, str) and s.strip()]).strip()
    return f"""
Analyze the STORY, QUESTION, and SUPPORT TEXT and return features for complexity.

Return ONLY JSON:
{{
  "num_entities": <int>,
  "entities": ["<canonical entity mention>", "..."],
  "coref_difficulty": <float 0..1>,
  "hard_language": {{
    "items": [
      {{"span":"<exact phrase>", "type":"clock|direction|coref", "difficulty": <float 0..1>}}
    ]
  }},
  "notes": "<short note>"
}}

IMPORTANT CALIBRATION (please follow):
- Use *moderate* difficulty values by default.
- Reserve very high scores ONLY for truly hard cases.

QUANTIFIER-AWARE LOWERING:
- If the QUESTION contains a universal or existential quantifier — i.e.,
  "all", "every", "any", "no" + noun, "is a / are a / does a", "is there",
  "do all", "does every", "is/are X over/under/inside/touching all/any …" —
  then the downstream answering pipeline applies an *explicit* quantifier
  handler.  In that case, the LINGUISTIC burden of those expressions
  should be rated LOWER (treat the question as if the quantifier
  expression itself is well-understood).  Concretely:
  - For hard_language items that are quantifier phrases or surround a
    quantifier, cap each item's difficulty at ≤0.20.
  - Reduce coref_difficulty by roughly half compared to what you would
    rate for the same story without quantifier in the question.
- This adjustment ONLY applies when the QUESTION uses a quantifier.
  Non-quantifier questions are scored normally.

Recommended ranges (use these AFTER the quantifier-aware adjustment above):
- coref spans:
  - Explicit named entity with number (e.g., "medium yellow apple number one"): 0.05–0.20
  - Mild coref (e.g., "this box", "that one", "the medium yellow apple"): 0.25–0.55
  - Heavy / multi-step coref (e.g., "the box above the medium yellow apple", chained anaphora): 0.60–0.85 (rare)
- direction spans:
  - Simple (left/right/above/below/north/south/east/west): 0.10–0.40
  - Chained/composed directions (multi-hop): 0.45–0.70
  - Clock positions (3 o'clock etc.): 0.35–0.70
- coref_difficulty overall:
  - keep typical values in 0.25–0.60; >0.75 should be rare and justified.

Guidelines:
- "entities" should be object mentions (e.g., "box one", "medium yellow apple", ...).
- num_entities should match unique entities you list.
- "coref_difficulty" estimates how much coreference is needed overall.

STORY:
<<<STORY>>>
{story_text}
<<<END STORY>>>

SUPPORT TEXT:
<<<SUPPORT>>>
{support_text}
<<<END SUPPORT>>>

QUESTION:
<<<QUESTION>>>
{question}
<<<END QUESTION>>>
""".strip()

def _cap_difficulty(span: str, typ: str, diff: float) -> float:
    """
    Post-process to avoid runaway 0.9-ish scores unless truly warranted.
    This matches your preference: medium-range by default.
    """
    diff = _clip01(diff)
    s = (span or "").lower()

    is_clock = ("o'clock" in s) or re.search(r"\b\d+\s*o\s*clock\b", s) is not None

    if typ == "coref":
        # keep coref mostly <= ~0.55 unless it’s clearly chained (heuristic)
        chained = any(k in s for k in ["above", "below", "left", "right", "front", "behind"]) and ("box" in s)
        cap = 0.80 if chained else 0.55
        return float(min(diff, cap))

    if typ == "direction":
        # simple directions should not be huge
        cap = 0.70 if is_clock else 0.45
        return float(min(diff, cap))

    if typ == "clock":
        return float(min(diff, 0.80))

    return diff

def extract_complexity_features_spartun(
    story_text: str,
    question: str,
    support_sentences: List[str],
    gpt_model: str = "gpt-5-mini"
) -> Dict[str, Any]:
    prompt = prompt_complexity_spartun_via_gpt(story_text, question, support_sentences)
    raw, dt = _timed_call(call_gpt_5_1, prompt, model=gpt_model)
    parsed = extract_json_object(raw)

    try:
        num_entities = int(parsed.get("num_entities", 0))
    except Exception:
        num_entities = 0

    entities = parsed.get("entities", [])
    if not isinstance(entities, list):
        entities = []

    try:
        coref = float(parsed.get("coref_difficulty", 0.0))
    except Exception:
        coref = 0.0
    coref = _clip01(coref)

    hard = (parsed.get("hard_language", {}) or {})
    items = hard.get("items", [])
    if not isinstance(items, list):
        items = []

    clean_items = []
    ds = []
    for it in items:
        if not isinstance(it, dict):
            continue
        span = str(it.get("span", "")).strip()
        typ = str(it.get("type", "")).strip().lower()
        try:
            diff = float(it.get("difficulty", 0.0))
        except Exception:
            diff = 0.0
        if not span:
            continue
        if typ not in {"clock", "direction", "coref"}:
            typ = "direction"

        # cap/squash
        diff = _cap_difficulty(span, typ, diff)

        clean_items.append({"span": span, "type": typ, "difficulty": diff})
        ds.append(diff)

    # aggregate hard_language score (already capped at item-level)
    if ds:
        hard_score = _clip01(0.6 * max(ds) + 0.4 * (sum(ds) / len(ds)))
        hard_note = "ok"
    else:
        hard_score = 0.0
        hard_note = "no_items"

    # cap overall coref difficulty to avoid 0.9 spikes unless the model REALLY insists
    coref = float(min(coref, 0.70))

    return {
        "prompt": prompt,
        "raw": raw,
        "parsed": parsed,
        "timing_sec": float(dt),
        "features": {
            "num_entities": int(max(0, num_entities)),
            "entities": entities,
            "coref_difficulty": float(coref),
            "hard_language_items": clean_items,
            "hard_language_score": float(hard_score),
            "hard_language_status": hard_note,
        }
    }

def compute_complexity_spartun(
    story_text: str,
    question: str,
    support_sentences: List[str],
    gpt_model: str = "gpt-5-mini",
    reasoning_model_name: str = "",
    k_hop: Optional[int] = None,
) -> Dict[str, Any]:
    """Paper-aligned complexity for SpaRTUN (Table 5).

    Weights and saturation caps come from the shared config
    (``common.switching.config.SPARTUN``), so the code can never drift from the
    paper: SB .11 / SD 0 / CL .11 / HL .33 / DB 0 / EL .11 / CF .33, with SB
    cap c=3 and EL cap c=10.  SD and DB are 0 for SpaRTUN (no hidden support
    chain among controlled distractors; RCC8/directional inventory has no
    diagonal labels).  HL already uses 0.6·max + 0.4·mean (see extract_features).
    """
    cfg = COMPLEXITY_CONFIGS["spartun"]
    caps = cfg.caps

    # SB — support burden (model-extracted Q1 supports).
    k_support = len([s for s in (support_sentences or []) if isinstance(s, str) and s.strip()])
    support_burden = sat(k_support, caps["SB"])

    g = extract_complexity_features_spartun(
        story_text=story_text,
        question=question,
        support_sentences=support_sentences,
        gpt_model=gpt_model
    )
    f = g["features"]

    # EL — entity load. c = dataset median num_entities (~10).
    num_entities = int(f.get("num_entities", 0))
    entity_load = sat(float(num_entities), caps["EL"])

    # CF — coreference difficulty, direct from GPT (capped upstream).
    coref_raw = float(f.get("coref_difficulty", 0.0))
    coref_effective = _clip01(coref_raw)

    # HL — already 0.6·max + 0.4·mean in extract_complexity_features_spartun
    hard_lang = float(f.get("hard_language_score", 0.0))

    # CL — chain length, anchored to the actual problem hop count
    # (k_hop is reasoning_steps from question_info; comes through meta).
    cl_kh = int(k_hop) if (k_hop is not None and isinstance(k_hop, (int, float)) and k_hop >= 0) else 0
    chain_length = sat(float(cl_kh), caps["CL"])

    # DB — diagonal burden. SpaRTUN has no diagonal labels → 0.
    diagonal_burden = 0.0

    # Combine with the Table-5 weights (single shared aggregation).
    agg = weighted_complexity({
        "SB": support_burden, "SD": 0.0, "CL": chain_length, "HL": hard_lang,
        "DB": diagonal_burden, "EL": entity_load, "CF": coref_effective,
    }, cfg)
    complexity_score = agg["complexity_score_0_1"]
    w_SB, w_CL, w_HL = cfg.weights["SB"], cfg.weights["CL"], cfg.weights["HL"]
    w_DB, w_EL, w_CF = cfg.weights["DB"], cfg.weights["EL"], cfg.weights["CF"]

    return {
        "components": {
            "support_burden_SB":     float(support_burden),
            "chain_length_CL":       float(chain_length),
            "hard_language_HL":      float(hard_lang),
            "diagonal_burden_DB":    float(diagonal_burden),
            "entity_load_EL":        float(entity_load),
            "coref_difficulty_CF":   float(coref_effective),
        },
        "weights": {"SB": w_SB, "CL": w_CL, "HL": w_HL,
                    "DB": w_DB, "EL": w_EL, "CF": w_CF},
        "num_entities": int(num_entities),
        "k_support": int(k_support),
        "k_hop": int(cl_kh),
        "complexity_score_0_1": float(complexity_score),
        "gpt_details": {
            **g,
            "features": {
                **(g.get("features", {}) or {}),
                "coref_difficulty_raw": float(coref_raw),
                "coref_difficulty_effective": float(coref_effective),
                "reasoning_model_name": reasoning_model_name,
            }
        },
    }

def compute_flip_score(flip_ans: str, flip_expected: str,
                       gpt_expected: str = None,
                       computed_expected: str = None) -> float:
    """Soft flip score: accepts multiple expected answers (computed + GPT),
    handles list-form expected like '["dc", "far"]'."""
    if not flip_ans:
        return 0.0

    ans = normalize_answer_any(flip_ans)

    # Detect "don't know" variants
    is_dk = (
        "dont know" in ans or
        "don't know" in flip_ans.lower() or
        "do not know" in flip_ans.lower()
    )

    # Build set of all valid expected answers from all sources
    valid_expected = set()
    for exp in [flip_expected, gpt_expected, computed_expected]:
        if exp:
            valid_expected.update(_parse_multi_answer(str(exp)))
    valid_expected.discard("")
    valid_expected.discard("dont know")

    if not valid_expected:
        return 0.0

    if ans in valid_expected:
        return 1.0
    elif is_dk:
        return 0.5
    else:
        return 0.0

# ============================================================
# 9) ONE (SPaRTUN story,question) -> ONE RECORD
# ============================================================

def run_instance_one_record_spartun(
    inst: Dict[str, Any],
    llama_model: str,
    temp: float,
    dataset_name: str,
    trust_noswitch_threshold: float = 0.8,
    complexity_noswitch_threshold: float = 0.45,
    gpt_model: str = "gpt-5-mini",
    short_circuit: bool = False,
) -> Dict[str, Any]:
    # short_circuit=True (the test split) skips the expensive Q2 paraphrase wave
    # when faithfulness F or complexity C alone already fixes the route — the
    # run-time efficiency described in the paper's short-circuit cascade.  Left
    # False on the validation split so every signal is computed and the
    # threshold grid-search is valid.

    t_inst0 = _now()

    meta = inst.get("meta", {}) or {}
    dataset_id = str(meta.get("dataset_id", inst.get("dataset_id", "")))
    index = int(meta.get("index", inst.get("index", -1)))
    q_type = str(meta.get("q_type", inst.get("q_type", ""))).strip()
    asked_relation = normalize_answer_any(str(meta.get("asked_relation", inst.get("asked_relation", ""))).strip())

    story = str(inst.get("story", "")).strip()
    question = str(inst.get("question", "")).strip()
    # Accept BOTH naming conventions:
    # - instances produced by spartun_to_instances => label_ground_truth
    # - your "other json file" style              => ground_truth
    gt = str(inst.get("label_ground_truth", inst.get("ground_truth", ""))).strip()
    candidate_answers = inst.get("candidate_answers", []) or []

    prompts_and_outputs = inst.get("prompts_and_outputs", {}) or {}

    timing: Dict[str, Any] = {
        "baseline_symbolic_text_only_sec": None,
        "text_only_with_relations_sec": None,
        "Q1_total_sec": None,
        "Q2_total_sec": None,
        "Q3_total_sec": None,
        "switch_policy_eval_sec": None,
        "instance_total_sec": None,
        "decision_pipeline_sec": None,
        "details": {"Q1": {}, "Q2": {}, "Q3": {}}
    }

    # ================================================================
    # WAVE 1: Fire independent calls in parallel
    #   - Baseline (Ollama), Rels (Ollama), Q1-A (Ollama)
    #   Q1-A must finish before wave 2 (provides support_sentences)
    # ================================================================

    baseline_prompt = build_symbolic_QA_prompt_spartun(story, question, candidate_answers)
    rels_prompt = build_text_only_with_relations_prompt_from_inst_spartun(inst)
    q1a_prompt = prompt_q1_baseline_and_support_sentences_spartun(story, question, candidate_answers)

    fut_baseline = _submit(call_ollama_llama, baseline_prompt, model=llama_model, temperature=temp)
    fut_rels     = _submit(call_ollama_llama, rels_prompt, model=llama_model, temperature=temp)
    # Per-call thinking control for Q1A via env var (default: thinking ON)
    _q1a_think = os.environ.get("Q1A_THINKING", "1").strip() not in ("0", "false", "False", "")
    fut_q1a      = _submit(call_ollama_llama, q1a_prompt, model=llama_model, temperature=temp, thinking=_q1a_think)

    # --- Collect baseline ---
    baseline_raw, dt_base, u_base = fut_baseline.result()
    baseline_parsed = extract_json_object(baseline_raw)
    baseline_selected = _extract_selected_option_any(baseline_parsed)

    # Retry once if baseline returned empty answer
    if not baseline_selected:
        print("  [RETRY] Baseline returned empty answer, re-querying...")
        baseline_raw_retry, dt_retry = _timed_call(call_ollama_llama, baseline_prompt, model=llama_model, temperature=temp)
        baseline_parsed_retry = extract_json_object(baseline_raw_retry)
        baseline_selected_retry = _extract_selected_option_any(baseline_parsed_retry)
        if baseline_selected_retry:
            baseline_raw = baseline_raw_retry
            baseline_parsed = baseline_parsed_retry
            baseline_selected = baseline_selected_retry
            dt_base += dt_retry

    baseline_correct = compute_correct_spartun(baseline_selected, gt, candidate_answers)
    timing["baseline_symbolic_text_only_sec"] = float(dt_base)

    prompts_and_outputs["baseline_symbolic_text_only"] = {
        "prompt": baseline_prompt,
        "lm_answer_raw": baseline_raw,
        "parsed": baseline_parsed,
        "selected_option": baseline_selected,
        "lm_correct": baseline_correct,
        "tokens": u_base,
    }

    # --- Collect rels ---
    rels_raw, dt_rels, u_rels = fut_rels.result()
    rels_parsed = extract_json_object(rels_raw)
    rels_selected = _extract_selected_option_any(rels_parsed)

    # Retry once if rels returned empty answer
    if not rels_selected:
        print("  [RETRY] Rels returned empty answer, re-querying...")
        rels_raw_retry, dt_retry = _timed_call(call_ollama_llama, rels_prompt, model=llama_model, temperature=temp)
        rels_parsed_retry = extract_json_object(rels_raw_retry)
        rels_selected_retry = _extract_selected_option_any(rels_parsed_retry)
        if rels_selected_retry:
            rels_raw = rels_raw_retry
            rels_parsed = rels_parsed_retry
            rels_selected = rels_selected_retry
            dt_rels += dt_retry

    rels_correct = compute_correct_spartun(rels_selected, gt, candidate_answers)
    timing["text_only_with_relations_sec"] = float(dt_rels)

    prompts_and_outputs["text_only_with_relations"] = {
        "prompt": rels_prompt,
        "lm_answer_raw": rels_raw,
        "parsed": rels_parsed,
        "selected_option": rels_selected,
        "lm_correct": rels_correct,
        "tokens": u_rels,
    }

    # --- Collect Q1-A (needed before everything else) ---
    tQ10 = _now()

    q1a_raw, dt_q1a, u_q1a = fut_q1a.result()
    q1a_obj = extract_json_object(q1a_raw)

    q1_answer_raw = q1a_obj.get("answer", "")
    q1_answer = normalize_answer_any(str(q1_answer_raw).strip() if not isinstance(q1_answer_raw, list) else "")

    # Retry once if model returned empty answer
    if not q1_answer:
        print("  [RETRY] Q1-A returned empty answer, re-querying...")
        q1a_raw_retry, dt_retry = _timed_call(call_ollama_llama, q1a_prompt, model=llama_model, temperature=temp, thinking=_q1a_think)
        q1a_obj_retry = extract_json_object(q1a_raw_retry)
        q1_answer_retry = normalize_answer_any(str(q1a_obj_retry.get("answer", "")).strip())
        if q1_answer_retry:
            q1a_raw = q1a_raw_retry
            q1a_obj = q1a_obj_retry
            q1_answer = q1_answer_retry
            dt_q1a += dt_retry
    support_sentences = q1a_obj.get("support_sentences", [])
    if not isinstance(support_sentences, list):
        support_sentences = []
    support_sentences = match_support_sentences_to_story(story, support_sentences)

    if not support_sentences:
        story_sents = split_sentences(story)
        support_sentences = story_sents[:2] if story_sents else [story]

    q1_just = str(q1a_obj.get("justification", "")).strip()

    support_only_text = " ".join([s.strip() for s in support_sentences if isinstance(s, str) and s.strip()]).strip()

    # ================================================================
    # WAVE 2: Fire Q1-S, Q1-C, Unified GPT, Q3 in parallel
    #   All depend on support_sentences from Q1-A
    # ================================================================

    q1s_prompt = prompt_answer_forced_spartun(support_only_text, question, candidate_answers)
    ablated_story, ablation_info = build_ablated_story_remove_sentences(story, support_sentences)
    q1c_prompt = prompt_answer_only_allow_dontknow_spartun(ablated_story, question, candidate_answers)
    unified_prompt = prompt_unified_paraphrase_and_flip(support_sentences, question, story_text=story)

    # Trust-side calls: thinking OFF to save tokens; per user direction
    # (only Q1A, B, R keep thinking on for the actual answer pipelines).
    fut_q1s     = _submit(call_ollama_llama, q1s_prompt, model=llama_model, temperature=temp, thinking=False)
    fut_q1c     = _submit(call_ollama_llama, q1c_prompt, model=llama_model, temperature=temp, thinking=False)
    fut_unified = _submit(call_gpt_5_1, unified_prompt, model=gpt_model)
    _q3key = (dataset_id, index)
    if _Q3CACHE is not None and _q3key in _Q3CACHE:
        _cached_c = _Q3CACHE[_q3key]                 # reuse prior GPT-5-mini complexity
        fut_q3 = _submit(lambda c=_cached_c: c)       # no LLM call
    else:
        fut_q3      = _submit(compute_complexity_spartun,
            story_text=story, question=question,
            support_sentences=support_sentences,
            gpt_model=gpt_model, reasoning_model_name=llama_model,
            k_hop=meta.get("k_hop"))

    # --- Collect Q1-S ---
    # Q1S: use SET equality to handle multi-label FR answers.
    # The Q1A answer (q1_answer) is the reference; Q1S matches iff its
    # answer-set equals Q1A's answer-set.
    q1s_raw, dt_q1s, u_q1s = fut_q1s.result()
    q1s_obj = extract_json_object(q1s_raw)
    q1s_answer_raw = q1s_obj.get("answer", "")
    q1s_answer = normalize_answer_any(str(q1s_answer_raw).strip() if not isinstance(q1s_answer_raw, list) else "")
    q1s_just = str(q1s_obj.get("justification", "")).strip()
    q1s_set = normalize_answer_set(q1s_answer_raw)
    q1a_set = normalize_answer_set(q1_answer_raw)
    q1_support_only_score = 1.0 if (q1s_set and q1a_set and q1s_set == q1a_set) else 0.0

    # --- Collect Q1-C ---
    # Q1C: model SHOULD abstain ("dont know") when story is ablated. Set match.
    q1c_raw, dt_q1c, u_q1c = fut_q1c.result()
    q1c_obj = extract_json_object(q1c_raw)
    ablated_answer_raw = q1c_obj.get("answer", "")
    ablated_answer = normalize_answer_any(str(ablated_answer_raw).strip() if not isinstance(ablated_answer_raw, list) else "")
    ablated_just = str(q1c_obj.get("justification", "")).strip()
    ablated_set = normalize_answer_set(ablated_answer_raw)
    q1_minus_support_score = 1.0 if (ablated_set == frozenset({"dont know"}) or "dont know" in ablated_set) else 0.0

    q1_score = float(np.mean([q1_support_only_score, q1_minus_support_score]))

    tQ11 = _now()
    timing["details"]["Q1"] = {
        "Q1A_sec": float(dt_q1a),
        "Q1S_sec": float(dt_q1s),
        "Q1C_sec": float(dt_q1c),
        "Q1_total_sec": float(_secs(tQ10, tQ11)),
    }
    timing["Q1_total_sec"] = float(_secs(tQ10, tQ11))

    # --- Collect Unified GPT from wave 2 (needed before Q2 Ollama calls) ---
    unified_raw, dt_unified, u_unified = fut_unified.result()
    unified_obj = extract_json_object(unified_raw)

    def _get3(obj: Dict[str, Any], k: str, fallback: str) -> Dict[str, str]:
        block = obj.get(k, {})
        if not isinstance(block, dict):
            block = {}
        return {
            "simple": str(block.get("simple", "")).strip() or fallback,
            "hinted": str(block.get("hinted", "")).strip() or fallback,
            "canonical": str(block.get("canonical", "")).strip() or fallback,
        }

    support_3 = _get3(unified_obj, "support", support_only_text)
    question_3 = _get3(unified_obj, "question", question)
    unified_flip_question = str(unified_obj.get("flipped_question", "")).strip()
    unified_flip_type = str(unified_obj.get("flip_type", "none")).strip().lower()
    flip_support_sentences = match_selected_support_sentences(
        support_sentences,
        unified_obj.get("flip_support_sentences", []),
        max_sentences=2,
    )
    flip_support_text = " ".join(flip_support_sentences).strip() or support_3["canonical"]
    raw_flip_expected = unified_obj.get("flip_expected_answer", "")
    if isinstance(raw_flip_expected, list):
        gpt_flip_expected_answer = json.dumps([normalize_answer_any(str(x)) for x in raw_flip_expected])
    else:
        gpt_flip_expected_answer = normalize_answer_any(str(raw_flip_expected).strip())

    # ================================================================
    # SHORT-CIRCUIT: can we skip the Q2 paraphrase wave?
    #   The expensive part of Q2 is the 3 paraphrase + 1 flip reasoning-model
    #   calls.  Following the cascade, skip them when faithfulness F alone (or F
    #   together with complexity C) already fixes the route.  When skipped, trust
    #   collapses to F and the final route is identical (see final_route below).
    # ================================================================
    skip_q2 = False
    skip_reason = ""
    if short_circuit:
        stF = after_faithfulness(q1_score, trust_noswitch_threshold,
                                 complexity_noswitch_threshold, plausibility_available=True)
        if stF.route is not None:
            skip_q2, skip_reason = True, stF.reason
        else:
            _cpx_peek = fut_q3.result()[0]
            _c_peek = _clip01(float(_cpx_peek["complexity_score_0_1"]))
            stC = after_complexity(q1_score, _c_peek, trust_noswitch_threshold,
                                   complexity_noswitch_threshold, plausibility_available=True)
            if stC.route is not None:
                skip_q2, skip_reason = True, stC.reason

    # ================================================================
    # WAVE 3: Fire Q2 paraphrase x3 + flip in parallel (skipped if short-circuit)
    #   Depends on unified GPT output (paraphrases + flip question)
    # ================================================================

    tQ20 = _now()

    q2_timing_detail: Dict[str, Any] = {
        "unified_gpt_sec": float(dt_unified),
        "q2_3_ollama_calls_sec_total": 0.0,
        "q2_3_ollama_calls_sec_each": [],
        "flip_ollama_sec": None,
        "Q2_total_sec": None,
    }

    # Submit Q2 paraphrase x3 — thinking OFF (trust-side, paraphrase stability check)
    # (no futures submitted when the route is already short-circuited)
    q2_para_futures = []
    for level in ([] if skip_q2 else ["simple", "hinted", "canonical"]):
        p = prompt_q2_answer_no_dontknow_spartun(support_3[level], question_3[level], candidate_answers)
        q2_para_futures.append((level, support_3[level], question_3[level], p,
            _submit(call_ollama_llama, p, model=llama_model, temperature=temp, thinking=False)))

    # Submit Q2 flip
    is_yesno = (_is_yesno_candidate_set(candidate_answers) or (q_type.lower() in {"yn", "yesno", "yes/no"}))
    flip_q = unified_flip_question
    fut_flip = None
    flip_prompt = None
    if flip_q and not skip_q2:
        flip_prompt = prompt_q2_answer_from_text_spartun(story, flip_q, candidate_answers)
        fut_flip = _submit(call_ollama_llama, flip_prompt, model=llama_model, temperature=temp, thinking=False)

    # --- Collect Q2 paraphrase runs ---
    q2_runs = []
    q2_answers = []
    for level, s_text, q_text, p, fut in q2_para_futures:
        rraw, dt_call, u_para = fut.result()
        q2_timing_detail["q2_3_ollama_calls_sec_each"].append(float(dt_call))
        q2_timing_detail["q2_3_ollama_calls_sec_total"] += float(dt_call)

        robj = extract_json_object(rraw)
        ans = normalize_answer_any(str(robj.get("answer", "")).strip())
        just = str(robj.get("justification", "")).strip()

        q2_answers.append(ans)
        q2_runs.append({
            "level": level,
            "support_text_used": s_text,
            "question_used": q_text,
            "prompt": p,
            "raw": rraw,
            "parsed": robj,
            "extracted": {"answer": ans, "justification": just},
            "timing_sec": float(dt_call),
            "tokens": u_para,
        })

    paraphrase_stability = stability_maxfreq(q2_answers)

    # --- Collect FLIP TEST ---
    flip_block = {"supported": False, "score": 0.0, "expectation_type": "unsupported"}
    canonical_ans = q2_answers[-1] if q2_answers else ""

    if fut_flip is not None:
        flip_raw, dt_flip_oll, u_flip = fut_flip.result()
        q2_timing_detail["flip_ollama_sec"] = float(dt_flip_oll)
        q2_timing_detail["flip_tokens"] = u_flip
        flip_obj = extract_json_object(flip_raw)
        flip_ans = normalize_answer_any(str(flip_obj.get("answer", "")).strip())

        if is_yesno and canonical_ans in {"yes", "no"}:
            computed_expected = _invert_yesno(canonical_ans)
            expected = gpt_flip_expected_answer if gpt_flip_expected_answer and gpt_flip_expected_answer != "dont know" else computed_expected
            flip_score = compute_flip_score(flip_ans, expected,
                                            gpt_expected=gpt_flip_expected_answer,
                                            computed_expected=computed_expected)
            flip_block = {
                "supported": True,
                "flip_type": "yesno_negation",
                "expectation_type": "inverse",
                "expected_answer_after_flip": expected,
                "gpt_expected_answer": gpt_flip_expected_answer,
                "flip_question": flip_q,
                "support_sentences_used": flip_support_sentences,
                "support_text_used": flip_support_text,
                "answer_prompt": flip_prompt,
                "raw": flip_raw,
                "parsed": flip_obj,
                "extracted": {"answer": flip_ans},
                "score": flip_score,
            }
        else:
            computed_flip_ans, flip_expect_type = expected_flipped_answer(canonical_ans)
            expected_ans = gpt_flip_expected_answer if gpt_flip_expected_answer and gpt_flip_expected_answer != "dont know" else computed_flip_ans
            if expected_ans is not None or computed_flip_ans is not None or gpt_flip_expected_answer:
                flip_score = compute_flip_score(
                    flip_ans, expected_ans,
                    gpt_expected=gpt_flip_expected_answer,
                    computed_expected=computed_flip_ans
                )
                flip_block = {
                    "supported": True,
                    "flip_type": "entity_swap",
                    "expectation_type": flip_expect_type,
                    "expected_answer_after_flip": expected_ans,
                    "gpt_expected_answer": gpt_flip_expected_answer,
                    "computed_expected_answer": computed_flip_ans,
                    "flip_question": flip_q,
                    "support_sentences_used": flip_support_sentences,
                    "support_text_used": flip_support_text,
                    "answer_prompt": flip_prompt,
                    "raw": flip_raw,
                    "parsed": flip_obj,
                    "extracted": {"answer": flip_ans},
                    "score": flip_score,
                }

    # Attach flip-call token usage to the flip_test block (also kept in timing).
    if fut_flip is not None and isinstance(flip_block, dict):
        flip_block["tokens"] = u_flip

    # Q2 score rule
    if flip_block.get("supported", False):
        q2_score = float(np.mean([paraphrase_stability, float(flip_block.get("score", 0.0))]))
        q2_components = {"paraphrase_stability": paraphrase_stability, "flip_score": float(flip_block.get("score", 0.0))}
    else:
        q2_score = float(paraphrase_stability)
        q2_components = {"paraphrase_stability": paraphrase_stability, "flip_score": None}

    # Penalize Q2 if flip answer mirrors paraphrase majority when it shouldn't
    _flip_penalty_applied = 0.0
    if flip_block.get("supported") and q2_answers:
        flip_ans_val = normalize_answer_any(str((flip_block.get("extracted") or {}).get("answer", "")))
        para_majority = max(set(q2_answers), key=q2_answers.count) if q2_answers else ""
        flip_type_val = flip_block.get("flip_type", "")
        if flip_ans_val and para_majority and flip_ans_val == para_majority:
            should_differ = False
            if flip_type_val == "yesno_negation":
                should_differ = True
            elif flip_type_val == "entity_swap" and para_majority not in SAME_ON_FLIP:
                should_differ = True
            if should_differ:
                _flip_penalty_applied = 0.10
                q2_score = max(0.0, q2_score - _flip_penalty_applied)
    q2_components["flip_same_as_para_penalty"] = _flip_penalty_applied

    # Short-circuited: P was not computed -> trust collapses to F (q2_score=None).
    if skip_q2:
        q2_score = None
        q2_components = {"skipped": True, "skip_reason": skip_reason}

    tQ21 = _now()
    q2_timing_detail["Q2_total_sec"] = float(_secs(tQ20, tQ21))
    timing["details"]["Q2"] = q2_timing_detail
    timing["Q2_total_sec"] = float(_secs(tQ20, tQ21))

    Q2_block = {
        "available": (not skip_q2),
        "short_circuit_skipped": bool(skip_q2),
        "rule": "Q2 computed with 3 paraphrase-level calls; flip question is generated in same GPT call as paraphrases (no separate flip GPT call).",
        "support_sentences_used": support_sentences,
        "unified_generation": {
            "prompt": unified_prompt,
            "raw": unified_raw,
            "parsed": unified_obj,
            "support_3": support_3,
            "question_3": question_3,
            "flip_question": unified_flip_question,
            "flip_type": unified_flip_type,
            "timing_sec": float(dt_unified),
            "tokens": u_unified,
        },
        "paraphrase_runs": q2_runs,
        "answers_across_3": q2_answers,
        "paraphrase_stability": paraphrase_stability,
        "flip_test": flip_block,
        "q2_score": q2_score,
        "components": q2_components,
    }

    # --- Collect Q3 complexity ---
    tQ30 = _now()
    complexity, dt_q3, u_q3 = fut_q3.result()
    q3_raw = float(complexity["complexity_score_0_1"])
    q3 = _clip01(q3_raw)            # C is used directly (paper: no calibration scale)
    tQ31 = _now()

    timing["details"]["Q3"] = {
        "Q3_total_sec": float(_secs(tQ30, tQ31)),
        "complexity_gpt_sec": float((complexity.get("gpt_details", {}) or {}).get("timing_sec", 0.0)),
        "complexity_raw": q3_raw,
        "complexity": q3,
        "tokens": u_q3,
    }
    timing["Q3_total_sec"] = float(_secs(tQ30, tQ31))

    # Trust T = 0.6F + 0.4P (shared formula). If P was short-circuited, q2_score
    # is None and trust collapses to F.
    trust = trustworthiness(q1_score, None if q2_score is None else float(q2_score))
    trust_weights_effective = {"Q1": 0.60, "Q2": 0.40}

    tSW0 = _now()
    # Paper switching rule: keep text iff (C < tau_c) AND (T >= tau_t); else
    # switch to grid.  (No extra heuristics — the non-paper k_hop>=4 forced
    # switch has been removed.)
    route = final_route(trust, q3, trust_noswitch_threshold, complexity_noswitch_threshold)
    would_switch = (route == GRID)
    chosen_correct = rels_correct if would_switch else baseline_correct
    tSW1 = _now()
    timing["switch_policy_eval_sec"] = float(_secs(tSW0, tSW1))

    t_inst1 = _now()
    timing["instance_total_sec"] = float(_secs(t_inst0, t_inst1))
    timing["decision_pipeline_sec"] = float(
        (timing["Q1_total_sec"] or 0.0) + (timing["Q2_total_sec"] or 0.0) + (timing["Q3_total_sec"] or 0.0)
    )

    return {
        "meta": {
            "dataset_id": dataset_id,
            "index": index,
            "dataset_name": dataset_name,
            "q_type": q_type,
            "asked_relation": asked_relation,
            "k_hop": meta.get("k_hop"),
        },
        "ground_truth": normalize_answer_any(gt),
        "inputs": {"story": story, "question": question},
        "candidate_answers": [normalize_answer_any(x) for x in (candidate_answers or [])],

        "timing": timing,

        "lm_correct": {
            "baseline_symbolic_text_only": baseline_correct,
            "text_only_with_relations": rels_correct,
        },

        "prompts_and_outputs": prompts_and_outputs,

        "Q1": {
            "A_baseline_support": {
                "prompt": q1a_prompt,
                "raw": q1a_raw,
                "parsed": q1a_obj,
                "extracted": {"answer": q1_answer, "support_sentences": support_sentences, "justification": q1_just},
                "tokens": u_q1a,
            },
            "S_support_only": {
                "support_only_text": support_only_text,
                "prompt": q1s_prompt,
                "raw": q1s_raw,
                "parsed": q1s_obj,
                "extracted": {"answer": q1s_answer, "justification": q1s_just},
                "score": q1_support_only_score,
                "tokens": u_q1s,
            },
            "C_story_minus_support": {
                "ablation_info": ablation_info,
                "ablated_story": ablated_story,
                "prompt": q1c_prompt,
                "raw": q1c_raw,
                "parsed": q1c_obj,
                "extracted": {"answer": ablated_answer, "justification": ablated_just},
                "score": q1_minus_support_score,
                "strict_rule": "score=1 only if answer == 'dont know'",
                "tokens": u_q1c,
            },
            "q1_score": q1_score,
        },

        "Q2": Q2_block,

        "Q3": {"complexity": complexity, "q3_score_raw": q3_raw, "q3_score": q3},

        "scores": {
            "trustworthiness_score": float(trust),
            "complexity_score": float(q3),
            "would_switch": bool(would_switch),
            "switch_policy_correct": chosen_correct,
            "switch_policy_rule": {
                "no_switch_if": f"(complexity < {complexity_noswitch_threshold}) AND (trust > {trust_noswitch_threshold})",
                "switch_otherwise": True
            },
            "weights_effective": {"trust": trust_weights_effective},
            "thresholds": {
                "trust_noswitch_threshold": float(trust_noswitch_threshold),
                "complexity_noswitch_threshold": float(complexity_noswitch_threshold),
                "short_circuit": bool(short_circuit),
            }
        }
    }

from collections import OrderedDict

def group_instances_by_dataset_id(instances: List[Dict[str, Any]]) -> "OrderedDict[str, List[Dict[str, Any]]]":
    grouped = OrderedDict()
    for inst in instances:
        dsid = str((inst.get("meta", {}) or {}).get("dataset_id", ""))
        if dsid not in grouped:
            grouped[dsid] = []
        grouped[dsid].append(inst)
    return grouped

# ============================================================
# 10) DATASET LOADER: SPaRTUN -> instances
# ============================================================

def spartun_to_instances(spartun_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = spartun_json.get("data", [])
    if not isinstance(data, list):
        return []

    instances: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        identifier = str(item.get("identifier", "")).strip()
        story_text = story_to_text(item.get("story", ""))

        objects_info = item.get("objects_info", {}) or {}
        readable_relations = convert_relations_to_readable(item.get("relations", []) or [], objects_info)

        questions = item.get("questions", []) or []
        for q in questions:
            if not isinstance(q, dict):
                continue
            q_id = int(q.get("q_id", -1))
            q_type = str(q.get("q_type", "")).strip()
            question_text = str(q.get("question", "")).strip()
            candidate_answers = q.get("candidate_answers", []) or []
            answer_list = q.get("answer", []) or []
            gt = str(answer_list[0]).strip() if isinstance(answer_list, list) and answer_list else str(q.get("answer", "")).strip()

            qi = q.get("question_info", {}) or {}
            asked = qi.get("asked_relation", "")
            if isinstance(asked, list) and asked:
                asked = asked[0]
            asked_relation = str(asked).strip()

            query_ids = q.get("query", None)
            a_name = ""
            b_name = ""
            if isinstance(query_ids, list) and len(query_ids) == 2:
                a_name = objects_id_to_name(objects_info, str(query_ids[0]))
                b_name = objects_id_to_name(objects_info, str(query_ids[1]))

            instances.append({
                "meta": {
                    "dataset_id": identifier,
                    "index": q_id,
                    "q_type": q_type,
                    "asked_relation": asked_relation,
                    "k_hop": qi.get("reasoning_steps", None),
                },
                "story": story_text,
                "question": question_text,
                "label_ground_truth": gt,
                "candidate_answers": candidate_answers,
                "relations": readable_relations,

                "query_ids": query_ids if isinstance(query_ids, list) else None,
                "query_entity_a_name": a_name,
                "query_entity_b_name": b_name,
            })
    return instances


# NEW: accept your "already-pretty" list-of-records JSON and re-run the pipeline on it
def pretty_records_to_instances(pretty_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    instances: List[Dict[str, Any]] = []
    for item in pretty_list or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("meta", {}) or {}
        inputs = item.get("inputs", {}) or {}
        story = str(inputs.get("story", item.get("story", "")) or "").strip()
        question = str(inputs.get("question", item.get("question", "")) or "").strip()
        gt = str(item.get("ground_truth", item.get("label_ground_truth", "")) or "").strip()
        cand = item.get("candidate_answers", []) or []
        rels = (item.get("relations", None) or [])
        instances.append({
            "meta": {
                "dataset_id": str(meta.get("dataset_id", item.get("dataset_id", ""))),
                "index": int(meta.get("index", item.get("index", -1))),
                "q_type": str(meta.get("q_type", item.get("q_type", ""))).strip(),
                "asked_relation": str(meta.get("asked_relation", item.get("asked_relation", ""))).strip(),
                "k_hop": meta.get("k_hop", None),
            },
            "story": story,
            "question": question,
            "ground_truth": gt,                 # <- handled in run_instance_one_record_spartun()
            "label_ground_truth": gt,           # <- also set for compatibility
            "candidate_answers": cand,
            "relations": rels,
            "query_ids": item.get("query_ids", None),
            "query_entity_a_name": item.get("query_entity_a_name", ""),
            "query_entity_b_name": item.get("query_entity_b_name", ""),
        })
    return instances


# ============================================================
# 11) TIMING SUMMARY
# ============================================================

def _safe_mean(xs: List[float]) -> float:
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(sum(xs) / max(1, len(xs)))

def compute_timing_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    recs = [r for r in records if isinstance(r, dict) and "timing" in r and "scores" in r]
    if not recs:
        return {"n": 0, "error": "no timing found"}

    q1, q2, q3, inst, decision, base, rels, switch_eval, switch_only_inst_times = ([] for _ in range(9))

    for r in recs:
        t = r.get("timing", {}) or {}
        q1.append(float(t.get("Q1_total_sec") or 0.0))
        q2.append(float(t.get("Q2_total_sec") or 0.0))
        q3.append(float(t.get("Q3_total_sec") or 0.0))
        inst.append(float(t.get("instance_total_sec") or 0.0))
        decision.append(float(t.get("decision_pipeline_sec") or 0.0))
        base.append(float(t.get("baseline_symbolic_text_only_sec") or 0.0))
        rels.append(float(t.get("text_only_with_relations_sec") or 0.0))
        switch_eval.append(float(t.get("switch_policy_eval_sec") or 0.0))

        if bool((r.get("scores", {}) or {}).get("would_switch", False)):
            switch_only_inst_times.append(float(t.get("instance_total_sec") or 0.0))

    return {
        "n": len(recs),
        "totals_sec": {
            "Q1_total": float(sum(q1)),
            "Q2_total": float(sum(q2)),
            "Q3_total": float(sum(q3)),
            "decision_pipeline_total": float(sum(decision)),
            "instance_total": float(sum(inst)),
        },
        "means_sec": {
            "Q1": _safe_mean(q1),
            "Q2": _safe_mean(q2),
            "Q3": _safe_mean(q3),
            "decision_pipeline": _safe_mean(decision),
            "instance_total": _safe_mean(inst),
            "baseline_symbolic_text_only": _safe_mean(base),
            "text_only_with_relations": _safe_mean(rels),
            "switch_policy_eval": _safe_mean(switch_eval),
        },
        "avg_instance_time_when_would_switch_sec": _safe_mean(switch_only_inst_times) if switch_only_inst_times else None,
        "switch_count": int(len(switch_only_inst_times)),
    }


# ============================================================
# 12) RUN DATASET -> ONE PRETTY JSON FILE
# ============================================================

def run_spartun_dataset_one_pretty_json(
    input_path: str,
    output_json: str,
    dataset_name: str,
    llama_model: str = "qwen3:32b",
    temp: float = 0.7,
    limit: Optional[int] = None,
    limit_contexts: Optional[int] = None,
    skip_contexts: int = 0,
    start_after_qid: int = -1,
    trust_noswitch_threshold: float = 0.8,
    complexity_noswitch_threshold: float = 0.45,
    gpt_model: str = "gpt-5-mini",
    short_circuit: bool = False,
) -> List[Dict[str, Any]]:

    t0 = _now()
    raw = read_json(input_path)

    if isinstance(raw, dict):
        instances = spartun_to_instances(raw)
    elif isinstance(raw, list):
        instances = pretty_records_to_instances(raw)
    else:
        raise ValueError(f"Unsupported input JSON type: {type(raw)}")

    # -------- NEW: limit by contexts (dataset_id) ----------
    grouped = group_instances_by_dataset_id(instances)
    dsids = list(grouped.keys())
    total_contexts = len(dsids)

    if skip_contexts > 0:
        dsids = dsids[skip_contexts:]
    if isinstance(limit_contexts, int):
        dsids = dsids[:max(0, limit_contexts)]

    print(f"  Contexts: {len(dsids)} selected (skipped {skip_contexts}, total {total_contexts})")

    filtered: List[Dict[str, Any]] = []
    for dsid in dsids:
        for inst in grouped[dsid]:
            idx = int((inst.get("meta", {}) or {}).get("index", -1))
            if idx > start_after_qid:
                filtered.append(inst)

    # -------- OLD behavior still available: limit by QUESTIONS ----------
    if isinstance(limit, int) and (limit_contexts is None):
        filtered = filtered[:limit]

    # Outer-parallelize across questions so we keep vLLM's slot pool full.
    # The default of 6 outer workers × ~2 in-flight inner calls each ≈ 12
    # concurrent (matches our vLLM --max-num-seqs 12).
    outer_workers = int(os.environ.get("SWITCH_OUTER_WORKERS", "6"))
    records_indexed: List[Optional[Dict[str, Any]]] = [None] * len(filtered)

    def _one(idx_inst):
        idx, inst = idx_inst
        try:
            rec = run_instance_one_record_spartun(
                inst,
                llama_model=llama_model,
                temp=temp,
                dataset_name=dataset_name,
                trust_noswitch_threshold=trust_noswitch_threshold,
                complexity_noswitch_threshold=complexity_noswitch_threshold,
                gpt_model=gpt_model,
                short_circuit=short_circuit,
            )
        except Exception as e:
            rec = {"meta": inst.get("meta", {}), "error": str(e)}
        return idx, rec

    print(f"  Running {len(filtered)} instances with outer parallelism={outer_workers}")
    t_start = _now()
    completed = 0
    # Incremental write: append each record to a JSONL as soon as it completes
    # (flushed), so partial progress is never lost and is inspectable live.
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    jsonl_path = output_json.replace(".json", ".jsonl") if output_json.endswith(".json") else output_json + ".jsonl"
    _jsonl_f = open(jsonl_path, "w", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=outer_workers) as outer:
        futs = [outer.submit(_one, (i, inst)) for i, inst in enumerate(filtered)]
        for f in futs:
            idx, rec = f.result()
            records_indexed[idx] = rec
            _jsonl_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _jsonl_f.flush()
            completed += 1
            if completed % 10 == 0 or completed == len(filtered):
                el = _secs(t_start, _now())
                rate = completed / max(el, 1e-6)
                eta = (len(filtered) - completed) / max(rate, 1e-6)
                print(f"  [outer] {completed}/{len(filtered)}  elapsed={el:.0f}s  "
                      f"rate={rate:.3f} q/s  eta={eta:.0f}s", flush=True)
    _jsonl_f.close()

    records: List[Dict[str, Any]] = [r for r in records_indexed if r is not None]

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    timing_summary = compute_timing_summary(records)
    timing_summary_path = output_json.replace(".json", "_timing_summary.json")
    with open(timing_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_name": dataset_name,
                "input_path": input_path,
                "output_json": output_json,
                "runtime_total_sec": float(_secs(t0, _now())),
                "timing_summary": timing_summary,
                "thresholds": {
                    "trust_noswitch_threshold": float(trust_noswitch_threshold),
                    "complexity_noswitch_threshold": float(complexity_noswitch_threshold),
                }
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved ONE pretty JSON: {output_json} (n={len(records)})")
    print(f"Saved timing summary: {timing_summary_path}")
    return records

        



# ============================================================
# 13) SUMMARY STATS
# ============================================================

def print_summary_stats(records: List[Dict[str, Any]]) -> None:
    recs = [r for r in records if isinstance(r, dict) and "scores" in r and "lm_correct" in r]
    n = len(recs)
    if n == 0:
        print("No valid records to summarize.")
        return

    B = [r.get("lm_correct", {}).get("baseline_symbolic_text_only", None) for r in recs]
    R = [r.get("lm_correct", {}).get("text_only_with_relations", None) for r in recs]

    Q1 = [float((r.get("Q1", {}) or {}).get("q1_score", 0.0)) for r in recs]
    Q2 = [float((r.get("Q2", {}) or {}).get("q2_score", 0.0) or 0.0) for r in recs]
    Q3 = [float((r.get("scores", {}) or {}).get("complexity_score", 0.0)) for r in recs]
    T  = [float((r.get("scores", {}) or {}).get("trustworthiness_score", 0.0)) for r in recs]

    SW  = [bool((r.get("scores", {}) or {}).get("would_switch", False)) for r in recs]
    SWC = [r.get("scores", {}).get("switch_policy_correct", None) for r in recs]

    base_known = [b for b in B if b is not None]
    rels_known = [b for b in R if b is not None]
    swc_known  = [b for b in SWC if b is not None]

    base_acc = np.mean([1.0 if b else 0.0 for b in base_known]) if base_known else float("nan")
    rels_acc = np.mean([1.0 if b else 0.0 for b in rels_known]) if rels_known else float("nan")
    sw_acc   = np.mean([1.0 if b else 0.0 for b in swc_known])  if swc_known else float("nan")

    print("\n================ SUMMARY ================")
    print(f"N instances (valid): {n}")
    print(f"Text-only (B) accuracy: {100*base_acc:.1f}% (known={len(base_known)})" if base_known else "Text-only (B) accuracy: NA")
    print(f"Relations-only (R) accuracy: {100*rels_acc:.1f}% (known={len(rels_known)})" if rels_known else "Relations-only (R) accuracy: NA")
    print(f"Switch-policy accuracy: {100*sw_acc:.1f}% (known={len(swc_known)})" if swc_known else "Switch-policy accuracy: NA")
    print(f"Mean Q1: {np.mean(Q1):.3f} | Mean Q2: {np.mean(Q2):.3f} | Mean Q3: {np.mean(Q3):.3f} | Mean T: {np.mean(T):.3f}")
    print(f"Switch rate: {100*np.mean([1.0 if x else 0.0 for x in SW]):.1f}%")

    ts = compute_timing_summary(records)
    if ts.get("n", 0) > 0:
        ms = ts["means_sec"]
        print("\n---------------- TIMING (seconds) ----------------")
        print(f"Mean Q1 total: {ms['Q1']:.3f}")
        print(f"Mean Q2 total: {ms['Q2']:.3f}")
        print(f"Mean Q3 total: {ms['Q3']:.3f}")
        print(f"Mean decision pipeline (Q1+Q2+Q3): {ms['decision_pipeline']:.3f}")
        print(f"Mean instance total: {ms['instance_total']:.3f}")
        print(f"Mean baseline_text call: {ms['baseline_symbolic_text_only']:.3f}")
        print(f"Mean relations call: {ms['text_only_with_relations']:.3f}")
        print(f"Mean switch policy eval: {ms['switch_policy_eval']:.6f}")
        if ts.get("avg_instance_time_when_would_switch_sec", None) is not None:
            print(f"Avg instance time WHEN would_switch=True: {ts['avg_instance_time_when_would_switch_sec']:.3f} (n={ts['switch_count']})")
        else:
            print("Avg instance time WHEN would_switch=True: NA (no switches)")
        print("-------------------------------------------------\n")

    print("======================================\n")


# ============================================================
# 14) PLOTS
# ============================================================

def save_correlation_plots(records: List[Dict[str, Any]], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    recs = [r for r in records if isinstance(r, dict) and "scores" in r]
    x = list(range(len(recs)))

    B = [_bool_to_float(r.get("lm_correct", {}).get("baseline_symbolic_text_only", None)) for r in recs]
    R = [_bool_to_float(r.get("lm_correct", {}).get("text_only_with_relations", None)) for r in recs]
    Q1 = [float((r.get("Q1", {}) or {}).get("q1_score", 0.0)) for r in recs]
    Q2 = [float((r.get("Q2", {}) or {}).get("q2_score", 0.0) or 0.0) for r in recs]
    Q3 = [float((r.get("scores", {}) or {}).get("complexity_score", 0.0)) for r in recs]
    T  = [float((r.get("scores", {}) or {}).get("trustworthiness_score", 0.0)) for r in recs]

    def _newfig(title: str):
        plt.figure(figsize=(10, 4))
        plt.title(title, fontsize=11)
        plt.xlabel("instance", fontsize=9)
        plt.ylabel("score", fontsize=9)
        plt.ylim(-0.05, 1.05)
        plt.xticks(fontsize=8)
        plt.yticks(fontsize=8)

    def _legend_outside():
        plt.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            fontsize=8,
            frameon=False
        )
        plt.tight_layout(rect=[0, 0, 0.82, 1])

    paths: Dict[str, str] = {}

    _newfig("Scores: Q1, Q2, Complexity (SPaRTUN)")
    plt.plot(x, Q1, label="Q1", linewidth=1.5)
    plt.plot(x, Q2, label="Q2", linewidth=1.5)
    plt.plot(x, Q3, label="Q3", linewidth=1.5)
    _legend_outside()
    p1 = os.path.join(out_dir, "plot_scores_q1_q2_q3.png")
    plt.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close()
    paths["q1_q2_q3"] = p1

    _newfig("Trust vs Complexity (SPaRTUN)")
    plt.plot(x, T,  label="T", linewidth=1.5)
    plt.plot(x, Q3, label="Q3", linewidth=1.5)
    _legend_outside()
    p2 = os.path.join(out_dir, "plot_trust_vs_complexity.png")
    plt.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close()
    paths["trust_vs_complexity"] = p2

    _newfig("Accuracy vs Trust (SPaRTUN)")
    plt.plot(x, B,  label="Text-only (B)", linewidth=1.5)
    plt.plot(x, R,  label="Relations (R)", linewidth=1.5)
    plt.plot(x, T,  label="Trust (T)", linewidth=1.5)
    _legend_outside()
    p3 = os.path.join(out_dir, "plot_accuracy_vs_trust.png")
    plt.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close()
    paths["accuracy_vs_trust"] = p3

    return paths


# ============================================================
# 15) MAIN
# ============================================================

def _to_common_record(r: Dict[str, Any]) -> Dict[str, Any]:
    """Adapt a SpaRTUN result record to the shape common.metrics expects."""
    sc = r.get("scores", {}) or {}
    lm = r.get("lm_correct", {}) or {}
    return {
        "meta": r.get("meta", {}),
        "text_correct": lm.get("baseline_symbolic_text_only"),   # text route
        "grid_correct": lm.get("text_only_with_relations"),      # grid/relation route
        "scores": {
            "trust": float(sc.get("trustworthiness_score", 0.0)),
            "complexity": (None if sc.get("complexity_score") is None else float(sc.get("complexity_score"))),
            "would_switch": bool(sc.get("would_switch", False)),
            "q2_score": None,
        },
    }


def _count_contexts(input_path: str) -> int:
    raw = read_json(input_path)
    insts = spartun_to_instances(raw) if isinstance(raw, dict) else pretty_records_to_instances(raw)
    return len(group_instances_by_dataset_id(insts))


if __name__ == "__main__":
    import argparse
    from common.metrics import evaluate_policy, summary_string
    from common.switching.thresholds import require_thresholds, save_thresholds, select_on_validation

    ap = argparse.ArgumentParser(
        description="SpaRTUN adaptive-switching runner (val tunes thresholds; "
                    "test is gated on them and runs with the short-circuit).")
    ap.add_argument("--input", required=True, help="SpaRTUN switching input JSON (or set via path)")
    ap.add_argument("--out-dir", default="runs/spartun")
    ap.add_argument("--split", default="all", choices=["val", "test", "all"])
    ap.add_argument("--val-frac", type=float, default=0.2,
                    help="fraction of contexts used as the validation split")
    ap.add_argument("--max-contexts", type=int, default=None,
                    help="cap the total number of contexts processed (val+test); "
                         "useful for quick verification runs")
    ap.add_argument("--tau-t", type=float, default=None, help="override trust threshold")
    ap.add_argument("--tau-c", type=float, default=None, help="override complexity threshold")
    ap.add_argument("--gpt-model", default="gpt-5-mini")
    ap.add_argument("--llama-model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen3-32B-FP8"))
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--plots-dir", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_ctx = _count_contexts(args.input)
    if args.max_contexts is not None:
        n_ctx = min(n_ctx, args.max_contexts)
    n_val = max(1, int(round(args.val_frac * n_ctx)))
    n_test = max(0, n_ctx - n_val)
    print(f"[spartun] contexts={n_ctx}  validation={n_val}  test={n_test}")

    if args.split in ("val", "all"):
        # Validation: FULL pipeline (short_circuit OFF) so the grid-search is valid.
        val_records = run_spartun_dataset_one_pretty_json(
            input_path=args.input, output_json=os.path.join(args.out_dir, "validation_results.json"),
            dataset_name="spartun", llama_model=args.llama_model, temp=args.temp,
            skip_contexts=0, limit_contexts=n_val,
            trust_noswitch_threshold=(args.tau_t or 0.8),
            complexity_noswitch_threshold=(args.tau_c or 0.45),
            gpt_model=args.gpt_model, short_circuit=False,
        )
        common_val = [_to_common_record(r) for r in val_records if "error" not in r]
        sel = select_on_validation(common_val)
        path = save_thresholds(args.out_dir, sel)
        print(f"\n[spartun] SELECTED tau_t={sel['tau_t']:.2f} tau_c={sel['tau_c']:.2f} "
              f"(grid-only val acc {sel['grid_only_acc_pct']:.1f}%, saved -> {path})")
        print(summary_string(evaluate_policy(common_val, sel["tau_t"], sel["tau_c"]), "spartun/validation"))

    if args.split in ("test", "all"):
        tau_t, tau_c = require_thresholds(args.out_dir, args.tau_t, args.tau_c)
        # Test: short-circuit ON, using the validation-selected thresholds.
        test_records = run_spartun_dataset_one_pretty_json(
            input_path=args.input, output_json=os.path.join(args.out_dir, "test_results.json"),
            dataset_name="spartun", llama_model=args.llama_model, temp=args.temp,
            skip_contexts=n_val, limit_contexts=n_test,
            trust_noswitch_threshold=tau_t, complexity_noswitch_threshold=tau_c,
            gpt_model=args.gpt_model, short_circuit=True,
        )
        common_test = [_to_common_record(r) for r in test_records if "error" not in r]
        print_summary_stats(test_records)
        # decided-route accuracy at the validation thresholds
        n = len(common_test)
        final_ok = sum(1 for r in common_test
                       if (r["grid_correct"] if r["scores"]["would_switch"] else r["text_correct"]) is True)
        sw = sum(1 for r in common_test if r["scores"]["would_switch"])
        print(f"\n[spartun] TEST  n={n}  final_acc={100*final_ok/max(1,n):.1f}%  "
              f"switch_rate={100*sw/max(1,n):.1f}%  (tau_t={tau_t}, tau_c={tau_c})")
        if args.plots_dir:
            print("Saved plots:", save_correlation_plots(test_records, out_dir=args.plots_dir))
