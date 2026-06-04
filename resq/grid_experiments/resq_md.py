# -*- coding: utf-8 -*-
"""
ReSQ pipeline — Qwen3-32B-FP8 via vLLM (OpenAI-compatible)

Pipeline stages per context:
  1) Relation extraction  -> triples [{head, relation, tail}]
  2) Grid generation       -> 5x5 ASCII grid (+ optional repair pass)
  3) Per question:
       a) Entity selection / grid pruning (question-aware)
       b) QA in 5 modes: text_only, relations_only, text_relations,
          grid_only_full, grid_only_pruned

Key changes vs the OpenAI/GPT-5.1 version:
  - Uses local vLLM at http://localhost:8016/v1, model Qwen/Qwen3-32B-FP8.
  - Chat Completions API with Qwen3 "enable_thinking=True", strips <think>...</think>.
  - Relations rendered as explicit triples JSON, e.g. {"head":"R","relation":"ntpp","tail":"O"}.
  - Better grid generation prompt + grid_only QA prompt that always
    keeps the triples available as a secondary source of truth.
  - Pruning never returns an empty grid (cascading fallbacks).
  - Concurrency: ThreadPoolExecutor(max_workers=12) across contexts.
"""

import os
import re
import json
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

# ============================================================
# CONFIG
# ============================================================
INPUT_JSON  = os.environ.get("RESQ_INPUT", "./test_resq.json")
OUTPUT_JSON = os.environ.get("RESQ_OUTPUT", "./test_resq_results.json")

SKIP_CONTEXTS = int(os.environ.get("RESQ_SKIP", "0"))
# limit number of contexts (None = all 153); set RESQ_CONTEXTS for quick runs
PROCESS_CONTEXTS: Optional[int] = int(os.environ["RESQ_CONTEXTS"]) if os.environ.get("RESQ_CONTEXTS") else None

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1")
VLLM_MODEL    = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-32B-FP8")
VLLM_TEMPERATURE = float(os.environ.get("VLLM_TEMPERATURE", "0.0"))
VLLM_MAX_TOKENS = int(os.environ.get("VLLM_MAX_TOKENS", "5000"))
ENABLE_THINKING = os.environ.get("RESQ_ENABLE_THINKING", "1") not in ("0", "false", "False", "")

# OpenAI — used ONLY for grid construction (gen, repair, prune, story-analysis)
OPENAI_GRID_MODEL = os.environ.get("OPENAI_GRID_MODEL", "gpt-5.1")
OPENAI_GRID_REASONING = os.environ.get("OPENAI_GRID_REASONING", "none")
# "openai" (gpt-5.1 builds grids) | "vllm" (self-grid: the loaded vLLM model builds its own)
GRID_BACKEND = os.environ.get("RESQ_GRID_BACKEND", "openai")

# Per request retry guard
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

# Concurrency  — 14B + max-num-seqs=13
NUM_CONTEXT_WORKERS = 13

# Printing — keep minimal during big runs
PRINT_CONTEXT     = False
PRINT_RELATIONS   = False
PRINT_GRID        = False
PRINT_PRUNED_GRID = False
PRINT_QA_SUMMARY  = False
PRINT_PROGRESS    = True

# Save partial progress every N contexts
SAVE_EVERY = 5

# ============================================================
# CLIENTS
# ============================================================
# vLLM client (the served reasoning model) -> relations + QA
_vllm = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
# OpenAI client (GPT-5.1) -> grid construction; only needed when GRID_BACKEND="openai".
# Built lazily so self-grid ("vllm") runs without an OPENAI_API_KEY.
_openai = OpenAI() if (GRID_BACKEND == "openai" and os.environ.get("OPENAI_API_KEY")) else None

# ----- Token / call accounting -----
_USAGE_LOCK = threading.Lock()
USAGE = {
    "qwen":   {"input_tokens": 0, "output_tokens": 0, "calls": 0, "wall_sec": 0.0},
    "gpt":    {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "calls": 0, "wall_sec": 0.0},
}

def _record_usage(kind: str, in_tok: int, out_tok: int, wall_sec: float, reasoning_tok: int = 0) -> None:
    with _USAGE_LOCK:
        u = USAGE[kind]
        u["input_tokens"]  += int(in_tok or 0)
        u["output_tokens"] += int(out_tok or 0)
        u["calls"]         += 1
        u["wall_sec"]      += float(wall_sec or 0.0)
        if kind == "gpt":
            u["reasoning_tokens"] += int(reasoning_tok or 0)


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

def _strip_think(text: str) -> str:
    if not text:
        return ""
    return _THINK.sub("", text).strip()


def call_qwen(prompt: str,
              temperature: float = VLLM_TEMPERATURE,
              max_tokens: int = VLLM_MAX_TOKENS,
              enable_thinking: bool = ENABLE_THINKING) -> str:
    """vLLM/Qwen3-32B chat completion. Strips Qwen3 <think> blocks."""
    last_err = None
    for attempt in range(MAX_RETRIES):
        t0 = _now()
        try:
            create_kwargs: Dict[str, Any] = dict(
                model=VLLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if "qwen" in VLLM_MODEL.lower():
                create_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": enable_thinking},
                }
            resp = _vllm.chat.completions.create(**create_kwargs)
            try:
                u = resp.usage
                _record_usage("qwen",
                              getattr(u, "prompt_tokens", 0) or 0,
                              getattr(u, "completion_tokens", 0) or 0,
                              _secs(t0))
            except Exception:
                _record_usage("qwen", 0, 0, _secs(t0))
            return _strip_think((resp.choices[0].message.content or "").strip())
        except Exception as e:
            last_err = e
            time.sleep(RETRY_BACKOFF * (attempt + 1))
    print(f"[QWEN ERROR after retries] {last_err}")
    return ""


def call_gpt(prompt: str, model: str = OPENAI_GRID_MODEL,
             reasoning_effort: Optional[str] = None) -> str:
    """OpenAI Responses API call. Optional reasoning.effort (none/low/medium/high)."""
    last_err = None
    for attempt in range(MAX_RETRIES):
        t0 = _now()
        try:
            kwargs: Dict[str, Any] = {"model": model, "input": prompt}
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            resp = _openai.responses.create(**kwargs)
            try:
                u = resp.usage
                in_tok  = getattr(u, "input_tokens", 0) or 0
                out_tok = getattr(u, "output_tokens", 0) or 0
                reasoning_tok = 0
                otd = getattr(u, "output_tokens_details", None)
                if otd is not None:
                    reasoning_tok = getattr(otd, "reasoning_tokens", 0) or 0
                _record_usage("gpt", in_tok, out_tok, _secs(t0), reasoning_tok)
            except Exception:
                _record_usage("gpt", 0, 0, _secs(t0), 0)
            return (resp.output_text or "").strip()
        except Exception as e:
            last_err = e
            time.sleep(RETRY_BACKOFF * (attempt + 1))
    print(f"[GPT ERROR after retries] {last_err}")
    return ""


# Back-compat aliases (relations + QA always go to Qwen)
def call_llm(prompt: str, **kw) -> str:
    return call_qwen(prompt, **kw)


def call_grid_llm(prompt: str) -> str:
    """Dispatch grid-construction calls (story_analysis, gen, repair, prune) per GRID_BACKEND."""
    if GRID_BACKEND == "openai":
        return call_gpt(prompt, model=OPENAI_GRID_MODEL,
                        reasoning_effort=OPENAI_GRID_REASONING)
    return call_qwen(prompt)

# ============================================================
# UTILITIES
# ============================================================
def _ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _write_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def _safe_slug(s: str) -> str:
    s = re.sub(r"\s+", "_", str(s).strip())
    s = re.sub(r"[^a-zA-Z0-9_\-\.]", "", s)
    return s[:160] if s else "item"

def _clean_spaces(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    s = re.sub(r"\s*,\s*", ", ", s)
    return s.strip()

def _now() -> float:
    return time.time()

def _secs(t0: float, t1: Optional[float] = None) -> float:
    return float((t1 if t1 is not None else _now()) - t0)

# Split on top-level commas (ignore commas inside () and {})
def _split_top_level_commas(text: str) -> List[str]:
    out, buf = [], []
    dp = db = 0
    for ch in text:
        if ch == "(": dp += 1
        elif ch == ")": dp = max(0, dp - 1)
        elif ch == "{": db += 1
        elif ch == "}": db = max(0, db - 1)
        if ch == "," and dp == 0 and db == 0:
            out.append("".join(buf)); buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out

def _split_top_level_commas_and_cells(text: str) -> List[str]:
    return [p.strip() for p in _split_top_level_commas(text) if p.strip()]

def _extract_entities_from_paren_expr(expr: str) -> List[str]:
    expr = (expr or "").strip()
    if not expr:
        return []
    m = re.match(r"^\((.*)\)$", expr)
    if not m:
        return [expr.strip()]
    inner = m.group(1).strip()
    m2 = re.match(r"^(.*)\{\s*(.*)\s*\}\s*$", inner)
    if not m2:
        head = inner.strip()
        return [head] if head else []
    head = m2.group(1).strip()
    inside = m2.group(2).strip()
    out = []
    if head: out.append(head)
    for it in _split_top_level_commas_and_cells(inside):
        if it.startswith("(") and it.endswith(")"):
            out.extend(_extract_entities_from_paren_expr(it))
        else:
            out.append(it)
    return out


def _format_story(story_list: List[str]) -> str:
    if isinstance(story_list, str):
        return _clean_spaces(story_list)
    return _clean_spaces(" ".join(_clean_spaces(x) for x in (story_list or []) if str(x).strip()))


def _normalize_yn(ans: str) -> str:
    a = (ans or "").strip().lower()
    if a in ("yes", "y", "true"): return "Yes"
    if a in ("no", "n", "false"): return "No"
    return (ans or "").strip()

def _normalize_candidate(ans: str, candidates: List[str]) -> str:
    ans_clean = (ans or "").strip()
    if not candidates:
        return ans_clean
    for c in candidates:
        if ans_clean.lower() == str(c).strip().lower():
            return str(c).strip()
    yn = _normalize_yn(ans_clean)
    for c in candidates:
        if yn.lower() == str(c).strip().lower():
            return str(c).strip()
    return ans_clean


def _extract_first_json_obj(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    # Strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            if in_str: escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[start:i+1]
                try:
                    obj = json.loads(blob)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    break
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _extract_answer_fallback(text: str, candidates: List[str]) -> Optional[str]:
    if not text: return None
    m = re.search(r'"answer"\s*:\s*"([^"]+)"', text, flags=re.I)
    if m:
        return _normalize_candidate(m.group(1), candidates)
    m = re.search(r'"selected_option"\s*:\s*"([^"]+)"', text, flags=re.I)
    if m:
        return _normalize_candidate(m.group(1), candidates)
    for c in candidates or []:
        if re.search(rf"\b{re.escape(str(c))}\b", text, flags=re.I):
            return str(c).strip()
    m = re.search(r"\b(Yes|No)\b", text, flags=re.I)
    if m:
        return _normalize_candidate(m.group(1), candidates)
    return None

# ============================================================
# RELATION EXTRACTION
# ============================================================
ALL_RELS = {
    "DC", "EC", "PO", "EQ", "TPP", "NTPP", "TPPI", "NTPPI",
    "LEFT", "RIGHT", "ABOVE", "BELOW", "FRONT", "BEHIND",
    "NEAR", "FAR",
}
DIR_RELS = {"LEFT", "RIGHT", "ABOVE", "BELOW", "FRONT", "BEHIND"}

def _canon_rel(r: str) -> str:
    r = (r or "").strip().upper()
    syn = {
        "INFRONT": "FRONT",
        "IN_FRONT": "FRONT",
        "IN FRONT": "FRONT",
        "BACK": "BEHIND",
        "ON": "EC",
        "ATTACHED": "EC",
        "IN": "NTPP",
        "INSIDE": "NTPP",
        "CONTAINS": "NTPPI",
    }
    return syn.get(r, r)


RELATION_EXTRACTION_PROMPT = r"""
You extract spatial relations from a short STORY about an image.

Output ONLY valid JSON in this exact schema (no extra keys, no markdown):
{
  "entities": ["..."],
  "triples": [
    {"head": "<entity>", "relation": "<REL>", "tail": "<entity>"}
  ]
}

ALLOWED RELATIONS (uppercase, exactly one per triple):
  RCC8:       DC, EC, PO, EQ, TPP, NTPP, TPPI, NTPPI
  Directional: LEFT, RIGHT, ABOVE, BELOW, FRONT, BEHIND
  Distance:    NEAR, FAR

Read each triple as REL(head, tail) => "head is REL of tail".
Examples:
  {"head":"tree","relation":"LEFT","tail":"house"}    means tree is LEFT of house.
  {"head":"room","relation":"NTPPI","tail":"bed"}     means room contains bed (room is the container).
  {"head":"bed","relation":"NTPP","tail":"room"}      means bed is inside room.

RULES:
- Extract as MANY true relations as you can, but DO NOT invent entities.
- Keep full surface names (include colors / adjectives if they identify the object).
- "X with Y" / "X has Y" usually means attachment => EC(X, Y).
- "in / inside / within" => NTPP(item, container)  (item is the head).
- "a room with ..." treat the room as container => NTPPI(room, item).
- "in front of" => FRONT.  "behind / at the back of" => BEHIND.
- For pairwise directional descriptions, emit BOTH directions when natural
  (e.g. "tree on the left of house" => LEFT(tree, house) and RIGHT(house, tree)).

EXAMPLES:

STORY: "the view into the courtyard of a yellow building with white doors. a palm trunk on the left."
JSON:
{
  "entities":["courtyard","yellow building","white doors","palm trunk"],
  "triples":[
    {"head":"courtyard","relation":"FRONT","tail":"yellow building"},
    {"head":"yellow building","relation":"EC","tail":"white doors"},
    {"head":"palm trunk","relation":"LEFT","tail":"yellow building"}
  ]
}

STORY: "a room with grey walls. a bed and a table on both sides."
JSON:
{
  "entities":["room with grey walls","bed","bed table on left","bed table on right"],
  "triples":[
    {"head":"room with grey walls","relation":"NTPPI","tail":"bed"},
    {"head":"room with grey walls","relation":"NTPPI","tail":"bed table on left"},
    {"head":"room with grey walls","relation":"NTPPI","tail":"bed table on right"},
    {"head":"bed table on left","relation":"LEFT","tail":"bed"},
    {"head":"bed table on right","relation":"RIGHT","tail":"bed"}
  ]
}

STORY: "children in a swimming pool in the garden."
JSON:
{
  "entities":["garden","swimming pool","children"],
  "triples":[
    {"head":"garden","relation":"NTPPI","tail":"swimming pool"},
    {"head":"swimming pool","relation":"NTPPI","tail":"children"}
  ]
}

STORY: "a bench near the fountain, and a tree far in the distance."
JSON:
{
  "entities":["bench","fountain","tree"],
  "triples":[
    {"head":"bench","relation":"NEAR","tail":"fountain"},
    {"head":"fountain","relation":"NEAR","tail":"bench"},
    {"head":"tree","relation":"FAR","tail":"bench"},
    {"head":"tree","relation":"FAR","tail":"fountain"}
  ]
}

NEAR / FAR — IMPORTANT:
- Emit NEAR(A, B) whenever the story uses "near", "close to", "next to",
  "beside", "adjacent to", "by", or describes A and B in the same small
  scene element (e.g. "a chair and a small table" => NEAR).
- Emit FAR(A, B) for "far from", "in the distance", "across the …",
  "at the far end".
- NEAR/FAR are SYMMETRIC: emit BOTH directions (A NEAR B and B NEAR A).
- When in doubt for proximity, prefer emitting NEAR — proximity defaults
  to NEAR for objects co-located in the same room/scene.

Now do the STORY:
{story_text}
"""

def _parse_triples_from_text_fallback(raw: str) -> List[Dict[str, Any]]:
    triples: List[Dict[str, Any]] = []
    if not raw: return triples
    rel_pat = "|".join(sorted(ALL_RELS, key=len, reverse=True))
    for ln in raw.splitlines():
        ln2 = re.sub(r"^[\-\*\d\.\)\s]+", "", ln.strip()).strip()
        m = re.match(rf"^(.*)\s+({rel_pat})\s+(.*)$", ln2, flags=re.I)
        if not m:
            continue
        h = _clean_spaces(m.group(1)); r = _canon_rel(m.group(2)); t = _clean_spaces(m.group(3))
        if h and r and t:
            triples.append({"head": h, "relation": r, "tail": t})
    return triples


def _triples_to_text(triples: List[Dict[str, Any]]) -> str:
    """
    Render triples as one JSON object per line:
      {"head": "R", "relation": "ntpp", "tail": "O"}
    This is the format the user requested.  The relation is lowercased to match
    the example, but the canonical uppercase form is preserved in the parsed
    object (`triples`).
    """
    lines = []
    for t in triples or []:
        h = _clean_spaces(str(t.get("head", "")))
        r = _clean_spaces(str(t.get("relation", ""))).lower()
        ta = _clean_spaces(str(t.get("tail", "")))
        if h and r and ta:
            lines.append(json.dumps({"head": h, "relation": r, "tail": ta}, ensure_ascii=False))
    return "\n".join(lines)


def extract_relations(story_text: str) -> Tuple[str, Dict[str, Any]]:
    prompt = RELATION_EXTRACTION_PROMPT.replace("{story_text}", story_text)
    raw = call_llm(prompt)
    obj = _extract_first_json_obj(raw)
    triples: List[Dict[str, Any]] = []
    entities: List[str] = []
    if obj and isinstance(obj, dict) and "triples" in obj:
        for t in (obj.get("triples") or []):
            if not isinstance(t, dict): continue
            h = _clean_spaces(str(t.get("head", "")))
            r = _canon_rel(str(t.get("relation", "")))
            ta = _clean_spaces(str(t.get("tail", "")))
            if h and r and ta:
                triples.append({"head": h, "relation": r, "tail": ta})
        entities = [str(x).strip() for x in (obj.get("entities") or []) if str(x).strip()]
    else:
        triples = _parse_triples_from_text_fallback(raw)
        entities = []
    if not entities:
        s = set()
        for t in triples:
            if t.get("head"): s.add(t["head"])
            if t.get("tail"): s.add(t["tail"])
        entities = sorted(s, key=lambda x: (len(x), x.lower()))
    return raw, {"entities": entities, "triples": triples}


def extract_relations_timed(story_text: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    t0 = _now()
    raw, obj = extract_relations(story_text)
    return raw, obj, {"total_sec": _secs(t0)}

# ============================================================
# STORY ANALYSIS  (GPT-5.1 low — feeds the grid generator)
# ============================================================
STORY_ANALYSIS_PROMPT = r"""
You are a careful scene-understanding assistant.  Read the STORY (a short
image caption) sentence by sentence and produce a STRUCTURED SPATIAL CUE JSON
that a downstream module will use to draw a 5x5 ASCII grid.

The goal: capture every fact the grid builder needs, even when no clean
relation triple is available.  Use commonsense to disambiguate viewpoint
language ("in front of", "behind it", "in the foreground", "across", ...).

Output ONLY this JSON (no markdown):
{
  "scene_summary": "<1-2 sentence plain-English summary of the scene>",
  "viewpoint": "<one of: first_person, side_view, top_down, unknown>",
  "segments": [
    {
      "sentence": "<the original sentence>",
      "objects": ["<entity>", ...],
      "notes": "<short clarifying note (colors, attachments, etc.)>"
    }
  ],
  "objects": [
    {
      "name": "<canonical object name, matches an entity used in triples>",
      "descriptors": ["color", "material", "adjective", ...],
      "row_band": "<one of: top (1-2), middle (3), bottom (4-5), any>",
      "col_band": "<one of: left (1-2), center (3), right (4-5), any>",
      "depth": "<one of: foreground, midground, background, unknown>",
      "attached_to": ["<name>", ...],
      "contains": ["<name>", ...],
      "contained_in": "<name or null>"
    }
  ],
  "extra_relations": [
    {"head": "<name>", "relation": "<LEFT|RIGHT|ABOVE|BELOW|FRONT|BEHIND|NEAR|FAR|EC|NTPP|NTPPI|TPP|TPPI|EQ|DC|PO>",
     "tail": "<name>"}
  ],
  "implicit_relations_note": "<short note on what was NOT explicit in story (e.g., 'painting on wall implies EC(wall, painting)')>"
}

RULES:
- Use lowercased canonical object names that match how the triples extractor
  would write them (e.g. "white house", "green building").  KEEP color /
  material / pattern adjectives in the canonical name (e.g.
  "purple striped blanket" not just "blanket").
- "row_band" and "col_band" should be FILLED for every object using viewpoint
  language ("in the foreground" => bottom, "in the background" => top,
  "on the left" => left, "on the right" => right, etc.).  Default to "any"
  only when truly unknown.
- "depth" must encode foreground/midground/background when present.
- Add an "extra_relations" entry for any spatial fact implied by the story
  that a strict relation extractor might miss.

== EXTRA-RELATION RULES (be GENEROUS) ==
- ON / OVER / TOP-OF / COVERS: any "X on Y", "X on top of Y", "X covers Y",
  or covering item (bedcover, blanket, rug, mat, roof, canopy, lid,
  tablecloth, cushion, pillow, sheet, towel, picture-on-wall, frame,
  ornament) and its base => emit BOTH:
      ABOVE(X, Y) and BELOW(Y, X).
  Apply EVEN IF the story already had "X with Y" (EC) — also emit the
  directional pair.
- FOREGROUND / BACKGROUND: for every (Fg, Bg) pair, emit symmetric
  FRONT(Fg, Bg) and BEHIND(Bg, Fg).
- CO-LOCATION ⇒ NEAR: for every pair of objects mentioned in the same
  sentence or in the same small container (room, building, bed, table,
  shelf), if no other spatial relation is given, emit symmetric NEAR.
- TRANSITIVE CONTAINMENT: NTPP(A,B) + NTPP(B,C) ⇒ also emit NTPP(A,C).
- "with" attachment still emits EC(X, Y).
- EMIT BOTH directions for symmetric relations (NEAR, FAR).
- Do NOT invent objects that are not in the story.  Be faithful.

STORY:
{story_text}

TRIPLES already extracted (for reference; you may add to them via
extra_relations but do not duplicate them):
{triples_text}
"""


def analyze_story(story_text: str,
                  triples: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    triples_text = _triples_to_text(triples)
    prompt = (STORY_ANALYSIS_PROMPT
              .replace("{story_text}", story_text)
              .replace("{triples_text}", triples_text))
    raw = call_grid_llm(prompt)
    obj = _extract_first_json_obj(raw)
    if not isinstance(obj, dict):
        obj = {"scene_summary": "", "segments": [], "objects": [],
               "extra_relations": [],
               "implicit_relations_note": "(parse failed)"}
    return raw, obj


def _story_analysis_to_text(scene: Dict[str, Any]) -> str:
    """Compact JSON line representation injected into the grid prompt."""
    if not isinstance(scene, dict):
        return ""
    keep = {
        "scene_summary": scene.get("scene_summary", ""),
        "viewpoint":     scene.get("viewpoint", "unknown"),
        "objects":       scene.get("objects", []),
        "extra_relations": scene.get("extra_relations", []),
        "implicit_relations_note": scene.get("implicit_relations_note", ""),
    }
    try:
        return json.dumps(keep, ensure_ascii=False, indent=2)
    except Exception:
        return ""


def _scene_extra_triples(scene: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in (scene.get("extra_relations") or []):
        if not isinstance(t, dict): continue
        h = _clean_spaces(str(t.get("head", "")))
        r = _canon_rel(str(t.get("relation", "")))
        ta = _clean_spaces(str(t.get("tail", "")))
        if h and r and ta and r in ALL_RELS:
            out.append({"head": h, "relation": r, "tail": ta})
    return out


# ============================================================
# GRID GENERATION + REPAIR
# ============================================================

GRID_GENERATION_PROMPT = r"""
You produce a MARKDOWN-TABLE SPATIAL GRID for a small image-caption scene
using the STORY, the TRIPLES, and a structured SCENE_ANALYSIS JSON.

Return ONLY this JSON (no markdown fences):
{
  "grid_ascii": "<the markdown grid + details below>",
  "placement": []
}

== FORMAT ==
The "grid_ascii" string has TWO parts separated by a blank line.

PART A — 5x5 MARKDOWN POSITION TABLE.  Top-level objects (rooms, buildings,
people, large items) live at one (Row, Col).  Cells without an object are
left as "—".  Place the surface NAME (no braces, no nested items) of the
object.  Append directional tags after the name, comma-separated:
#front(<other>), #behind(<other>), #near(<other>), #far(<other>),
#left(<other>), #right(<other>), #above(<other>), #below(<other>).

|        | **Col1** | **Col2** | **Col3** | **Col4** | **Col5** |
|--------|----------|----------|----------|----------|----------|
| **Row1** | — | — | upper level #front(bar), #front(bench) | — | — |
| **Row2** | — | — | — | — | — |
| **Row3** | — | bar #behind(upper level), #near(bench) | — | bench #behind(upper level), #near(bar) | — |
| **Row4** | — | — | — | — | — |
| **Row5** | — | — | — | — | — |

PART B — DETAILS.  For every object that has interior parts / attachments,
add a markdown block listing them as bullets.  Use "Inside:" for
containment and "Attached:" for attachment.  If an interior object has its
own sub-position, prefix the bullet with `(top)`, `(mid)`, `(bot)`,
`(left)`, `(right)` etc.

### Details
**upper level** — at (Row1, Col3)
- Inside: doors
- Inside: blue rail

**bar** — at (Row3, Col2)
- Inside: chairs
- Inside: two people

**bench** — at (Row3, Col4)
- Inside: one person lying on it

== EXAMPLE WITH SUB-POSITIONS (multi-storey building) ==
Use Part B sub-positions to encode floor-level ordering inside ONE
top-level object:

|        | **Col1** | **Col2** | **Col3** | **Col4** | **Col5** |
|--------|----------|----------|----------|----------|----------|
| **Row1** | — | — | — | — | — |
| **Row2** | — | — | — | — | — |
| **Row3** | — | — | three story building | — | — |
| **Row4** | — | — | — | — | — |
| **Row5** | — | — | — | — | — |

### Details
**three story building** — at (Row3, Col3)
- Inside (top, third floor): balcony with columns
- Inside (mid, second floor): coop with a rail, balcony with arches
- Inside (bot, ground floor): arched windows, entrance, small red canopy
  #above(ground floor entrance)

== HOW TO READ RELATIONS ==
For two entities A and B:
- Top-level objects (cells of the table):
    LEFT/RIGHT  -> compare Col.
    ABOVE/BELOW -> compare Row.
    FRONT/BEHIND -> require the explicit tag.
    NEAR/FAR    -> require the explicit tag.
- Interior objects (under Details):
    LEFT/RIGHT/ABOVE/BELOW inside a container -> use the (top|mid|bot|left|
    right) sub-position prefix.
    Containment "B is inside/attached-to A" -> B appears under A in Details.
- If B is interior of A and is being compared with a top-level object C
  somewhere else in the table, use A's (Row, Col) as B's effective
  coordinates for ABOVE/BELOW/LEFT/RIGHT — UNLESS the question is asking
  about B's relation to A itself (containment) or B has an explicit
  #front / #behind / #above / #below tag.

== RULES ==
1. Use exactly 5 rows × 5 cols in the table; "—" for empty.
2. EVERY object the question could ask about must appear EXACTLY ONCE
   total across the table + Details.
3. NO PLACEHOLDER ROWS for a multi-storey container.  Choose ONE of:
   (a) Floors / sub-parts each at their own (Row, Col) in the table and
       the parent building DOES NOT appear in the table at all (it only
       appears as a Details heading listing its floors); OR
   (b) Parent building at one (Row, Col), and floors are listed under
       Details with (top|mid|bot) sub-positions.
   NEVER both at once (no "ground floor at Row4" AND "three story
   building at Row3").
4. Containment / attachment lives in Details, not in the table cells.
   Cells contain only a single object NAME (+ optional tags).
5. Directional triples in TRIPLES → enforce via cell positions AND tags.
6. IMPLICIT SCENE: if the story says "a room with X, Y, Z" and every
   object in the story is inside the room, DROP the room entirely — do
   NOT add it to the table or Details.  Place X, Y, Z directly.
7. Tags ONLY — never write English labels.  Use only:
   #front(...), #behind(...), #near(...), #far(...),
   #left(...), #right(...), #above(...), #below(...).
   Forbidden in Details bullets: "Front of:", "Behind:", "Near:",
   "Far from:", "Above:", "Below:" etc. Use the #tag(other) syntax.
8. ANTI-COLLAPSE: if two interior items have directional triples between
   them, use a (top/mid/bot/left/right) sub-position prefix in Details OR
   move one of them to its own table cell — never list them as plain
   siblings.
9. Object NAMES should be the canonical surface form that matches the
   TRIPLES head/tail strings.  Do NOT introduce hyphenated or
   comma-stripped variants of the same name elsewhere in the grid.

== TAG-GENEROSITY RULE (CRITICAL) ==
Emit tags eagerly — the QA module strictly requires explicit tags for
FRONT/BEHIND/NEAR/FAR and frequently needs explicit #above/#below for
vertical pairs.  Apply ALL of these:
- "X on/over Y" or "X covers Y"  =>  add `#above(Y)` to X AND `#below(X)` to Y.
- "bedcover / blanket / pillow / sheet / cushion / mat / rug / tablecloth"
  on its base  =>  the covering gets `#above(<base>)`.
- "roof on/of/above" a building  =>  roof gets `#above(<building>)`.
- "picture / poster / painting / mirror on the wall"  =>  the picture
  gets `#above(<wall>)` AND `#near(<wall>)`.
- "lamp on the wall / table" => lamp gets `#above(<base>)`.
- Foreground / background pair => Fg gets `#front(<Bg>)`, Bg gets `#behind(<Fg>)`.
- Two items in the same small container with no other relation =>
  give each a `#near(<sibling>)` tag.

== VERTICAL CO-OCCURRENCE RULE ==
If the STORY (or TRIPLES) says "X on Y" / "X above Y" / "X covers Y"
and you placed X and Y in the SAME (Row, Col) of the table OR same
sub-position bullet under one container, MOVE X to a higher Row (or a
sub-position with smaller (top) bias).  Items with a vertical relation
MUST live in different positions.

== INPUTS ==
STORY:
{story_text}

TRIPLES (one JSON object per line, extracted by a triples model):
{triples_text}

SCENE_ANALYSIS (structured cues — trust row_band / col_band / depth):
{scene_analysis}

Now produce the JSON.  The "grid_ascii" value MUST be the full Part A
table followed by a blank line and the Part B details.
"""

_OLD_GRID_GENERATION_PROMPT = r"""
You produce a 5-row × 5-column ASCII grid for spatial reasoning, given the
STORY, the TRIPLES (head, relation, tail), and a structured SCENE_ANALYSIS
JSON that lists each object with its row_band / col_band / depth /
attachments / contained_in, and any extra implicit relations.

TREAT SCENE_ANALYSIS AS GROUND TRUTH whenever it contradicts the triples for
LEFT/RIGHT/ABOVE/BELOW/FRONT/BEHIND placement — it has explicit row_band /
col_band cues derived from the story.  Use TRIPLES to fill in containment
and attachment that may be missing.

Output ONLY a JSON object with this exact schema:
{
  "grid_size": {"rows": 5, "cols": 5},
  "grid_ascii": "<ASCII grid>",
  "placement": [
    {"row": <int 1..5>, "col": <int 1..5>, "cell_text": "<exact cell contents>"}
  ]
}

ASCII FORMAT (MUST MATCH EXACTLY):
Col1 | Col2 | Col3 | Col4 | Col5
--------------------------------
Row1: <c1> | <c2> | <c3> | <c4> | <c5>
Row2: <c1> | <c2> | <c3> | <c4> | <c5>
Row3: <c1> | <c2> | <c3> | <c4> | <c5>
Row4: <c1> | <c2> | <c3> | <c4> | <c5>
Row5: <c1> | <c2> | <c3> | <c4> | <c5>

Use "—" (em-dash) for empty cells.  Multiple items in a cell are joined by " , ".

=========================
COORDINATE SEMANTICS
=========================
- Columns increase to the RIGHT  (Col1 leftmost, Col5 rightmost).
- Rows    increase DOWNWARD       (Row1 top, Row5 bottom).

LEFT(A,B)  => col(A) < col(B)
RIGHT(A,B) => col(A) > col(B)
ABOVE(A,B) => row(A) < row(B)
BELOW(A,B) => row(A) > row(B)

FRONT/BEHIND ENCODE DEPTH (z-axis projected onto columns):
  FRONT(A,B)  => A is in front of B (closer to viewer)
                  => col(A) > col(B)  AND  A's cell text ends with the tag #front(<B>)
  BEHIND(A,B) => A is behind B
                  => col(A) < col(B)  AND  A's cell text ends with the tag #behind(<B>)

  The tag is REQUIRED.  Without the tag the cell only means LEFT/RIGHT.

FOREGROUND / BACKGROUND (depth in scene):
- "in the foreground" => bottom rows (Row4-5)
- "in the background" => top rows    (Row1-2)
- Add #front / #behind tags between foreground and background objects.

=========================
CONTAINMENT (BRACES)
=========================
Render attachment / containment as  (Container { item , item , ... }).
- Use braces for SMALL tight containers: a window with curtains, a table
  with items on it, a wall with pictures, a door with a frame.
- Do NOT wrap a room/scene around every object.  A "room with X, Y, Z"
  is a scene; place X, Y, Z individually in their own cells.
- For nested containment chains "children in pool in garden", show
  (garden { (swimming pool { children }) }).
- For multi-storey buildings:  N-storey spans N+1 rows.  Use labels
  "ground", "floor1", "floor2", ... only on the floors above ground;
  the building name + descriptors appear ONCE on the ground row.

=========================
ANTI-BRACE-COLLAPSE RULE (CRITICAL)
=========================
If two objects have ANY directional triple between them
(LEFT / RIGHT / ABOVE / BELOW / FRONT / BEHIND), or between EITHER of
them and a third object, they MUST live in SEPARATE CELLS — never both
inside the same brace.

Examples of WRONG vs RIGHT:

  Story says: "a lamp on a night table"
  Triples:    EC(night table, bedside lamp), ABOVE(bedside lamp, night table)
  WRONG:  Row4 Col5: (night table { bedside lamp })
          [QA cannot read 'lamp ABOVE table' from a single cell.]
  RIGHT:  Row3 Col5: bedside lamp
          Row4 Col5: night table

  Story says: "houses on pathways"
  Triples:    EC(houses, pathways), ABOVE(houses, pathways)
  WRONG:  Row2 Col3: (grassy slope { houses , pathways })
  RIGHT:  Row2 Col3: houses
          Row3 Col3: pathways

  Story says: "phone on top of night table"
  Triples:    EC(night table, phone), ABOVE(phone, night table)
  WRONG:  Row4 Col5: (night table { phone })
  RIGHT:  Row3 Col5: phone
          Row4 Col5: night table

Braces are reserved for cases where the contained items have NO
directional relations — purely attached descriptors, e.g. colors /
materials / labels.  When in doubt, prefer separate cells over braces.

=========================
SCENE CONTAINER CORRECT DIRECTION (CRITICAL)
=========================
If the story says "a room with white walls", the ROOM is the container
and the WALLS are part of it.  Never write `(walls { room })` — that
inverts the containment.  Either render `(room { white walls })` only
when the room is a tight small container, OR drop the room entirely
(scene-level) and place each object individually.

=========================
NO-DUPLICATES RULE
=========================
Each distinct entity appears in EXACTLY ONE cell.
Scan all 25 cells before finalising.

=========================
GROUNDING CHECKS (do these silently before answering)
=========================
For EVERY directional triple in TRIPLES, verify the rule above holds.
For EVERY containment triple (EC / NTPP / NTPPI / TPP / TPPI / EQ), verify
the container brace is present (or, for scene-level rooms, that the
relation is implicit and items are placed individually).

=========================
PLACEMENT FROM SCENE_ANALYSIS
=========================
For each object in SCENE_ANALYSIS.objects:
  row_band "top"    => Row1-2
  row_band "middle" => Row3
  row_band "bottom" => Row4-5
  col_band "left"   => Col1-2
  col_band "center" => Col3
  col_band "right"  => Col4-5
  depth  "background" => top rows; "foreground" => bottom rows
  contained_in       => render the object inside its container's braces
  attached_to        => render the object inside the container's braces
                        ONLY when the attachment is small/tight (window,
                        wall, table, door, shelf).  Otherwise place
                        separately.

Resolve clashes (two objects competing for the same cell): give priority to
"foreground" / "background" assignments, then to explicit LEFT/RIGHT cues.

=========================
INPUTS
=========================
STORY:
{story_text}

TRIPLES (one JSON object per line, extracted by a triples model):
{triples_text}

SCENE_ANALYSIS (structured cues; trust row_band/col_band/depth here):
{scene_analysis}

Return the JSON.
"""


GRID_REPAIR_PROMPT = r"""
The grid below violates one or more of these rules.  Fix it.

Return ONLY a JSON object:
{
  "grid_size": {"rows": 5, "cols": 5},
  "grid_ascii": "<fixed grid>",
  "placement": [{"row":<int>,"col":<int>,"cell_text":"<text>"}]
}

RULES TO ENFORCE:
1) ASCII format is exact:
     Col1 | Col2 | Col3 | Col4 | Col5
     --------------------------------
     Row1: ... | ... | ... | ... | ...
     ...
     Row5: ... | ... | ... | ... | ...
   Use "—" for empty cells.
2) LEFT/RIGHT/ABOVE/BELOW: must satisfy column/row inequalities for every
   directional triple.
3) FRONT/BEHIND: require BOTH the column inequality AND the explicit
   #front(<tail>) / #behind(<tail>) tag in the head's cell.  Without the
   tag, the cell only encodes LEFT/RIGHT, which is wrong for FRONT/BEHIND.
4) Foreground => bottom rows (Row4-5).  Background => top rows (Row1-2).
5) Containment: small containers go inside braces (Container { items });
   scene-level rooms are implicit and their contents are placed individually.
6) NESTED CONTAINMENT: chains like A NTPPI B and B NTPPI C must render as
   (A { (B { C }) }), not flattened.
7) NO DUPLICATES across cells.  Each entity appears exactly once.
8) ANTI-BRACE-COLLAPSE: if two objects have a directional triple between
   them (LEFT / RIGHT / ABOVE / BELOW / FRONT / BEHIND), they MUST be in
   SEPARATE CELLS.  Never both inside `(X { Y , Z })`.  Move them out.
9) Scene containers (room/walls/building) NEVER appear inverted —
   `(walls { room })` is wrong; either `(room { walls })` for a tight
   container, or drop the scene container entirely.
10) Do NOT drop entities (except to remove a duplicate) and do NOT add new
   entities.  Minimal edits only.

STORY:
{story_text}

TRIPLES:
{triples_text}

BAD GRID:
{grid_ascii}
"""


def _grid_format_ok(grid_ascii: str) -> bool:
    if not grid_ascii: return False
    lines = [ln.rstrip("\n") for ln in grid_ascii.splitlines() if ln.strip() != ""]
    if len(lines) < 7: return False
    if lines[0].strip() != "Col1 | Col2 | Col3 | Col4 | Col5":
        return False
    if "-" not in lines[1]:
        return False
    row_lines = [ln for ln in lines if ln.strip().startswith("Row")]
    if len(row_lines) != 5: return False
    for i, ln in enumerate(row_lines, start=1):
        if not ln.strip().startswith(f"Row{i}:"): return False
        parts = ln.split(": ", 1)
        if len(parts) != 2: return False
        cells = parts[1].split(" | ")
        if len(cells) != 5: return False
    return True


def _parse_grid_cells(grid_ascii: str) -> Dict[Tuple[int, int], str]:
    cells: Dict[Tuple[int, int], str] = {}
    if not grid_ascii: return cells
    for ln in grid_ascii.splitlines():
        m = re.match(r"Row(\d+)\s*:\s*(.*)$", ln.strip(), flags=re.I)
        if not m: continue
        r = int(m.group(1))
        parts = m.group(2).split(" | ")
        if len(parts) != 5: continue
        for c in range(1, 6):
            cells[(r, c)] = parts[c - 1].strip()
    return cells


def _grid_has_relation_tokens_inside_cells(grid_ascii: str) -> bool:
    if not grid_ascii: return False
    for ln in grid_ascii.splitlines():
        if not ln.strip().lower().startswith("row"): continue
        for rel in DIR_RELS:
            if re.search(rf"\b{rel}\b", ln, re.I):
                return True
    return False


def _find_entity_in_cell(cell_text_lower: str, entity_lower: str) -> bool:
    if not entity_lower: return False
    pat = rf"(?<![a-z0-9]){re.escape(entity_lower)}(?![a-z0-9])"
    return re.search(pat, cell_text_lower) is not None


def _direction_violations(grid_ascii: str, triples: List[Dict[str, Any]]) -> List[str]:
    viols: List[str] = []
    cells = _parse_grid_cells(grid_ascii)
    if not cells: return ["grid_parse_failed"]
    def locate(ent: str) -> Optional[Tuple[int, int]]:
        e = (ent or "").strip().lower()
        if not e: return None
        for r in range(1, 6):
            for c in range(1, 6):
                if _find_entity_in_cell((cells.get((r, c), "") or "").lower(), e):
                    return (r, c)
        return None
    for t in triples or []:
        r = str(t.get("relation", "")).strip().upper()
        if r not in DIR_RELS: continue
        h = str(t.get("head", "")).strip()
        ta = str(t.get("tail", "")).strip()
        ph = locate(h); pt = locate(ta)
        if not ph or not pt: continue
        rh, ch = ph; rt, ct = pt
        ok = True
        if r == "LEFT":   ok = ch < ct
        elif r == "RIGHT": ok = ch > ct
        elif r == "ABOVE": ok = rh < rt
        elif r == "BELOW": ok = rh > rt
        elif r == "FRONT": ok = ch > ct
        elif r == "BEHIND": ok = ch < ct
        if not ok:
            viols.append(f"{h} {r} {ta} head=({rh},{ch}) tail=({rt},{ct})")
    return viols


def _detect_duplicate_entities(grid_ascii: str) -> List[str]:
    cells = _parse_grid_cells(grid_ascii)
    if not cells: return []
    entity_cells: Dict[str, List[str]] = {}
    for (r, c), cell_text in cells.items():
        s = (cell_text or "").strip()
        if not s or s == "—": continue
        items = _split_top_level_commas_and_cells(s)
        for it in items:
            if not it or it == "—": continue
            ents = (_extract_entities_from_paren_expr(it)
                    if it.startswith("(") and it.endswith(")") else [it])
            for e in ents:
                e_clean = _clean_spaces(e).lower()
                if not e_clean: continue
                entity_cells.setdefault(e_clean, []).append(f"R{r}C{c}")
    return [f"'{ent}' in {','.join(locs)}" for ent, locs in entity_cells.items() if len(locs) > 1]


def grid_needs_repair(story_text: str, grid_ascii: str, triples: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if not _grid_format_ok(grid_ascii):
        reasons.append("bad_grid_format")
    if _grid_has_relation_tokens_inside_cells(grid_ascii):
        reasons.append("relation_tokens_inside_cells")
    viols = _direction_violations(grid_ascii, triples)
    if viols and viols != ["grid_parse_failed"]:
        reasons.append("dir_violations: " + "; ".join(viols[:5]))
    dups = _detect_duplicate_entities(grid_ascii)
    if dups:
        reasons.append("duplicates: " + "; ".join(dups[:5]))
    return (len(reasons) > 0), reasons


def generate_grid(story_text: str,
                  triples: List[Dict[str, Any]],
                  scene: Optional[Dict[str, Any]] = None
                  ) -> Tuple[str, Dict[str, Any]]:
    """Generate the hierarchical TREE grid (no 5x5 format repair pass)."""
    merged_triples = list(triples or [])
    if scene:
        for et in _scene_extra_triples(scene):
            if et not in merged_triples:
                merged_triples.append(et)

    triples_text = _triples_to_text(merged_triples)
    scene_text = _story_analysis_to_text(scene) if scene else ""

    prompt = (GRID_GENERATION_PROMPT
              .replace("{story_text}", story_text)
              .replace("{triples_text}", triples_text)
              .replace("{scene_analysis}", scene_text))
    raw = call_grid_llm(prompt)
    obj = _extract_first_json_obj(raw)
    if obj and "grid_ascii" in obj and str(obj["grid_ascii"]).strip():
        return raw, obj
    # FALLBACK: Llama-style output wraps a valid markdown grid in invalid JSON
    # (literal newlines inside the "grid_ascii" string break json.loads).
    fallback = _extract_markdown_grid_from_raw(raw)
    if fallback:
        return raw, {"grid_ascii": fallback,
                     "_repair_reasons": ["recovered_markdown_from_invalid_json"]}
    return raw, {"grid_ascii": "", "_repair_reasons": ["grid_json_parse_failed"]}


def _extract_markdown_grid_from_raw(raw: str) -> str:
    """Recover a v10 markdown grid from free-form text whose surrounding JSON
    is malformed (e.g. Llama emits literal newlines inside the JSON string)."""
    if not raw:
        return ""
    m = re.search(r"\|\s*\|\s*\*\*Col1\*\*", raw)
    if not m:
        return ""
    start = m.start()
    tail = raw[start:]
    cut = re.search(r'"\s*,\s*"[a-zA-Z_]+"\s*:|"\s*}\s*$', tail, flags=re.DOTALL)
    if cut:
        tail = tail[:cut.start()]
    tail = tail.rstrip().rstrip('"').rstrip()
    if not re.search(r"^\|\s*\*\*Row\d+\*\*\s*\|", tail, re.MULTILINE):
        return ""
    return tail


def generate_grid_timed(story_text: str,
                        triples: List[Dict[str, Any]],
                        scene: Optional[Dict[str, Any]] = None
                        ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    t0 = _now()
    raw, obj = generate_grid(story_text, triples, scene)
    return raw, obj, {"total_sec": _secs(t0), "repair_happened": "#REPAIR_PASS" in (raw or "")}


# ============================================================
# ENTITIES IN GRID
# ============================================================
def extract_grid_entity_list(grid_ascii: str) -> List[str]:
    """
    Markdown-grid harvester.  Pulls names from:
      - 5x5 markdown table cells (skip "—"; strip tags / bold)
      - "**name** — at (Rowx, Coly)" headings in the Details section
      - bullets:  "- Inside (pos): name"  /  "- Attached (pos): name"
    """
    if not grid_ascii: return []
    text = grid_ascii
    ents: List[str] = []

    # Split table from details
    parts = re.split(r"\n\s*###\s*Details\s*\n", text, maxsplit=1, flags=re.I)
    table_part = parts[0]
    details_part = parts[1] if len(parts) > 1 else ""

    def _normalize_cell(c: str) -> str:
        c = re.sub(r"\*\*([^*]+)\*\*", r"\1", c)
        c = re.sub(r"#\w+\([^)]*\)", "", c)
        # collapse repeated whitespace, then drop stray punctuation runs
        c = re.sub(r"[\s,;]+", " ", c).strip()
        c = re.sub(r"[\s,;]+$", "", c)
        c = re.sub(r"^[\s,;]+", "", c)
        return c

    # --- Part A: table cells ---
    for ln in table_part.splitlines():
        if not ln.lstrip().startswith("|"): continue
        if re.match(r"\|[\s\-:|]+\|", ln): continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        for cell in cells[1:]:
            if not cell or cell in ("—", "-"): continue
            c = _normalize_cell(cell)
            if c:
                ents.append(c)

    # --- Part B: details headings ---
    for m in re.finditer(r"\*\*([^*\n]+?)\*\*\s*[—\-]", details_part):
        nm = _clean_spaces(m.group(1))
        if nm: ents.append(nm)

    # --- Part B: bullets ---
    _STRUCT_PREFIXES = re.compile(
        r"^(Inside|Attached)\s*(?:\([^)]*\))?\s*:\s*", flags=re.I)
    _SKIP_BULLET = re.compile(
        r"^(Front of|Behind|Near|Far from|Above|Below|Left of|Right of|"
        r"In front of|At|Position)\s*:\s*", flags=re.I)
    for ln in details_part.splitlines():
        s = ln.strip().lstrip("•").lstrip("*").strip()
        if not s.startswith("- "): continue
        body = s[2:].strip()
        # Skip verbose relation bullets — they're not entity names
        if _SKIP_BULLET.match(body):
            continue
        m = _STRUCT_PREFIXES.match(body)
        if m:
            body = body[m.end():]
        body = _normalize_cell(body)
        if body:
            ents.append(body)

    # Dedup near-identical names (comma-vs-no-comma, case)
    def _canon(s: str) -> str:
        return re.sub(r"[\s,]+", " ", s.lower()).strip()
    keep: List[str] = []
    seen_canon = set()
    for e in ents:
        e = _clean_spaces(e)
        if not e: continue
        ck = _canon(e)
        if ck in seen_canon: continue
        seen_canon.add(ck)
        keep.append(e)
    ents = keep

    seen = set(); out = []
    for e in ents:
        e = _clean_spaces(e)
        if not e: continue
        if e not in seen:
            out.append(e); seen.add(e)
    out = sorted(out, key=lambda x: (-len(x), x.lower()))
    return out


def build_entity_universe(rel_obj: Dict[str, Any]) -> List[str]:
    ents = [str(x).strip() for x in (rel_obj.get("entities") or []) if str(x).strip()]
    s = set(ents)
    for t in (rel_obj.get("triples") or []):
        h = str(t.get("head", "")).strip()
        ta = str(t.get("tail", "")).strip()
        if h: s.add(h)
        if ta: s.add(ta)
    return sorted(s, key=lambda x: (-len(x), x.lower()))


# ============================================================
# QUESTION-AWARE PRUNING
# ============================================================
GRID_PRUNE_BY_GPT_PROMPT = r"""
You are given a MARKDOWN SCENE GRID (5x5 table + Details), the entity
strings that appear in it, and a QUESTION.

Your job:
1. Pick the entities needed to answer the QUESTION (exact strings from
   ENTITY LIST).
2. Produce a pruned GRID keeping only those entities and the minimum
   surrounding context.

Output ONLY this JSON:
{
  "selected_entities": ["<exact string from ENTITY LIST>", "..."],
  "duplicate_entities_removed": [],
  "grid_ascii": "<pruned grid in the same Part A + Part B format>"
}

RULES:
- "selected_entities" must be a NON-EMPTY list.  If you cannot tell, include
  ALL entities from ENTITY LIST.  Never return [].
- Keep the SAME 5x5 markdown table shape.  Replace cells you exclude with
  "—".  Keep the tags (#front, #behind, #near, #above, #below, ...) on
  cells you keep.
- In the Details section, drop blocks for excluded objects.  Keep blocks
  for kept containers, but drop bullets for items you exclude.
- If pruning would leave the grid empty, return the FULL GRID unchanged.

== VAGUE-REFERENT MATCHING ==
- "the <color> thing" / "the <adjective> thing":  select every entity in
  ENTITY LIST whose name contains that adjective anywhere.  Be liberal —
  "purple thing" should match "purple striped blanket", "purple bedcover",
  etc.  Common adjectives:  white, grey, gray, green, yellow, orange,
  purple, blue, brown, black, red, dark, light, beige, pink, golden,
  silver, wooden, metal, glass, stone, marble, plastic, fabric.
- "the man" / "the men" / "the people" / "the person" / "the woman":
  select EVERY human-referent entity (people, person, man, men, woman,
  women, child, children, crowd, figure, statue).
- "the tree" / "the trees" / "the bush":  match any tree-like entity
  (tree, trees, palm, palm trunk, bush, vegetation, plants).
- "the X" where X is a common noun (bed, table, lamp, door, window,
  wall, etc.) — match the entity that has X anywhere in its name even
  if prefixed with adjectives.
- "the building" / "the house":  match anything ending in building /
  house / hostel / hotel / cabin / lodge / cottage.
- If question references something absent from ENTITY LIST entirely,
  return ALL entities (so the QA stage can still consult TRIPLES).

ENTITY LIST:
{entity_list}

QUESTION:
{question}

FULL GRID:
{grid_ascii}
"""


def _entity_matches_container_plus_descriptors(selected_ent: str, head_text: str, inside_items: List[str]) -> bool:
    se = (selected_ent or "").strip().lower()
    head = (head_text or "").strip().lower()
    if not se or not head: return False
    if head not in se: return False
    for it in inside_items or []:
        itl = (it or "").strip().lower()
        if not itl: continue
        if _find_entity_in_cell(se, itl): return True
        if itl in se and len(itl) <= 8: return True
    return False


def _cell_contains_selected_or_composite(cell: str, keep_list: List[str]) -> bool:
    s = (cell or "").strip()
    if not s or s == "—": return False
    low = s.lower()
    for e in keep_list:
        if _find_entity_in_cell(low, e.lower()): return True
    m = re.match(r"^\((.*)\)$", s)
    if not m: return False
    inner = m.group(1).strip()
    m2 = re.match(r"^(.*)\{\s*(.*)\s*\}\s*$", inner)
    if not m2: return False
    head = m2.group(1).strip()
    inside = m2.group(2).strip()
    items = [x.strip() for x in _split_top_level_commas(inside) if x.strip()]
    for e in keep_list:
        if _entity_matches_container_plus_descriptors(e, head, items): return True
    return False


def _prune_cell_text(cell: str, keep_set: set) -> str:
    s = (cell or "").strip()
    if not s or s == "—": return "—"
    keep_list = [x for x in keep_set if x]
    if not _cell_contains_selected_or_composite(s, keep_list):
        return "—"

    def prune_expr(expr: str) -> str:
        expr = expr.strip()
        if not expr: return ""
        m = re.match(r"^\((.*)\)$", expr.strip())
        if m:
            inner = m.group(1).strip()
            m2 = re.match(r"^(.*)\{\s*(.*)\s*\}\s*$", inner)
            if m2:
                head = m2.group(1).strip()
                inside = m2.group(2).strip()
                items = [x.strip() for x in _split_top_level_commas(inside) if x.strip()]
                head_keep = any(_find_entity_in_cell(head.lower(), e.lower()) for e in keep_list)
                composite_keep = any(_entity_matches_container_plus_descriptors(e, head, items) for e in keep_list)
                if head_keep or composite_keep:
                    kept_items = []
                    for it in items:
                        itp = it.strip()
                        if not itp: continue
                        if itp.startswith("(") and itp.endswith(")"):
                            sub = prune_expr(itp)
                            if sub: kept_items.append(sub)
                        else:
                            kept_items.append(itp)
                    if kept_items:
                        return f"({head} {{ " + " , ".join(kept_items) + " }})"
                    return f"({head})"
                # Otherwise: keep only matching children
                kept_items = []
                for it in items:
                    sub = prune_expr(it)
                    if sub: kept_items.append(sub)
                if kept_items:
                    return f"({head} {{ " + " , ".join(kept_items) + " }})"
                return ""
            else:
                head_keep = any(_find_entity_in_cell(inner.lower(), e.lower()) for e in keep_list)
                return f"({inner})" if head_keep else ""
        else:
            ok = any(_find_entity_in_cell(expr.lower(), e.lower()) for e in keep_list)
            return expr if ok else ""

    pruned = prune_expr(s)
    if not pruned: return s  # better than blank
    pruned = pruned.strip()
    return pruned if pruned else "—"


def _render_5x5(cells: Dict[Tuple[int, int], str]) -> str:
    header = "Col1 | Col2 | Col3 | Col4 | Col5"
    sep    = "--------------------------------"
    lines = [header, sep]
    for r in range(1, 6):
        row_cells = []
        for c in range(1, 6):
            txt = (cells.get((r, c), "—") or "—").strip()
            row_cells.append(txt if txt else "—")
        lines.append(f"Row{r}: " + " | ".join(row_cells))
    return "\n".join(lines)


def prune_grid_ascii(grid_ascii: str, selected_entities: List[str]) -> Tuple[str, Dict[str, Any]]:
    cells = _parse_grid_cells(grid_ascii)
    if not cells: return grid_ascii, {"note": "grid_parse_failed"}
    keep_set = set([x for x in (selected_entities or []) if x])
    pruned_cells = {(r, c): _prune_cell_text(txt, keep_set) for (r, c), txt in cells.items()}
    non_empty = [(r, c) for (r, c), t in pruned_cells.items() if (t or "").strip() != "—"]
    if not non_empty:
        return grid_ascii, {"note": "no_entities_found_in_grid_kept_full_grid"}
    rmin = min(r for r, _ in non_empty); rmax = max(r for r, _ in non_empty)
    cmin = min(c for _, c in non_empty); cmax = max(c for _, c in non_empty)
    h = rmax - rmin + 1; w = cmax - cmin + 1
    start_r = max(1, min(6 - h, 3 - (h // 2)))
    start_c = max(1, min(6 - w, 3 - (w // 2)))
    embedded = {(r, c): "—" for r in range(1, 6) for c in range(1, 6)}
    for rr in range(rmin, rmax + 1):
        for cc in range(cmin, cmax + 1):
            txt = pruned_cells.get((rr, cc), "—")
            tr = start_r + (rr - rmin); tc = start_c + (cc - cmin)
            if 1 <= tr <= 5 and 1 <= tc <= 5:
                embedded[(tr, tc)] = txt
    return _render_5x5(embedded), {
        "bbox": {"rmin": rmin, "rmax": rmax, "cmin": cmin, "cmax": cmax},
        "embedded_at": {"start_row": start_r, "start_col": start_c},
        "selected_entities": selected_entities,
    }


def _grid_is_empty(grid_ascii: str) -> bool:
    # Accept BOTH the old ASCII "RowN: ..." rows and the v10 markdown rows
    # "| **RowN** | ... |". Earlier this only matched the ASCII form, so every
    # valid pruned markdown grid was flagged empty and the pipeline fell back
    # to the full grid.
    for line in (grid_ascii or "").split("\n"):
        ls = line.strip()
        if re.match(r"^Row\d+:", ls):
            content = re.sub(r"^Row\d+:\s*", "", ls)
        elif re.match(r"^\|\s*\*\*Row\d+\*\*\s*\|", ls):
            content = re.sub(r"^\|\s*\*\*Row\d+\*\*\s*\|", "", ls).rstrip("|")
        else:
            continue
        for cell in content.split("|"):
            cell = cell.strip()
            if cell and cell != "—" and cell != "-":
                return False
    return True


def llm_prune_grid(grid_ascii: str, question: str, entity_list: List[str]) -> Tuple[str, Dict[str, Any]]:
    prompt = (GRID_PRUNE_BY_GPT_PROMPT
              .replace("{grid_ascii}", grid_ascii)
              .replace("{question}", question)
              .replace("{entity_list}", json.dumps(entity_list, ensure_ascii=False)))
    raw = call_grid_llm(prompt)
    obj = _extract_first_json_obj(raw)

    if obj and "grid_ascii" in obj:
        # Normalize selected entities -> must come from entity_list
        sel = obj.get("selected_entities") or []
        if not isinstance(sel, list): sel = []
        matched: List[str] = []
        for x in sel:
            xs = str(x).strip()
            if xs in entity_list and xs not in matched:
                matched.append(xs); continue
            xs_clean = re.sub(r"[{}()\[\]]", " ", xs)
            xs_clean = re.sub(r"#\w+\([^)]*\)", "", xs_clean)
            xs_clean = _clean_spaces(xs_clean).lower()
            for e in entity_list:
                el = e.lower()
                if el in xs_clean or xs_clean in el:
                    if e not in matched: matched.append(e)
        obj["selected_entities"] = matched

        pruned_grid = obj.get("grid_ascii", "")
        # If LLM produced an empty pruned grid -> deterministic prune; else
        # full grid.
        if _grid_is_empty(pruned_grid):
            if matched:
                det_grid, _ = prune_grid_ascii(grid_ascii, matched)
                if not _grid_is_empty(det_grid):
                    obj["grid_ascii"] = det_grid
                    obj["_note"] = "llm_pruned_empty_used_deterministic"
                else:
                    obj["grid_ascii"] = grid_ascii
                    obj["_note"] = "llm+det_pruned_empty_used_full_grid"
            else:
                obj["grid_ascii"] = grid_ascii
                obj["_note"] = "no_entities_matched_used_full_grid"
        return raw, obj

    # JSON parse failed. Try to recover a markdown grid directly from the
    # raw text (Llama emits valid markdown wrapped in invalid JSON).
    recovered = _extract_markdown_grid_from_raw(raw)
    if recovered and not _grid_is_empty(recovered):
        sel: List[str] = []
        m_sel = re.search(r'"selected_entities"\s*:\s*\[([^\]]*)\]', raw or "", flags=re.DOTALL)
        if m_sel:
            for tok in re.findall(r'"([^"]+)"', m_sel.group(1)):
                tok = tok.strip()
                if tok in entity_list and tok not in sel:
                    sel.append(tok)
        if not sel:
            low = (raw or "").lower()
            for e in entity_list:
                if e.lower() in low and e not in sel:
                    sel.append(e)
        return raw, {
            "selected_entities": sel or list(entity_list),
            "duplicate_entities_removed": [],
            "grid_ascii": recovered,
            "_note": "recovered_markdown_from_invalid_json",
        }
    return raw, {
        "selected_entities": list(entity_list),
        "duplicate_entities_removed": [],
        "grid_ascii": grid_ascii,
        "_note": "llm_prune_json_failed_used_full_grid",
    }

# ============================================================
# QA PROMPTS
# ============================================================
def build_qa_schema(candidates: List[str]) -> str:
    cand = candidates if candidates else ["Yes", "No"]
    return (
        "Return ONLY a JSON object (no markdown) with keys:\n"
        '{\n'
        '  "justification": "concise reasoning grounded ONLY in the provided input",\n'
        f'  "answer": "one of: {cand}"\n'
        '}\n'
        "Do not output anything else.\n"
    )


PROMPT_TEXT_ONLY = r"""
You answer a multiple-choice question using ONLY the STORY text.

STORY:
{story_text}

QUESTION:
{question}

{schema}
"""

PROMPT_RELATIONS_ONLY = r"""
You answer a multiple-choice question using ONLY the extracted TRIPLES.
Each triple is a JSON object {"head", "relation", "tail"} meaning
REL(head, tail) i.e. "head is REL of tail".

RELATIONS allowed:
  RCC8: DC, EC, PO, EQ, TPP, NTPP, TPPI, NTPPI
  Directional: LEFT, RIGHT, ABOVE, BELOW, FRONT, BEHIND
  Distance:    NEAR, FAR

TRIPLES (one per line):
{triples_text}

QUESTION:
{question}

{schema}
"""

PROMPT_TEXT_RELATIONS = r"""
You answer a multiple-choice question using the STORY and the TRIPLES.
Triples are JSON {"head","relation","tail"} read as REL(head, tail).

STORY:
{story_text}

TRIPLES:
{triples_text}

QUESTION:
{question}

{schema}
"""

PROMPT_GRID_ONLY = r"""
You answer a multiple-choice question using the SCENE GRID below.  The
grid has TWO parts:

PART A — a 5x5 markdown TABLE.  Each cell either contains a top-level
object NAME (+ optional tags) or "—".  Rows go top→bottom (Row1 = top),
columns go left→right (Col1 = leftmost).

PART B — Details.  For every object with interior items, a block like:
    **<object name>** — at (Row?, Col?)
    - Inside (pos): <item>
    - Attached (pos): <item>
where pos is one of (top, mid, bot, left, right, center) — encoding the
item's position WITHIN that container.

TRIPLES are included as a secondary fall-back ONLY when the grid is silent.

Decision rules for two entities A and B:
- If BOTH are top-level (table cells):
    LEFT(A,B)   iff col(A) < col(B).
    RIGHT(A,B)  iff col(A) > col(B).
    ABOVE(A,B)  iff row(A) < row(B).
    BELOW(A,B)  iff row(A) > row(B).
    FRONT(A,B)  iff A has tag #front(B).
    BEHIND(A,B) iff A has tag #behind(B).
    NEAR(A,B)   iff A has tag #near(B).
    FAR(A,B)    iff A has tag #far(B).

- If A is an interior item under container C and B is also interior of C:
    LEFT/RIGHT/ABOVE/BELOW are decided by the (pos) prefix in C's Details:
      top    => smallest row,  bot    => largest row
      left   => smallest col,  right  => largest col
      center / mid             => middle
    If both have the same (pos), they tie unless an explicit #tag(B)
    appears on A's line.

- If A is interior of container C and B is some other top-level object D:
    Use C's table cell as A's effective (row, col).  Then compare with
    B's table cell.  Override only if A has an explicit #tag(B).

- CONTAINS(A,B):  TRUE iff B appears under A in Part B (Inside or
                   Attached),
                  OR B is transitively nested under A (any depth),
                  OR B is a child / part of A per TRIPLES (NTPP/NTPPI/TPP/TPPI).
- NEAR(A,B):      Also TRUE when A and B are in a TRANSITIVE containment
                   chain (A inside C, C inside D, B inside D), OR they
                   appear at the same Row of the same container.

== COMMONSENSE FALLBACKS (apply when the grid is silent) ==
Use these when no explicit tag or row/col gives a position:
- Covering items (bedcover, blanket, sheet, pillow, cushion, mat, rug,
  tablecloth, roof, canopy, lid, ornament, picture on wall, frame) sit
  ABOVE their base.  E.g. "bedcover ABOVE bed", "roof ABOVE building",
  "picture ABOVE wall".
- Lamps / fixtures attached to walls or hung from a ceiling are ABOVE
  whatever sits on the floor beneath them.
- "Foreground" items are FRONT of "background" items, and vice versa.
- "X with Y" (Y attached to X) typically means Y NEAR X, and if Y is a
  covering / topping element, also Y ABOVE X.
- A "thing" question with a color/material adjective ("the white thing",
  "the wooden thing") refers to any entity whose name OR descriptor
  contains that adjective.  Match liberally over Details / tags.
- Containment is transitive — if X inside A and A inside B, then X
  inside B.  Answer "Is X in B?" Yes.

== VAGUE REFERENT HANDLING ==
- "the X thing" / "the X one" => map to any entity whose name contains X
  as an adjective, color, material, or noun.  Search BOTH the table
  cells AND the bullet items.
- "the man" / "the people" => match any human-referent entity
  (people, person, man, men, woman, women, child, children, crowd).
- "the tree" / "the trees" => trunk / palm trunk / tree / trees / bushes.
- If the question entity has no match in the grid, use TRIPLES.

If neither part of the grid mentions the entity AND the commonsense
fallbacks don't clearly resolve it, fall back to TRIPLES.

Output JSON only:
{
  "justification": "<grounded reasoning citing the table cell or Details (pos)>",
  "answer": "<one of the candidate answers>"
}

SCENE GRID:
{grid_ascii}

TRIPLES (secondary, one JSON object per line):
{triples_text}

QUESTION:
{question}

{schema}
"""


def llm_answer(prompt: str, candidates: List[str]) -> Tuple[str, Dict[str, Any]]:
    """QA call — Qwen3-32B-FP8 via vLLM."""
    raw = call_qwen(prompt)
    obj = _extract_first_json_obj(raw)
    if obj and isinstance(obj, dict):
        ans = obj.get("answer", obj.get("selected_option", ""))
        just = obj.get("justification", "")
        ans_norm = _normalize_candidate(str(ans), candidates)
        return raw, {"justification": str(just), "answer": ans_norm}
    ans2 = _extract_answer_fallback(raw, candidates)
    if ans2:
        return raw, {"justification": raw.strip()[:2000], "answer": ans2}
    return raw, {"justification": f"(parse_failed) {raw.strip()[:2000]}", "answer": candidates[0] if candidates else ""}


# ============================================================
# ENSEMBLE DECODER
# ============================================================
ENSEMBLE_PROMPT = r"""
You are an expert ensemble decoder for a spatial-reasoning QA system.

Five expert solvers have each produced a (justification, answer) pair for the
SAME multiple-choice QUESTION.  Each solver had a different view of the data:

  - text_only        : just the original STORY text.
  - relations_only   : just the extracted TRIPLES (head, relation, tail).
  - text_relations   : STORY + TRIPLES.
  - grid_only_full   : a hierarchical ROW/COL TREE rendered from STORY + TRIPLES.
  - grid_only_pruned : a question-aware pruned subset of the same tree.

Your job: read all five (justification, answer) pairs and pick the SINGLE BEST
final answer.  You should NOT simply majority-vote — if four solvers agree but
their reasoning is flawed and the fifth provides a correct, well-grounded
justification, prefer the fifth.

Decision rules:
- For LEFT/RIGHT/ABOVE/BELOW questions, prefer solvers whose justification cites
  explicit coordinates / triples / cells.
- For FRONT/BEHIND questions, trust solvers that reference the #front/#behind
  tag explicitly; column position alone is NOT sufficient.
- For NEAR/FAR questions, prefer text_only / text_relations when triples are
  silent on NEAR/FAR — proximity is largely commonsense.
- For containment / part-of (RCC8) questions, prefer solvers that read STORY
  directly ("a room with X" patterns).

Return ONLY valid JSON (no markdown):
{
  "justification": "<one short paragraph explaining your synthesis>",
  "answer": "<one of the candidate answers>"
}

QUESTION:
{question}

CANDIDATE ANSWERS:
{candidates}

EXPERT 1 — text_only:
  answer: {a_text}
  justification: {j_text}

EXPERT 2 — relations_only:
  answer: {a_rel}
  justification: {j_rel}

EXPERT 3 — text_relations:
  answer: {a_tr}
  justification: {j_tr}

EXPERT 4 — grid_only_full:
  answer: {a_gf}
  justification: {j_gf}

EXPERT 5 — grid_only_pruned:
  answer: {a_gp}
  justification: {j_gp}
"""


def _trim(s: str, n: int = 600) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…"


def ensemble_answer(question: str,
                    candidates: List[str],
                    per_mode: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    prompt = (ENSEMBLE_PROMPT
              .replace("{question}", question)
              .replace("{candidates}", json.dumps(candidates, ensure_ascii=False))
              .replace("{a_text}", per_mode["text_only"]["answer"])
              .replace("{j_text}", _trim(per_mode["text_only"]["justification"]))
              .replace("{a_rel}",  per_mode["relations_only"]["answer"])
              .replace("{j_rel}",  _trim(per_mode["relations_only"]["justification"]))
              .replace("{a_tr}",   per_mode["text_relations"]["answer"])
              .replace("{j_tr}",   _trim(per_mode["text_relations"]["justification"]))
              .replace("{a_gf}",   per_mode["grid_only_full"]["answer"])
              .replace("{j_gf}",   _trim(per_mode["grid_only_full"]["justification"]))
              .replace("{a_gp}",   per_mode["grid_only_pruned"]["answer"])
              .replace("{j_gp}",   _trim(per_mode["grid_only_pruned"]["justification"])))
    raw = call_qwen(prompt)
    obj = _extract_first_json_obj(raw)
    if obj and isinstance(obj, dict):
        ans = obj.get("answer", obj.get("selected_option", ""))
        just = obj.get("justification", "")
        ans_norm = _normalize_candidate(str(ans), candidates)
        return raw, {"justification": str(just), "answer": ans_norm}
    ans2 = _extract_answer_fallback(raw, candidates)
    if ans2:
        return raw, {"justification": raw.strip()[:2000], "answer": ans2}
    # final fallback: majority vote among 5
    from collections import Counter
    c = Counter(per_mode[m]["answer"] for m in per_mode if per_mode[m]["answer"])
    fallback = c.most_common(1)[0][0] if c else (candidates[0] if candidates else "")
    return raw, {"justification": "(ensemble parse failed; majority vote)", "answer": fallback}


def llm_answer_timed(prompt: str, candidates: List[str]) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    t0 = _now()
    raw, obj = llm_answer(prompt, candidates)
    return raw, obj, {"total_sec": _secs(t0)}


# ============================================================
# RUN ONE CONTEXT
# ============================================================
def run_one_context(ctx: Dict[str, Any]) -> Dict[str, Any]:
    t_ctx0 = _now()
    timings: Dict[str, Any] = {}
    ctx_id = ctx.get("Context_id", "")
    story_list = ctx.get("story", [])
    story_text = _format_story(story_list)

    # 1) Relations (Qwen3-32B)
    t0 = _now()
    rel_raw, rel_obj, rel_t = extract_relations_timed(story_text)
    timings["relations"] = rel_t
    timings["relations"]["wall_total_sec"] = _secs(t0)
    triples = rel_obj.get("triples", [])

    # 2) Story analysis (GPT-5.1 low) — structured spatial cues from the story
    t0 = _now()
    scene_raw, scene_obj = analyze_story(story_text, triples)
    timings["story_analysis"] = {"total_sec": _secs(t0)}

    # 3) Triples text (with extras from scene analysis merged for downstream prompts)
    merged_triples = list(triples)
    for et in _scene_extra_triples(scene_obj):
        if et not in merged_triples:
            merged_triples.append(et)
    triples_text = _triples_to_text(merged_triples)

    # 4) Grid (uses STORY + TRIPLES + SCENE_ANALYSIS)
    t0 = _now()
    grid_raw, grid_obj, grid_t = generate_grid_timed(story_text, triples, scene_obj)
    timings["grid"] = grid_t
    timings["grid"]["wall_total_sec"] = _secs(t0)
    grid_ascii = str(grid_obj.get("grid_ascii", "")).strip()

    grid_entity_list = extract_grid_entity_list(grid_ascii)

    if PRINT_CONTEXT:
        print("\n" + "=" * 110)
        print("Context_id:", ctx_id)
        print("STORY:", story_text)
    if PRINT_RELATIONS:
        print("\nTRIPLES:\n", triples_text if triples_text else "(none)")
    if PRINT_GRID:
        print("\nGRID:\n", grid_ascii)

    per_question = []
    mode_correct = {"text_only": 0, "relations_only": 0, "text_relations": 0,
                    "grid_only_full": 0, "grid_only_pruned": 0, "ensemble": 0}
    mode_total = 0
    timings["questions"] = []

    questions = ctx.get("questions", []) or []
    for qi, q in enumerate(questions):
        qtext = _clean_spaces(str(q.get("question", "")))
        candidates = [str(x).strip() for x in (q.get("candidate_answers") or ["Yes", "No"])]
        gt_raw = q.get("answer", [""])
        gt_val = gt_raw[0] if isinstance(gt_raw, list) and gt_raw else gt_raw
        gt = _normalize_candidate(str(gt_val or ""), candidates)
        schema = build_qa_schema(candidates)

        # 3a) Prune
        t_prune0 = _now()
        pruned_raw, pruned_obj = llm_prune_grid(grid_ascii, qtext, grid_entity_list)
        pruned_grid_ascii = pruned_obj.get("grid_ascii", grid_ascii).strip()
        if _grid_is_empty(pruned_grid_ascii):
            pruned_grid_ascii = grid_ascii
            pruned_obj["_note"] = "post_check_empty_used_full_grid"
        prune_timing = {"total_sec": _secs(t_prune0)}
        selected_entities = pruned_obj.get("selected_entities", []) or []

        # 3b) QA in 5 modes
        p_text = PROMPT_TEXT_ONLY.replace("{story_text}", story_text).replace("{question}", qtext).replace("{schema}", schema)
        p_rel  = PROMPT_RELATIONS_ONLY.replace("{triples_text}", triples_text).replace("{question}", qtext).replace("{schema}", schema)
        p_tr   = PROMPT_TEXT_RELATIONS.replace("{story_text}", story_text).replace("{triples_text}", triples_text).replace("{question}", qtext).replace("{schema}", schema)
        p_grid_full   = PROMPT_GRID_ONLY.replace("{grid_ascii}", grid_ascii).replace("{triples_text}", triples_text).replace("{question}", qtext).replace("{schema}", schema)
        p_grid_pruned = PROMPT_GRID_ONLY.replace("{grid_ascii}", pruned_grid_ascii).replace("{triples_text}", triples_text).replace("{question}", qtext).replace("{schema}", schema)

        # Run the 5 base modes in parallel for speed
        t_q0 = _now()
        with ThreadPoolExecutor(max_workers=5) as ex_q:
            f_text = ex_q.submit(llm_answer_timed, p_text, candidates)
            f_rel  = ex_q.submit(llm_answer_timed, p_rel, candidates)
            f_tr   = ex_q.submit(llm_answer_timed, p_tr, candidates)
            f_gf   = ex_q.submit(llm_answer_timed, p_grid_full, candidates)
            f_gp   = ex_q.submit(llm_answer_timed, p_grid_pruned, candidates)
            raw_text, out_text, t_text = f_text.result()
            raw_rel,  out_rel,  t_relq = f_rel.result()
            raw_tr,   out_tr,   t_trq  = f_tr.result()
            raw_gf,   out_gf,   t_gf   = f_gf.result()
            raw_gp,   out_gp,   t_gp   = f_gp.result()

        # Ensemble decoder (sees all 5 answers + justifications)
        per_mode_views = {
            "text_only":        out_text,
            "relations_only":   out_rel,
            "text_relations":   out_tr,
            "grid_only_full":   out_gf,
            "grid_only_pruned": out_gp,
        }
        t_e0 = _now()
        raw_ens, out_ens = ensemble_answer(qtext, candidates, per_mode_views)
        t_ens = {"total_sec": _secs(t_e0)}
        t_q1 = _now()

        timings["questions"].append({
            "q_index": qi,
            "total_question_sec": _secs(t_q0, t_q1),
            "grid_prune": prune_timing,
            "text_only": t_text, "relations_only": t_relq, "text_relations": t_trq,
            "grid_only_full": t_gf, "grid_only_pruned": t_gp,
            "ensemble": t_ens,
        })

        def is_correct(pred_obj: Dict[str, Any]) -> bool:
            return _normalize_candidate(pred_obj.get("answer", ""), candidates) == gt

        rec = {
            "q_index": qi, "question": qtext, "ground_truth": gt,
            "meta": {
                "q_type": q.get("q_type"),
                "num_1st_context_sentences": q.get("num_1st_context_sentences"),
                "step_of_reasoning": q.get("step_of_reasoning"),
                "commonsense_question": q.get("commonsense_question"),
                "candidate_answers": candidates,
            },
            "entity_selection": {
                "entity_universe": grid_entity_list,
                "raw": pruned_raw,
                "selected_entities": selected_entities,
                "note": pruned_obj.get("_note", ""),
            },
            "grid_full":   {"grid_ascii": grid_ascii},
            "grid_pruned": {"grid_ascii": pruned_grid_ascii,
                            "selected_entities": selected_entities,
                            "note": pruned_obj.get("_note", "")},
            "text_only":      {"raw": raw_text, "justification": out_text.get("justification", ""),
                                "answer": out_text.get("answer", ""), "lm_correct": is_correct(out_text)},
            "relations_only": {"raw": raw_rel, "justification": out_rel.get("justification", ""),
                                "answer": out_rel.get("answer", ""), "lm_correct": is_correct(out_rel)},
            "text_relations": {"raw": raw_tr, "justification": out_tr.get("justification", ""),
                                "answer": out_tr.get("answer", ""), "lm_correct": is_correct(out_tr)},
            "grid_only_full": {"raw": raw_gf, "justification": out_gf.get("justification", ""),
                                "answer": out_gf.get("answer", ""), "lm_correct": is_correct(out_gf)},
            "grid_only_pruned": {"raw": raw_gp, "justification": out_gp.get("justification", ""),
                                 "answer": out_gp.get("answer", ""), "lm_correct": is_correct(out_gp)},
            "ensemble": {"raw": raw_ens, "justification": out_ens.get("justification", ""),
                         "answer": out_ens.get("answer", ""), "lm_correct": is_correct(out_ens)},
        }
        per_question.append(rec)
        mode_total += 1
        for m in mode_correct:
            if rec[m]["lm_correct"]: mode_correct[m] += 1

        if PRINT_QA_SUMMARY:
            print(f"\n--- Q{qi} ---  GT={gt}")
            for m in mode_correct:
                print(f"  {m:18s} -> {rec[m]['answer']} correct={rec[m]['lm_correct']}")

    ctx_summary = {}
    if mode_total > 0:
        for k in mode_correct:
            ctx_summary[k] = {"correct": mode_correct[k], "total": mode_total,
                              "accuracy": mode_correct[k] / mode_total}
    timings["context_total_sec"] = _secs(t_ctx0)

    return {
        "Context_id": ctx_id,
        "story": story_list,
        "story_text": story_text,
        "relations": {
            "raw": rel_raw,
            "parsed": rel_obj,
            "triples_text": triples_text,   # includes extras from scene analysis
            "merged_triples": merged_triples,
        },
        "story_analysis": {
            "raw": scene_raw,
            "parsed": scene_obj,
        },
        "grid": {
            "raw": grid_raw,
            "parsed": grid_obj,
            "grid_ascii": grid_ascii,
            "grid_entity_list": grid_entity_list,
        },
        "questions": questions,
        "per_question_records": per_question,
        "context_summary": ctx_summary,
        "timings": timings,
    }


# ============================================================
# MAIN
# ============================================================
_save_lock = threading.Lock()

def _save_partial(out_path: str, all_results: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    with _save_lock:
        index_obj = dict(meta)
        index_obj["usage"] = dict(USAGE)
        index_obj["results"] = all_results
        _write_json(out_path, index_obj)


def main() -> None:
    t_run0 = _now()
    dataset = _read_json(INPUT_JSON)
    data = dataset.get("data", []) or []

    if SKIP_CONTEXTS:
        data = data[int(SKIP_CONTEXTS):]
    if PROCESS_CONTEXTS is not None:
        data = data[: int(PROCESS_CONTEXTS)]

    # Resume support
    all_results: List[Dict[str, Any]] = []
    if Path(OUTPUT_JSON).exists():
        try:
            prev = _read_json(OUTPUT_JSON)
            all_results = prev.get("results", []) if isinstance(prev, dict) else []
        except Exception:
            all_results = []
    done_ids = {r.get("Context_id") for r in all_results if isinstance(r, dict)}

    to_run = [ctx for ctx in data if ctx.get("Context_id") not in done_ids]
    print(f"Dataset: {dataset.get('name','(unknown)')}")
    print(f"Contexts total: {len(data)}  already done: {len(done_ids)}  to-run: {len(to_run)}")
    print(f"Workers: {NUM_CONTEXT_WORKERS}")
    print(f"Models: relations + QA (5 modes) + ensemble = {VLLM_MODEL}  (vLLM @ {VLLM_BASE_URL})")
    if GRID_BACKEND == "openai":
        print(f"        story_analysis + grid (gen+repair+prune) = {OPENAI_GRID_MODEL}  (OpenAI, reasoning={OPENAI_GRID_REASONING})")
    else:
        print(f"        story_analysis + grid (gen+repair+prune) = {VLLM_MODEL}  (vLLM @ {VLLM_BASE_URL})")
    print(f"Output: {OUTPUT_JSON}")

    meta_base = {
        "dataset_name": dataset.get("name"),
        "models": {
            "relations_qa_model": VLLM_MODEL,
            "vllm_base_url": VLLM_BASE_URL,
            "grid_backend": GRID_BACKEND,
            "grid_model": VLLM_MODEL if GRID_BACKEND == "vllm" else OPENAI_GRID_MODEL,
            "grid_reasoning_effort": OPENAI_GRID_REASONING if GRID_BACKEND == "openai" else None,
        },
        "num_contexts_in_input_file": len(data),
        "num_context_workers": NUM_CONTEXT_WORKERS,
    }

    processed_so_far = 0
    futures = {}
    with ThreadPoolExecutor(max_workers=NUM_CONTEXT_WORKERS) as ex:
        for ctx in to_run:
            futures[ex.submit(run_one_context, ctx)] = ctx.get("Context_id")
        for fut in as_completed(futures):
            ctx_id = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {
                    "Context_id": ctx_id, "error": str(e),
                }
                print(f"[ERROR] {ctx_id}: {e}")
            all_results.append(result)
            processed_so_far += 1
            if PRINT_PROGRESS:
                cs = result.get("context_summary", {}) if isinstance(result, dict) else {}
                summary_bits = []
                for m in ["relations_only", "text_relations", "grid_only_pruned", "ensemble"]:
                    info = cs.get(m, {})
                    if info.get("total"):
                        summary_bits.append(f"{m}={info['correct']}/{info['total']}")
                print(f"[{processed_so_far:3d}/{len(to_run)}] {ctx_id}  " + "  ".join(summary_bits))
            if processed_so_far % SAVE_EVERY == 0:
                _save_partial(OUTPUT_JSON, all_results, meta_base)

    # Compute global summary
    counts = defaultdict(int); totals = defaultdict(int)
    for r in all_results:
        cs = r.get("context_summary", {}) if isinstance(r, dict) else {}
        for m in ["text_only", "relations_only", "text_relations",
                  "grid_only_full", "grid_only_pruned", "ensemble"]:
            counts[m] += int(cs.get(m, {}).get("correct", 0) or 0)
            totals[m] += int(cs.get(m, {}).get("total", 0) or 0)
    global_summary = {m: {"correct": counts[m], "total": totals[m],
                          "accuracy": (counts[m] / totals[m]) if totals[m] else None}
                      for m in counts}

    final = dict(meta_base)
    final["global_summary"] = global_summary
    final["run_total_sec"] = _secs(t_run0)
    final["usage"] = dict(USAGE)
    final["results"] = all_results
    _write_json(OUTPUT_JSON, final)

    print("\nDone. Global summary:")
    for k, v in global_summary.items():
        print(f"  {k:18s}: {v['correct']}/{v['total']}  acc={v['accuracy']}")
    print(f"Total run time: {final['run_total_sec']:.1f} sec")
    print("\nToken / call usage:")
    for kind, u in USAGE.items():
        rt = f" reasoning_tok={u.get('reasoning_tokens',0)}" if kind == "gpt" else ""
        print(f"  {kind:5s}: calls={u['calls']}  in_tok={u['input_tokens']}  out_tok={u['output_tokens']}{rt}  cumulative_wall_sec={u['wall_sec']:.1f}")


if __name__ == "__main__":
    main()
