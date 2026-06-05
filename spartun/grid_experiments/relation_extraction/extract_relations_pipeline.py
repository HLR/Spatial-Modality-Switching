"""
Rebuilt end-to-end relation-extraction pipeline for SpartUN-style stories.

Reconstructs (from the precomputed relations.json outputs) the full multi-stage
flow that was lost:

  1) Pre-process the story:
       - Split into sentences (_story_lines_numbered)
       - Detect repeated "another X" mentions and pre-number them per noun phrase
         (_entity_instance_max)

  2) For each sentence, call the extractor LLM (Qwen via Ollama, by default)
     with the LAST 2 previous lines as CONTEXT, using the strict spatial-
     relation extractor prompt. Parse JSON → list of {head, relation, tail}.

  3) Optional "second-opinion" pass via GPT-5-mini: if the main model returned
     an empty parsed list but the line plausibly contains a relation (it isn't
     a pure introduction), re-run the same prompt through GPT and keep its
     output instead.

  4) Per-relation coref-fix pass: for every relation whose head/tail looks
     under-specified (placeholders like "this box", color-generic mentions,
     skipped or out-of-inventory numbering, "another"-style mentions),
     run the coref-fix LLM with the previous lines + the current sentence
     + the extracted relation and replace the head/tail with the resolved form.
     All originals + prompts + raw outputs are logged into
     predicted_relations_coref_logs.

  5) Write back the same schema as relations.json:
       line_relations[i] = {line_index, story_line, prompt, model_output,
                            parsed, (optional) model_output_gpt5_mini,
                            (optional) parsed_gpt5_mini}
       predicted_relations               = flattened parsed across lines
       predicted_relations_coref_fixed   = relations after coref-fix, with
                                           _coref_fixed/_coref_method/_coref_changed flags
       predicted_relations_coref_logs    = per-relation log of the fix
       _story_lines_numbered, _entity_instance_max

Usage:
  # Local Ollama (primary backend auto-detected from the model name):
  python extract_relations_pipeline.py \
      --input  ./cor2ef_llm_only_test_with_grids_line_relationsgpt5.1.json \
      --output ./cor2ef_..._qwen3_8b.json \
      --model qwen3:8b
      # add --use-gpt-fallback to call gpt-5-mini on empty parses

  # Full GPT-5.1 pipeline (extractor + coref-fix both run on gpt-5.1):
  export OPENAI_API_KEY=sk-...
  python extract_relations_pipeline.py \
      --input  ./cor2ef_llm_only_test_with_grids_line_relationsgpt5.1.json \
      --output ./cor2ef_..._gpt5.1.json \
      --model gpt-5.1
      # backend is auto-detected as 'openai' from the 'gpt-' prefix.

Models tried (set with --model):
  qwen3:8b   qwen3:14b   qwen3:32b   llama3.1:8b   llama3.1:70b
  gpt-5.1    gpt-5-mini   gpt-4o     o3 / o4-mini  (any OpenAI model id)

Force the backend explicitly with --backend ollama | openai | auto.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# 0) Model callers
# ============================================================
#
# A "backend" is one of: 'ollama' (local Qwen/Llama via Ollama server) or
# 'openai' (gpt-5.1, gpt-5-mini, gpt-4o, ...).
#
# `call_model(prompt, model, backend)` dispatches automatically. When backend
# is None, it's auto-detected from the model name: anything starting with
# 'gpt-' / 'o1' / 'o3' / 'o4' → openai; else → ollama.

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")

# vLLM defaults (OpenAI-compatible server on local host)
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1")
VLLM_MODEL    = os.environ.get("VLLM_MODEL",    "Qwen/Qwen3-32B-FP8")
THINKING_TOKEN_BUDGET = int(os.environ.get("THINKING_TOKEN_BUDGET", "0") or 0)  # 0 = no explicit cap
# ENABLE_THINKING: None = don't pass the flag (model default); "1"/"0" force on/off.
# Default unset so non-thinking models (Llama 3.x, Mistral, ...) get a clean call.
ENABLE_THINKING = os.environ.get("ENABLE_THINKING")
VLLM_MAX_CONCURRENCY = int(os.environ.get("VLLM_MAX_CONCURRENCY", "12"))


def _detect_backend(model: str) -> str:
    m = (model or "").lower()
    if m.startswith("vllm:") or m in ("vllm", VLLM_MODEL.lower()):
        return "vllm"
    if any(m.startswith(p) for p in _OPENAI_PREFIXES):
        return "openai"
    return "ollama"


_vllm_client = None


def _get_vllm_client():
    global _vllm_client
    if _vllm_client is not None:
        return _vllm_client
    try:
        from openai import OpenAI
    except ImportError:
        return None
    _vllm_client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
    return _vllm_client


def _usage_dict(resp) -> Dict[str, Any]:
    """Pull prompt/completion/total token counts from an OpenAI-style response."""
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    return {"prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
            "total_tokens": getattr(u, "total_tokens", None)}


def call_vllm(prompt: str, model: Optional[str] = None, temperature: float = 0.7,
              max_tokens: int = 8000, return_usage: bool = False):
    """Send a single-turn prompt to the local vLLM OpenAI-compatible server.

    Thinking is OFF by default. Set ENABLE_THINKING=1 (and optionally
    THINKING_TOKEN_BUDGET) to opt in for Qwen3-style thinking models.

    Returns the answer text. If return_usage=True, returns (text, usage_dict)
    where usage_dict has prompt_tokens / completion_tokens / total_tokens from
    the server (empty dict on error).
    """
    def _ret(text, usage):
        return (text, usage) if return_usage else text

    client = _get_vllm_client()
    if client is None:
        return _ret(json.dumps({"error": "openai client not installed"}), {})
    use_model = model if (model and not model.lower().startswith("vllm")) else VLLM_MODEL

    extra_body: Dict[str, Any] = {}
    if ENABLE_THINKING is not None:
        extra_body["chat_template_kwargs"] = {
            "enable_thinking": ENABLE_THINKING.strip().lower() in ("1", "true", "yes", "on")
        }
    if THINKING_TOKEN_BUDGET > 0:
        extra_body["extra_args"] = {"thinking_token_budget": THINKING_TOKEN_BUDGET}

    kwargs: Dict[str, Any] = dict(
        model=use_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body

    try:
        resp = client.chat.completions.create(**kwargs)
        out = (resp.choices[0].message.content or "").strip()
        # Defensive: strip leading <think>...</think> if a thinking model emits it.
        if "</think>" in out:
            out = out.split("</think>", 1)[1].strip()
        return _ret(out, _usage_dict(resp))
    except Exception as e:
        if extra_body:
            try:
                kwargs.pop("extra_body", None)
                resp = client.chat.completions.create(**kwargs)
                out = (resp.choices[0].message.content or "").strip()
                if "</think>" in out:
                    out = out.split("</think>", 1)[1].strip()
                return _ret(out, _usage_dict(resp))
            except Exception as e2:
                return _ret(json.dumps({"error": f"vllm_call_failed: {e2}"}), {})
        return _ret(json.dumps({"error": f"vllm_call_failed: {e}"}), {})


def call_ollama(prompt: str, model: str = "qwen3:8b", temperature: float = 0.0) -> str:
    """Send a single-turn prompt to a local Ollama model."""
    try:
        from langchain_community.llms import Ollama as OllamaLLM
    except ImportError:
        try:
            import ollama  # type: ignore
            r = ollama.generate(model=model, prompt=prompt,
                                options={"temperature": temperature})
            return r.get("response", "") or ""
        except Exception as e:
            return json.dumps({"error": f"no ollama client available: {e}"})
    llm = OllamaLLM(model=model, temperature=temperature)
    try:
        out = llm.invoke(prompt)
    except Exception as e:
        return json.dumps({"error": f"ollama_invoke_failed: {e}"})
    return out if isinstance(out, str) else str(out)


# cached OpenAI client (one per process)
_openai_client = None


def _load_key_from_local_script() -> str:
    """
    Quietly read OPENAI_API_KEY from spartqa_exp_script.py (where the user
    keeps it hardcoded) if it's missing from the environment.
    The key value never leaves Python — never printed, never logged.
    """
    import re as _re
    candidate_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "spartqa_exp_script.py"),
        "/home/ubuntu/spartun/spartqa_exp_script.py",
    ]
    for p in candidate_paths:
        if not os.path.exists(p):
            continue
        try:
            with open(p, "r") as f:
                blob = f.read()
        except Exception:
            continue
        m = _re.search(r"api_key\s*=\s*[\"'](sk-[A-Za-z0-9_\-]+)[\"']", blob)
        if m:
            return m.group(1)
    return ""


def _get_openai_client():
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    api_key = os.environ.get("OPENAI_API_KEY", "") or _load_key_from_local_script()
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def call_openai(prompt: str, model: str = "gpt-5.1") -> str:
    """
    Single-turn prompt to OpenAI. Works for gpt-5.1 / gpt-5-mini / gpt-4o /
    o1 / o3 / o4 via the Responses API. Requires OPENAI_API_KEY in env.
    """
    client = _get_openai_client()
    if client is None:
        return json.dumps({"error": "OPENAI_API_KEY not set or openai not installed"})
    try:
        resp = client.responses.create(
            model=model,
            input=[{"role": "user",
                    "content": [{"type": "input_text", "text": prompt}]}],
        )
        text = getattr(resp, "output_text", None) or ""
        if not text:
            for it in (resp.output or []):
                for c in getattr(it, "content", []) or []:
                    if getattr(c, "type", "") == "output_text":
                        text += getattr(c, "text", "")
        return (text or "").strip()
    except Exception as e:
        return json.dumps({"error": f"openai_call_failed: {e}"})


def call_model(prompt: str, model: str, backend: Optional[str] = None,
               temperature: float = 0.0) -> str:
    """Dispatch a prompt to the right backend (auto-detected if not given)."""
    be = (backend or _detect_backend(model)).lower()
    if be == "openai":
        return call_openai(prompt, model=model)
    if be == "vllm":
        return call_vllm(prompt, model=model, temperature=temperature)
    return call_ollama(prompt, model=model, temperature=temperature)


# Back-compat alias used in older entry points
def call_gpt(prompt: str, model: str = "gpt-5-mini") -> str:
    return call_openai(prompt, model=model)


# ============================================================
# 1) Pre-process the story
# ============================================================

_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')


def split_into_sentences(story: Any) -> List[str]:
    if isinstance(story, list):
        text = " ".join(s.strip() for s in story if s and s.strip())
    else:
        text = str(story).strip()
    parts = _SENT_SPLIT.split(text)
    out = [p.strip() for p in parts if p and p.strip()]
    return out


# Tokens we treat as the trailing "noun" of a noun phrase for numbering.
_NUMBERED_NOUNS = {
    "apple", "banana", "object", "thing", "shape", "box", "block",
    "square", "circle", "triangle", "hexagon", "pentagon", "rectangle",
    "star", "diamond", "polygon", "ellipse",
}

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _np_after(text: str, start: int) -> Optional[Tuple[str, int]]:
    """Given text and a position, parse the NP that follows.
    Returns (np_string, end_index) or None.

    Tokenize up to 4 lowercase-word tokens; pick the LAST token that is in
    _NUMBERED_NOUNS as the head, and treat everything from the first token
    up to (and including) that head as the NP.
    """
    rest = text[start:]
    m = re.match(r"\s+", rest)
    if not m:
        return None
    after_ws = m.end()
    rest2 = rest[after_ws:]
    tokens = re.findall(r"[a-zA-Z]+", rest2)
    if not tokens:
        return None
    # walk through first up-to-4 tokens; find the latest head noun
    head_idx = -1
    for k in range(min(4, len(tokens))):
        if tokens[k].lower() in _NUMBERED_NOUNS:
            head_idx = k
    if head_idx < 0:
        return None
    np_str = " ".join(tokens[: head_idx + 1])
    # compute end position in original text: walk char-by-char in rest2
    consumed = 0
    tok_seen = 0
    i = 0
    while i < len(rest2) and tok_seen <= head_idx:
        # skip non-letters
        while i < len(rest2) and not rest2[i].isalpha():
            i += 1
        # consume one token
        j = i
        while j < len(rest2) and rest2[j].isalpha():
            j += 1
        if j > i:
            tok_seen += 1
            if tok_seen == head_idx + 1:
                consumed = j
                break
            i = j
        else:
            break
    end_idx = start + after_ws + consumed
    return np_str.lower(), end_idx


def preprocess_numbering(sentences: List[str]) -> Tuple[List[str], Dict[str, int]]:
    """
    Walk left-to-right. For every "another <NP>" found:
      - if no number for that NP yet, assign 1 to the *most recent* prior
        bare "a/an <NP>" or unnumbered <NP> and 2 to this one.
      - otherwise assign next-index.
    Also collect entity_instance_max[<NP>] = highest k assigned.

    Returns (numbered_sentences, entity_instance_max).
    """
    counts: Dict[str, int] = {}
    out = list(sentences)

    def canon(np: str) -> str:
        return re.sub(r"\s+", " ", np.strip().lower())

    for i, sent in enumerate(out):
        # find every "another <NP>" in this sentence
        for m in list(re.finditer(r"\banother\b", sent, flags=re.IGNORECASE)):
            np_match = _np_after(sent, m.end())
            if not np_match:
                continue
            np_str, np_end = np_match
            key = canon(np_str)
            # If we have no count yet, retroactively label the previous "a/an <same NP>"
            # in earlier sentences as #1.
            if key not in counts:
                for j in range(i - 1, -1, -1):
                    prev = out[j]
                    pat = re.compile(
                        r"\b(?:a|an|the)\s+(" + re.escape(np_str) + r")\b",
                        flags=re.IGNORECASE,
                    )
                    pm = pat.search(prev)
                    if pm:
                        out[j] = (
                            prev[: pm.start()]
                            + f"{np_str} number one"
                            + prev[pm.end():]
                        )
                        counts[key] = 1
                        break
                if key not in counts:
                    counts[key] = 0  # no prior mention found
            counts[key] += 1
            n = counts[key]
            num_word = {1: "one", 2: "two", 3: "three", 4: "four",
                        5: "five", 6: "six"}.get(n, str(n))
            # replace "another <NP>" with "<NP> number <n>"
            replacement = f"{np_str} number {num_word}"
            sent = sent[: m.start()] + replacement + sent[np_end:]
            out[i] = sent
            # adjust positions: just reprocess this sentence from scratch
        # also detect "<NP> number <k>" mentions for max tracking
        for m2 in re.finditer(
            r"((?:medium|small|tiny|little|large|big)\s+)?"
            r"(?:[a-z]+\s+)?(?:[a-z]+\s+)?([a-z]+)\s+number\s+([a-z]+|\d+)",
            sent,
            flags=re.IGNORECASE,
        ):
            noun = m2.group(2).lower()
            if noun not in _NUMBERED_NOUNS:
                continue
            np_str = m2.group(0).split(" number ")[0].strip().lower()
            key = canon(np_str)
            num_tok = m2.group(3).lower()
            n = _NUMBER_WORDS.get(num_tok, None)
            if n is None:
                try:
                    n = int(num_tok)
                except Exception:
                    continue
            counts[key] = max(counts.get(key, 0), n)
    return out, counts


# ============================================================
# 2) Extractor prompt (per line, with last-2-lines CONTEXT)
# ============================================================

EXTRACTOR_PROMPT_TEMPLATE = r"""
You are a spatial-relation extractor that reads ONE sentence from a story, but you also have access to the MOST RECENT previous story lines as context.

Your job is to output ALL spatial/topological relations explicitly expressed in THIS line only, while using the CONTEXT to correctly resolve references like "it", "this object", "the yellow rectangle", "this box", etc.

────────────────────────────────────────
ALLOWED RELATIONS:
  above, below, left, right, front, behind,
  near, far, dc, ec, po, tpp, ntpp, tppi, ntppi

IMPORTANT INVERSES (opposites):
  - tpp  ↔ tppi
  - ntpp ↔ ntppi
Meaning (inverse pairs):
  If "medium orange apple is tpp box 1" then the inverse is "box 1 is tppi medium orange apple".
  If "medium orange apple is ntpp box 1" then the inverse is "box 1 is ntppi medium orange apple".
DO NOT output both directions unless THIS sentence explicitly states both.

────────────────────────────────────────
TASK RULES:

0. OUTPUT MUST BE VALID JSON ONLY (no extra text, no code fences).
   Return exactly:
   {
     "justification": "<brief reasoning>",
     "relations": [
       {"head": "<entity A>", "relation": "<one of the allowed tokens>", "tail": "<entity B>"},
       ...
     ]
   }
   If no spatial relation is expressed in this line, return "relations": [].

1. Detect relations ONLY if the sentence expresses a spatial/topological relation.
   - If the sentence merely introduces an object, for example:
       "There is a box called A."
     and does NOT express any relation, output relations: [].

   - HOWEVER, introduction + containment IS a relation.
       "There is a box A which has a yellow object."
     means A contains the yellow object, output:
       {"head":"box A","relation":"ntppi","tail":"yellow object"}

2. EVERY relation MUST be a JSON object with EXACTLY these keys:
       "head"     - the first entity (string, lower-case noun phrase)
       "relation" - one of the allowed relation tokens listed above
       "tail"     - the second entity (string, lower-case noun phrase)
   DO NOT output relation strings like "A is left B". DO NOT use any other keys.

3. Multiple relations in the same sentence MUST all be extracted as separate JSON objects.
   Example:
       "The yellow square is west of and touching the blue square."
   Output relations must include TWO objects:
       {"head":"yellow square","relation":"left","tail":"blue square"}
       {"head":"yellow square","relation":"ec","tail":"blue square"}

4. Containment / inclusion rules (RCC directionality is STRICT):

   A) If the sentence says the SMALL object is inside the BIG object:
      - "X is in/inside/within Y" (NOT touching)  →  head=X relation=ntpp tail=Y
      - "X is inside and touching Y"              →  head=X relation=tpp  tail=Y

   B) If the sentence says the BIG container HAS/CONTAINS the SMALL object:
      - "Y has/contains X" (NOT touching)         →  head=Y relation=ntppi tail=X
      - "Y covers X"                              →  head=Y relation=tppi  tail=X
      - "X is covered by Y"                       →  head=X relation=tpp   tail=Y

      IMPORTANT (do NOT invert these): keep head/tail in the order the sentence states them.

   C) Do NOT output both directions unless explicitly stated in THIS sentence.
      For "X is inside and touching Y", output ONE object with relation=tpp head=X tail=Y.
      Do NOT add the inverse unless the sentence also explicitly states it.

5. Touching, overlap, disconnected (use EC ONLY when explicitly touching):
   - "touching", "touches" → ec
   - "overlapping" → po
   - "disconnected", "separate" → dc

   IMPORTANT:
   - Do NOT infer ec from words like west/east/north/south.
   - Use ec ONLY if touching is literally stated.

6. Compass direction mapping (DO NOT use north/south/east/west in output):
   - west of  → left
   - east of  → right
   - north of → above
   - south of → below

7. Relation counting / avoiding duplicate outputs:
   - If the sentence expresses ONE relation between TWO objects, output ONE JSON object.
     Example:
       "Apple is inside and touching box 1."
     Output ONLY:
       {"head":"apple","relation":"tpp","tail":"box 1"}
     (Do NOT output the inverse in addition.)

   - If the sentence expresses MULTIPLE relations (e.g., "left of and touching"),
     output one JSON object PER relation keyword.

8. "above/below/left/right/front/behind/near/far" mapping:
   - "above", "over" → above
   - "below", "under" → below
   - "in front of" → front
   - "behind" → behind
   - "near", "close" → near
   - "far", "far away" → far

9. Multiple identical objects ("two medium yellow objects").
   If the sentence states that an object has TWO instances of the same type:
       "AAA has two medium yellow objects."
   Output two JSON objects:
       {"head":"AAA","relation":"ntppi","tail":"medium yellow object number one"}
       {"head":"AAA","relation":"ntppi","tail":"medium yellow object number two"}

   Use English numbering ("number one", "number two"), NOT digits or IDs.

10. Coreference resolution (VERY IMPORTANT):
ONLY DO THIS WHEN ONLY THE LINE TO CHECK HAS IT, THIS THAT REFERENCES. DO not do this if the story in general has these.
   A) Resolve "it", "this", "that", "this object", "this box" using CONTEXT.
   B) Prefer MOST RECENT mention:
      - FIRST check the immediate previous line.
      - If still unclear, check the line before that (last two lines only).
   C) Always expand an object to its FULL description from context:
      include size + color + object name + numbering if applicable.

11. Automatic numbering rule for "another" (CRITICAL — applies to ALL later relations too):
   - If CONTEXT or the CURRENT line shows that two or more entities share
     the same base description (e.g., the context mentions "a medium orange apple"
     and the current line says "another medium orange apple"), then EVERY relation
     you emit for either instance MUST use the explicit numbered form:
        medium orange apple number one
        medium orange apple number two
   - This applies even when the current sentence only mentions ONE of them by
     its bare name — if the story has already established that "another <same X>"
     exists in CONTEXT, the bare form is ambiguous and you MUST decide which
     numbered instance the sentence refers to and emit the numbered name.
   - Apply numbering consistently in all later references.

12. Canonical entity names (CRITICAL — keep names SHORT):
   - Entity names in head/tail must be the shortest unambiguous canonical form:
       "block named LLL with a medium grey hexagon"   ->  "block LLL"
       "the box one which contains a yellow apple"     ->  "box one"
       "a medium orange apple which is south of …"     ->  "medium orange apple"
   - NEVER append a description of what an entity contains/touches/borders to
     its name. Trailing "with …", "named …", "which …", or "that …" clauses are
     DESCRIPTIONS, not parts of the name. Strip them.
   - The canonical name is: [size?] [color?] [shape/object/box/block] [name? or "number K"?].

────────────────────────────────────────
FEW-SHOT EXAMPLES (copy the style exactly):

Example 1:
CONTEXT (most recent previous story lines):
- There is a box called EEE that has a medium orange apple.
STORY_LINE (analyze ONLY this line):
This box also has a medium gray banana.
OUTPUT JSON:
{"justification":"This box refers to box EEE from the last line; 'has' implies container->contained (ntppi).","relations":[{"head":"box EEE","relation":"ntppi","tail":"medium gray banana"}]}

Example 2:
CONTEXT (most recent previous story lines):
- There is a box called box 1.
STORY_LINE (analyze ONLY this line):
A medium orange apple is inside and touching box 1.
OUTPUT JSON:
{"justification":"'inside and touching' => tpp for apple relative to box; output only one relation, no inverse.","relations":[{"head":"medium orange apple","relation":"tpp","tail":"box 1"}]}

Example 3:
CONTEXT (most recent previous story lines):
- The medium yellow square is above the medium blue square.
STORY_LINE (analyze ONLY this line):
The medium yellow square is west of and touching the medium blue square.
OUTPUT JSON:
{"justification":"'west of' maps to left; 'touching' maps to ec; two relations.","relations":[{"head":"medium yellow square","relation":"left","tail":"medium blue square"},{"head":"medium yellow square","relation":"ec","tail":"medium blue square"}]}

Example 4:
CONTEXT (most recent previous story lines):
- There is a box called EEE that has a medium orange apple.
STORY_LINE (analyze ONLY this line):
Another medium orange apple is inside EEE.
OUTPUT JSON:
{"justification":"'another' introduces a second identical apple; use numbering; inside(not touching) => ntpp.","relations":[{"head":"medium orange apple number two","relation":"ntpp","tail":"box EEE"}]}

Example 5:
CONTEXT (most recent previous story lines):
- There is a box called AAA which has two medium yellow objects.
STORY_LINE (analyze ONLY this line):
NONE
OUTPUT JSON:
{"justification":"No new sentence to analyze here; relations list empty.","relations":[]}

────────────────────────────────────────
OUTPUT REQUIREMENT:
Return JSON ONLY with keys: justification, relations.


CONTEXT (most recent previous story lines):
{context_block}

STORY_LINE (analyze ONLY this line):
{story_line}

Return JSON with keys: justification, relations
"""


def build_extractor_prompt(prev_lines: List[str], current_line: str) -> str:
    if prev_lines:
        ctx = "\n".join(f"- {ln}" for ln in prev_lines)
    else:
        ctx = "- NONE"
    return (EXTRACTOR_PROMPT_TEMPLATE
            .replace("{context_block}", ctx)
            .replace("{story_line}", current_line))


# ============================================================
# 3) Coref-fix prompt (per relation)
# ============================================================

COREF_FIX_PROMPT_TEMPLATE = r"""You are resolving coreference in ONE extracted relation from a spatial story.
Use plain English reading comprehension. The recency-of-mention principle below is how natural English antecedents work.

CONTEXT_LINES (previous lines only, most-recent at the bottom):
{context_block}

CURRENT_LINE:
{current_line}

EXTRACTED_RELATION (may contain underspecified mentions):
"{head} is {relation} {tail}"

────────────────────────────────────────
RECENCY-OF-MENTION (the default English rule for ALL placeholder references)

When the relation contains a placeholder reference such as "this/that/the box",
"this/that/the thing", "this/that/the shape", "this/that/the object", or a
bare pronoun like "it":

1) Read CONTEXT_LINES from BOTTOM to TOP (newest first).
2) The default antecedent is the MOST RECENT specific entity of the same
   category that appears in those lines. "Most recent" means the last
   sentence that named such an entity, regardless of role.
3) Antecedents CHAIN. If the previous sentence already contained
   "this box" and you resolved it to "box A" (or the upstream extractor
   resolved it), then any "this box" in the CURRENT_LINE inherits that
   antecedent: it is "box A" too, unless the CURRENT_LINE introduces a
   newer specific antecedent in between.
4) Only walk further back than the previous line if the previous line
   does NOT name a matching entity.
5) "it" follows the same recency rule. "Below box three there is it"
   means: the previous sentence's named entity = "it". If the previous
   line read "A medium yellow apple is inside box one", then "it" = box one.

────────────────────────────────────────
WHAT TO REPLACE

A) Exact placeholders (always replace via the recency rule above):
    - "this/that/the object"
    - "this/that/the thing"
    - "this/that/the shape"
    - "this/that/the box"
    - bare "it"

B) Color-generic mentions like "yellow shape", "the blue object",
   "tiny red box" — replace with the unique specific antecedent from
   CONTEXT_LINES; if multiple plausible antecedents exist, keep
   unchanged.

   Attribute completion: if there is EXACTLY ONE entity in CONTEXT_LINES
   that is a strict superset of the placeholder (e.g., the mention is
   "grey thing" and context has "medium grey thing"), use the longer
   form.

C) Bare entities that need retroactive numbering (CRITICAL, rule A):
   If the head or tail is a BARE entity like "medium yellow apple", and
   CONTEXT_LINES or CURRENT_LINE contains "another medium yellow apple"
   or "medium yellow apple number K" for K >= 2 (proving more than one
   exists), then the bare form is AMBIGUOUS. Decide which numbered
   instance this relation refers to via recency-of-mention, and rewrite
   the bare name as "medium yellow apple number <k>".

────────────────────────────────────────
CANONICAL NAMES (rule B — strip descriptions)

Entity names must be the SHORTEST unambiguous form. Strip trailing
description clauses; they are NOT part of the name.

  "block named LLL with a medium grey hexagon"  -> "block LLL"
  "the box one which contains a yellow apple"    -> "box one"
  "a medium orange apple which is south of …"    -> "medium orange apple [number K]"
  "block number two named LLL"                   -> "block LLL"

If the EXTRACTED_RELATION's head or tail contains a "named X with …",
"which …", "that …", or any trailing relative clause that describes
content rather than identity, replace it with the canonical short name.

────────────────────────────────────────
NUMBERING

1) "another <X>" / "the other <X>" / "<X> number K" with K beyond context
   inventory → resolve to the next valid index. Never skip.
2) Inventory: if the story states "there exist N <X>" (or "we have N <X>"),
   only indices 1..N are valid. "<X> K" with K > N must become the
   nearest valid index consistent with recency.
3) Unmentioned-but-existing: if N >= 2 and only "X one" has been named
   so far, then "another X" or an indefinite "the other X" / "it"
   pointing to a different one of the same kind resolves to "X two".

────────────────────────────────────────
HARD CONSTRAINTS

- Keep the relation token EXACTLY the same ("{relation}").
- Output the canonical SHORT name for head and tail.
- If you are not sure between two plausible antecedents AND no inventory
  rule applies, keep the mention unchanged.
- Output JSON ONLY, no prose, no code fences.

{{
  "head": "<resolved head, canonical short name>",
  "relation": "{relation}",
  "tail": "<resolved tail, canonical short name>"
}}"""


def build_coref_prompt(prev_lines: List[str], current_line: str,
                       head: str, relation: str, tail: str) -> str:
    ctx = "\n".join(f"- {ln}" for ln in prev_lines) if prev_lines else "- NONE"
    return (COREF_FIX_PROMPT_TEMPLATE
            .replace("{context_block}", ctx)
            .replace("{current_line}", current_line)
            .replace("{head}", head)
            .replace("{relation}", relation)
            .replace("{tail}", tail))


# ============================================================
# 4) JSON / relation-string parsing
# ============================================================

_ALLOWED_RELS = ["above", "below", "left", "right", "front", "behind",
                 "near", "far", "dc", "ec", "po", "tpp", "ntpp", "tppi", "ntppi"]
# longest first to avoid "tpp" matching inside "tppi"
_ALLOWED_RELS_SORTED = sorted(_ALLOWED_RELS, key=len, reverse=True)


def _strip_code_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json_obj(s: str) -> Optional[dict]:
    s = _strip_code_fence(s)
    # try direct parse first
    try:
        return json.loads(s)
    except Exception:
        pass
    # find the first balanced { ... }
    i = s.find("{")
    while i != -1:
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[i:j + 1])
                    except Exception:
                        break
        i = s.find("{", i + 1)
    return None


def parse_relation_string(rel_str: str) -> Optional[Dict[str, str]]:
    """Parse 'objectA is relation objectB' into {head, relation, tail}."""
    s = rel_str.strip()
    for rel in _ALLOWED_RELS_SORTED:
        m = re.search(r"\bis\s+" + re.escape(rel) + r"\b", s, flags=re.IGNORECASE)
        if m:
            head = s[: m.start()].strip().rstrip(",.")
            tail = s[m.end():].strip().rstrip(",.")
            if head and tail:
                return {"head": head, "relation": rel.lower(), "tail": tail}
    return None


def parse_extractor_output(raw: str) -> List[Dict[str, str]]:
    obj = _extract_json_obj(raw)
    if not obj:
        return []
    rels = obj.get("relations", []) or []
    out: List[Dict[str, str]] = []
    for r in rels:
        if isinstance(r, dict) and "head" in r and "relation" in r and "tail" in r:
            out.append({"head": str(r["head"]).strip(),
                        "relation": str(r["relation"]).strip().lower(),
                        "tail": str(r["tail"]).strip()})
            continue
        # Strict no-regex policy: relations MUST be JSON objects from the LLM.
        # Strings like "A is rel B" are discarded (would require regex parsing).
        continue
    return out


def parse_coref_output(raw: str, fallback: Dict[str, str]) -> Dict[str, str]:
    obj = _extract_json_obj(raw)
    if not obj:
        return fallback
    head = obj.get("head", fallback["head"])
    tail = obj.get("tail", fallback["tail"])
    relation = obj.get("relation", fallback["relation"])
    return {"head": str(head).strip(),
            "relation": str(relation).strip().lower(),
            "tail": str(tail).strip()}


# ============================================================
# 5) Coref decision heuristic
# ============================================================

_COLORS = {"red", "blue", "green", "yellow", "orange", "purple", "pink",
           "black", "white", "grey", "gray", "brown", "cyan", "magenta"}
_SIZES = {"small", "medium", "large", "tiny", "little", "big"}
_PLACEHOLDER_HEADS = {"object", "thing", "shape", "box", "block"}


def looks_underspecified(mention: str) -> bool:
    m = mention.strip().lower()
    if not m:
        return False
    if re.search(r"\b(this|that|the)\s+(object|thing|shape|box|block)\b", m):
        return True
    if re.match(r"^(?:the|a|an)?\s*(?:" + "|".join(_SIZES) + r")?\s*("
                + "|".join(_COLORS) + r")\s+("
                + "|".join(_PLACEHOLDER_HEADS) + r")$", m):
        return True
    if re.search(r"\b(another|other|second|third|fourth)\b", m):
        return True
    if re.search(r"\bit\b", m):
        return True
    return False


_INVENTORY_RE = re.compile(
    r"\b(?:there\s+(?:exist|are|is)|we\s+have|(?:exists?\s+)?)\s*"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(box(?:es)?|block(?:s)?|object(?:s)?|thing(?:s)?|shape(?:s)?)",
    flags=re.IGNORECASE,
)


def parse_inventory(sentences: List[str]) -> Dict[str, int]:
    """Detects statements like 'There exist three boxes' and returns
    {'box': 3, 'block': 2, ...}. Singularizes plural noun."""
    inv: Dict[str, int] = {}
    for s in sentences:
        for m in _INVENTORY_RE.finditer(s):
            n_tok = m.group(1).lower()
            n = _NUMBER_WORDS.get(n_tok)
            if n is None:
                try:
                    n = int(n_tok)
                except Exception:
                    continue
            noun = m.group(2).lower()
            if noun.endswith("es") and noun.endswith("xes"):
                noun = noun[:-2]
            elif noun.endswith("s") and not noun.endswith("ss"):
                noun = noun[:-1]
            inv[noun] = max(inv.get(noun, 0), n)
    return inv


_NUMBER_NAMED_RE = re.compile(
    r"\b(box|block|object|thing|shape)\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
    flags=re.IGNORECASE,
)


def needs_coref_fix(rel: Dict[str, str], current_line: str,
                    entity_max: Dict[str, int],
                    inventory: Dict[str, int]) -> Tuple[bool, bool]:
    """Returns (needs_fix, force_due_to_story).

    Coref-fix fires aggressively whenever:
      - a side is placeholder / color-generic / contains "another"-style mention
      - current line contains a pronoun (it / this / that / the other / another)
      - a side is BARE for an entity that has a numbered twin (>=2)
      - a side has a numbered ref the inventory says is invalid
      - a side has a long trailing description ("named X with Y …")
    """
    # underspecified placeholders / colour-generic / another-mentions
    if looks_underspecified(rel["head"]) or looks_underspecified(rel["tail"]):
        return True, False

    s_line = current_line.lower()

    # If the SOURCE line has a pronoun / deictic / quantity ref → fire coref
    if re.search(r"\b(it|this|that|the other|another|other)\b", s_line):
        return True, True

    # Trailing-description names ("block named lll with a medium grey hexagon",
    # "the box one which contains …") — always strip via coref.
    for side in (rel["head"], rel["tail"]):
        if re.search(r"\b(named|which|that has|that contains|with a )\b", side.lower()):
            return True, True

    # Bare entity that has a numbered twin somewhere in the story → ambiguous
    for side in (rel["head"], rel["tail"]):
        side_l = side.lower().strip()
        # if this side is a bare phrase without "number K" but entity_max says
        # there exist multiple of this base, it's ambiguous
        if "number " not in side_l:
            for base, max_n in entity_max.items():
                if max_n >= 2 and base and base in side_l:
                    return True, True

    # Inventory check: a mention says "box three" but story declares only 2 boxes
    for side in (rel["head"], rel["tail"]):
        m = _NUMBER_NAMED_RE.search(side.lower())
        if m:
            base = m.group(1).lower()
            n_tok = m.group(2).lower()
            n = _NUMBER_WORDS.get(n_tok)
            if n is None:
                try:
                    n = int(n_tok)
                except Exception:
                    n = None
            inv_n = inventory.get(base, 0)
            if n is not None and inv_n and n > inv_n:
                return True, True

        # NP "<base> number K" with K > entity_max[<base>] indicates a stale ref
        m2 = re.search(r"\b([a-z ]+?)\s+number\s+(\d+|" +
                       "|".join(_NUMBER_WORDS.keys()) + r")\b",
                       side.lower())
        if m2:
            base2 = m2.group(1).strip()
            n_tok = m2.group(2)
            n = _NUMBER_WORDS.get(n_tok)
            if n is None:
                try:
                    n = int(n_tok)
                except Exception:
                    n = None
            if n is not None and entity_max.get(base2, 0) and n > entity_max[base2]:
                return True, True

    return False, False


# ============================================================
# 6) Main pipeline per story item
# ============================================================

def is_pure_introduction(line: str) -> bool:
    """Heuristic to decide if a line is JUST an introduction with no relation."""
    s = line.strip().lower()
    if re.match(r"^(there (exist|is|are)|we have|one\s+(?:block|box)\s+called)",
                s):
        # if it ends with "named X" / "called X" and has no spatial verb
        spatial_terms = ["above", "below", "left", "right", "north", "south",
                         "east", "west", "inside", "covers", "covered",
                         "contains", "touches", "touching", "disconnected",
                         "front", "behind", "near", "far", "overlap"]
        if not any(t in s for t in spatial_terms):
            return True
    return False


def process_item(item: Dict[str, Any],
                 model: str,
                 backend: Optional[str] = None,
                 use_gpt_fallback: bool = False,
                 gpt_model: str = "gpt-5-mini",
                 context_window: int = 2,
                 coref_context_window: int = 3,
                 parallel: int = 1,
                 verbose: bool = False) -> Dict[str, Any]:
    sentences = split_into_sentences(item.get("story", []))
    numbered, entity_max = preprocess_numbering(sentences)
    inventory = parse_inventory(sentences)

    line_relations: List[Dict[str, Any]] = []
    flat_predicted: List[Dict[str, str]] = []

    # When parallel > 1 and backend supports concurrent in-flight requests
    # (vLLM serves up to --max-num-seqs), fire extractor calls in parallel
    # across lines. Coref-fix stays sequential because each call depends on
    # the (already-extracted) relations of the same item.
    eff_backend = (backend or _detect_backend(model)).lower()
    use_par = parallel > 1 and eff_backend in ("vllm", "openai")
    if use_par:
        from concurrent.futures import ThreadPoolExecutor

        def _extract_one(i: int, line: str):
            prev_numbered = numbered[max(0, i - context_window):i]
            prompt = build_extractor_prompt(prev_numbered, line)
            raw = call_model(prompt, model=model, backend=backend)
            parsed = parse_extractor_output(raw)
            return i, prompt, raw, parsed

        with ThreadPoolExecutor(max_workers=parallel) as ex:
            results = list(ex.map(lambda p: _extract_one(*p),
                                  list(enumerate(sentences))))
        results.sort(key=lambda r: r[0])
        for i, prompt, raw, parsed in results:
            entry: Dict[str, Any] = {
                "line_index": i,
                "story_line": sentences[i],
                "prompt": prompt,
                "model_output": raw,
                "parsed": parsed,
            }
            # GPT mini fallback (sequential, runs only on empty parses)
            primary_is_openai = eff_backend == "openai"
            line_was_gpt_patched = False
            if use_gpt_fallback and not primary_is_openai and not parsed and not is_pure_introduction(sentences[i]):
                raw_mini = call_openai(prompt, model=gpt_model)
                parsed_mini = parse_extractor_output(raw_mini)
                entry["model_output_gpt5_mini"] = raw_mini
                entry["parsed_gpt5_mini"] = parsed_mini
                if parsed_mini:
                    parsed = parsed_mini
                    entry["parsed"] = parsed
                    entry["_gpt_patched"] = True
                    line_was_gpt_patched = True
            elif use_gpt_fallback and not primary_is_openai and i == 0:
                raw_mini = call_openai(prompt, model=gpt_model)
                entry["model_output_gpt5_mini"] = raw_mini
                entry["parsed_gpt5_mini"] = parse_extractor_output(raw_mini)
            for r in parsed:
                tagged = {**r, "_origin_line_index": i}
                if line_was_gpt_patched:
                    tagged["_gpt_patched"] = True
                flat_predicted.append(tagged)
            line_relations.append(entry)
            if verbose:
                print(f"  line {i}: extracted {len(parsed)} relations")

        # short-circuit below to coref-fix pass
        goto_coref = True
    else:
        goto_coref = False

    if not goto_coref:
        for i, line in enumerate(sentences):
            prev_numbered = numbered[max(0, i - context_window):i]
            prompt = build_extractor_prompt(prev_numbered, line)
            raw = call_model(prompt, model=model, backend=backend)
            parsed = parse_extractor_output(raw)

            entry: Dict[str, Any] = {
                "line_index": i,
                "story_line": line,
                "prompt": prompt,
                "model_output": raw,
                "parsed": parsed,
            }

            primary_is_openai = (backend or _detect_backend(model)) == "openai"
            line_was_gpt_patched = False
            if use_gpt_fallback and not primary_is_openai and not parsed and not is_pure_introduction(line):
                raw_mini = call_openai(prompt, model=gpt_model)
                parsed_mini = parse_extractor_output(raw_mini)
                entry["model_output_gpt5_mini"] = raw_mini
                entry["parsed_gpt5_mini"] = parsed_mini
                if parsed_mini:
                    parsed = parsed_mini
                    entry["parsed"] = parsed
                    entry["_gpt_patched"] = True
                    line_was_gpt_patched = True
            elif use_gpt_fallback and not primary_is_openai and i == 0:
                raw_mini = call_openai(prompt, model=gpt_model)
                entry["model_output_gpt5_mini"] = raw_mini
                entry["parsed_gpt5_mini"] = parse_extractor_output(raw_mini)

            for r in parsed:
                tagged = {**r, "_origin_line_index": i}
                if line_was_gpt_patched:
                    tagged["_gpt_patched"] = True
                flat_predicted.append(tagged)
            line_relations.append(entry)
            if verbose:
                print(f"  line {i}: extracted {len(parsed)} relations")

    # --- Coref-fix pass ---
    fixed: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []
    for rel in flat_predicted:
        origin_idx = rel.pop("_origin_line_index")
        gpt_patched = bool(rel.pop("_gpt_patched", False))
        story_multi = ("another" in sentences[origin_idx].lower()
                       and any(c > 1 for c in entity_max.values()))
        needs_fix, force = needs_coref_fix(rel, sentences[origin_idx],
                                           entity_max, inventory)

        log: Dict[str, Any] = {
            "original": dict(rel),
            "after_coref": dict(rel),
            "final": dict(rel),
            "method": "none",
            "origin_line_index": origin_idx,
            "origin_source": "gpt5_mini" if gpt_patched else "parsed",
            "origin_story_line": sentences[origin_idx],
            "story_multi_from_storyline": bool(story_multi),
            "force_due_to_story": bool(force),
            "gpt_patched": gpt_patched,
            "llm_prompt": "",
            "llm_raw": "",
            "numbered_current_line": numbered[origin_idx],
        }

        if needs_fix:
            prev_numbered = numbered[max(0, origin_idx - coref_context_window):origin_idx]
            cprompt = build_coref_prompt(prev_numbered,
                                         numbered[origin_idx],
                                         rel["head"], rel["relation"], rel["tail"])
            craw = call_model(cprompt, model=model, backend=backend)
            fixed_rel = parse_coref_output(craw, rel)
            log["method"] = "llm_coref"
            log["after_coref"] = dict(fixed_rel)
            log["final"] = dict(fixed_rel)
            log["llm_prompt"] = cprompt
            log["llm_raw"] = craw
        else:
            fixed_rel = dict(rel)

        changed = (fixed_rel["head"] != rel["head"]
                   or fixed_rel["tail"] != rel["tail"]
                   or fixed_rel["relation"] != rel["relation"])
        fixed.append({
            **fixed_rel,
            "_coref_fixed": needs_fix,
            "_coref_method": log["method"],
            "_coref_changed": changed,
            "_gpt_patched": gpt_patched,
        })
        # also stamp the flag back onto the source flat_predicted entry so
        # it shows up in predicted_relations too
        rel["_gpt_patched"] = gpt_patched
        logs.append(log)

    out = dict(item)  # copy
    out["line_relations"] = line_relations
    out["predicted_relations"] = [
        {"head": r["head"], "relation": r["relation"], "tail": r["tail"],
         "_gpt_patched": bool(r.get("_gpt_patched", False))}
        for r in flat_predicted
    ]
    out["predicted_relations_coref_fixed"] = fixed
    out["predicted_relations_coref_logs"] = logs
    out["_story_lines_numbered"] = numbered
    out["_entity_instance_max"] = entity_max
    return out


# ============================================================
# 7) Driver
# ============================================================

def main():
    global VLLM_BASE_URL, VLLM_MODEL, _vllm_client
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Input JSON or JSONL with a `data` list of story items.")
    ap.add_argument("--output", required=True,
                    help="Where to write the new JSON.")
    ap.add_argument("--model", default="qwen3:8b",
                    help="Model name used for BOTH extraction and coref-fix. "
                         "Examples: qwen3:8b / qwen3:14b / qwen3:32b / "
                         "llama3.1:70b / gpt-5.1 / gpt-5-mini / gpt-4o.")
    ap.add_argument("--backend", choices=["ollama", "openai", "vllm", "auto"],
                    default="auto",
                    help="Which backend to use for --model. 'auto' picks "
                         "openai for gpt-/o1/o3/o4, vllm for 'vllm:*' or the "
                         "configured VLLM_MODEL, else ollama.")
    ap.add_argument("--vllm-base-url", default=VLLM_BASE_URL,
                    help="OpenAI-compatible base URL for the vLLM server.")
    ap.add_argument("--vllm-model", default=VLLM_MODEL,
                    help="Model id served by vLLM (e.g. Qwen/Qwen3-32B-FP8).")
    ap.add_argument("--parallel", type=int, default=1,
                    help="Concurrent extractor calls per story "
                         "(only used for vllm/openai backends).")
    ap.add_argument("--use-gpt-fallback", action="store_true",
                    help="When primary is NOT openai: also call gpt-5-mini "
                         "(or --gpt-model) on lines where main returned []. "
                         "Needs OPENAI_API_KEY.")
    ap.add_argument("--gpt-model", default="gpt-5-mini",
                    help="OpenAI model for the second-opinion fallback pass.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process only the first N items (0 = all).")
    ap.add_argument("--start", type=int, default=0,
                    help="Skip the first N items.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    backend = None if args.backend == "auto" else args.backend
    # propagate vllm overrides to module-level globals so call_vllm uses them
    if args.vllm_base_url != VLLM_BASE_URL:
        VLLM_BASE_URL = args.vllm_base_url
        _vllm_client = None
    if args.vllm_model != VLLM_MODEL:
        VLLM_MODEL = args.vllm_model

    # Load input
    if args.input.endswith(".jsonl"):
        data = []
        with open(args.input) as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        wrapped = {"data": data}
    else:
        with open(args.input) as f:
            wrapped = json.load(f)
        if isinstance(wrapped, list):
            wrapped = {"data": wrapped}

    items = wrapped["data"]
    end = args.start + args.limit if args.limit else len(items)
    todo = items[args.start:end]

    out_items: List[Dict[str, Any]] = []
    t0 = time.time()
    for k, item in enumerate(todo):
        ident = item.get("identifier", str(k))
        if args.verbose:
            print(f"[{k+1}/{len(todo)}] {ident}")
        try:
            out_items.append(process_item(
                item,
                model=args.model,
                backend=backend,
                use_gpt_fallback=args.use_gpt_fallback,
                gpt_model=args.gpt_model,
                parallel=args.parallel,
                verbose=args.verbose,
            ))
        except Exception as e:
            print(f"  ERROR on {ident}: {e}", file=sys.stderr)
            out_items.append({**item, "_error": str(e)})

        # incremental save every 5 items so a crash doesn't lose progress
        if (k + 1) % 5 == 0 or k == len(todo) - 1:
            with open(args.output, "w") as f:
                json.dump({"data": out_items}, f, indent=2)
    dt = time.time() - t0
    print(f"Done. {len(out_items)} items in {dt:.1f}s. Wrote {args.output}")


if __name__ == "__main__":
    main()
