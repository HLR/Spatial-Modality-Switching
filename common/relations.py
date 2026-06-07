"""
The StepGame relation vocabulary and the parsing helpers built on it. normalize_relation()
canonicalises a relation label, extract_json_object() pulls the first JSON object out of a
model reply, and extract_answer() and compute_correct() turn a reply into a scored answer.
find_entities(), split_sentences() and stability_maxfreq() are small text utilities.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

REL_OPTIONS_NO_DK: List[str] = [
    "left", "right", "above", "below",
    "upper-left", "upper-right", "lower-left", "lower-right",
    "overlap",
]
REL_OPTIONS_WITH_DK: List[str] = REL_OPTIONS_NO_DK + ["dont know"]

INVERSE_REL: Dict[str, str] = {
    "left": "right", "right": "left",
    "above": "below", "below": "above",
    "upper-left": "lower-right", "lower-right": "upper-left",
    "upper-right": "lower-left", "lower-left": "upper-right",
    "overlap": "overlap",
    "dont know": "dont know",
}
DIAGONAL_SET = {"upper-left", "upper-right", "lower-left", "lower-right"}


def normalize_relation(rel: str) -> str:
    """Canonicalise a relation label (lowercase, hyphenated diagonals, dk)."""
    rel = (rel or "").strip().lower()
    rel = rel.replace("_", " ").replace("-", " ")
    rel = re.sub(r"\s+", " ", rel).strip()
    if rel in {"dontknow", "don't know", "dont-know", "don't-know"}:
        rel = "dont know"
    rel = rel.replace("upper left", "upper-left").replace("upper right", "upper-right")
    rel = rel.replace("lower left", "lower-left").replace("lower right", "lower-right")
    return rel


def extract_json_object(raw: str) -> Dict[str, Any]:
    """Best-effort extraction of the first JSON object from a model response."""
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
        block2 = re.sub(r",\s*([\]}])", r"\1", block)  # strip trailing commas
        try:
            return json.loads(block2)
        except Exception:
            return {"_parse_error": True, "_raw": raw, "_json_block": block}


def split_sentences(story: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", (story or "").strip())
    return [p.strip() for p in parts if p.strip()]


def find_entities(text: str) -> List[str]:
    """Single capital-letter entities (StepGame agents A..Z)."""
    return sorted(set(re.findall(r"\b[A-Z]\b", text or "")))


def extract_answer(raw_or_dict: Any) -> str:
    """Pull a normalised relation out of a dict or a raw JSON string."""
    if isinstance(raw_or_dict, dict):
        for k in ("selected_option", "answer"):
            v = raw_or_dict.get(k, None)
            if isinstance(v, str) and v.strip():
                return normalize_relation(v)
        return ""
    if isinstance(raw_or_dict, str) and raw_or_dict.strip():
        obj = extract_json_object(raw_or_dict)
        if isinstance(obj, dict):
            for k in ("selected_option", "answer"):
                v = obj.get(k, None)
                if isinstance(v, str) and v.strip():
                    return normalize_relation(v)
    return ""


def compute_correct(selected: str, gt: str) -> Optional[bool]:
    """None if no ground truth; False if answer is off-vocabulary or wrong."""
    gt_n = normalize_relation(gt)
    sel_n = normalize_relation(selected)
    if not gt_n:
        return None
    if sel_n not in REL_OPTIONS_NO_DK:
        return False
    return bool(sel_n == gt_n)


def stability_maxfreq(answers: List[str]) -> float:
    """Plausibility stability: modal-answer fraction across paraphrase runs."""
    cleaned = [normalize_relation(a) for a in answers if isinstance(a, str) and a.strip()]
    cleaned = [a for a in cleaned if a]
    if not cleaned:
        return 0.0
    cnt: Dict[str, int] = {}
    for a in cleaned:
        cnt[a] = cnt.get(a, 0) + 1
    return float(max(cnt.values()) / len(cleaned))
