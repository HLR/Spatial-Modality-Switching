"""StepGame data loading + stratified validation/test split.

Inputs are pre-gridded StepGame report files (one or more concatenated-JSON or
jsonl files) plus optional raw sample files used only to recover the question
text.  Paths come from CLI args or environment variables — never hard-coded:

  STEPGAME_REPORTS   colon-separated report files (the switching pipeline input)
  STEPGAME_SAMPLES   colon-separated raw sample files (for question lookup)
"""

from __future__ import annotations

import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from common.io_utils import iter_concat_json

_COORDS_PAIR_RE = re.compile(
    r"([A-Z])\s+at\s+Row\(\d+\),\s*Col\(\d+\)\s*;\s*([A-Z])\s+at\s+Row\(\d+\),\s*Col\(\d+\)"
)


def _split_env(name: str) -> List[str]:
    raw = os.environ.get(name, "")
    return [p for p in raw.split(":") if p.strip()]


def resolve_reports(cli_paths: Optional[List[str]]) -> List[str]:
    paths = list(cli_paths or []) or _split_env("STEPGAME_REPORTS")
    if not paths:
        raise SystemExit(
            "No report files given. Pass --data <file> [...] or set STEPGAME_REPORTS.\n"
            "Reports are the pre-gridded StepGame records the switching pipeline consumes."
        )
    return paths


def resolve_samples(cli_paths: Optional[List[str]]) -> List[str]:
    return list(cli_paths or []) or _split_env("STEPGAME_SAMPLES")


def _load_raw_question_index(sample_paths: List[str]) -> Dict[Tuple[str, int], str]:
    """Index ``(dataset_id, k_hop) -> question_text`` from raw sample files."""
    import json
    out: Dict[Tuple[str, int], str] = {}
    for p in sample_paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    key = (str(r.get("dataset_id", "")), int(r.get("k_hop", -1)))
                    q = r.get("question")
                    if q and key not in out:
                        out[key] = str(q).strip()
        except FileNotFoundError:
            continue
    return out


def _reconstruct_question(r: Dict[str, Any]) -> str:
    coords = ((r.get("solver", {}) or {}).get("coords_line", "")) or ""
    m = _COORDS_PAIR_RE.match(coords)
    if not m:
        return ""
    return f"What is the relation of the agent {m.group(1)} to the agent {m.group(2)}?"


def load_pool(report_paths: List[str], sample_paths: List[str]) -> List[Dict[str, Any]]:
    """Dedup by ``(dataset_id, k_hop)`` across report files; inject the question
    field from raw samples or reconstruct it from the solver coords line."""
    raw_q = _load_raw_question_index(sample_paths)
    print(f"[load_pool] indexed {len(raw_q)} raw questions")
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}
    n_raw = n_recon = n_missing = 0
    for p in report_paths:
        for r in iter_concat_json(p):
            m = r.get("meta", {}) or {}
            key = (str(m.get("dataset_id", "")), int(m.get("k_hop", -1)))
            if key in seen:
                continue
            if not r.get("question"):
                q = raw_q.get(key)
                if q:
                    r["question"] = q; n_raw += 1
                else:
                    rq = _reconstruct_question(r)
                    if rq:
                        r["question"] = rq; n_recon += 1
                    else:
                        n_missing += 1
            seen[key] = r
    print(f"[load_pool] questions: from_raw={n_raw}, reconstructed={n_recon}, missing={n_missing}")
    return list(seen.values())


def sample_balanced(pool: List[Dict[str, Any]], per_hop: int, seed: int) -> List[Dict[str, Any]]:
    by_hop: Dict[int, List[Dict[str, Any]]] = {}
    for r in pool:
        h = int((r.get("meta", {}) or {}).get("k_hop", -1))
        by_hop.setdefault(h, []).append(r)
    rng = random.Random(seed)
    out = []
    for h in sorted(by_hop):
        bucket = by_hop[h]
        rng.shuffle(bucket)
        out.extend(bucket[:per_hop])
    return out


def split_val_test(records: List[Dict[str, Any]], n_val: int, seed: int
                   ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified per-k_hop split: ``n_val / n_hops`` records per hop to validation."""
    by_hop: Dict[int, List[Dict[str, Any]]] = {}
    for r in records:
        h = int((r.get("meta", {}) or {}).get("k_hop", -1))
        by_hop.setdefault(h, []).append(r)
    n_hops = len(by_hop)
    per_hop_val = max(1, n_val // n_hops) if n_hops else 0
    rng = random.Random(seed)
    val, test = [], []
    for h in sorted(by_hop):
        bucket = by_hop[h][:]
        rng.shuffle(bucket)
        val.extend(bucket[:per_hop_val])
        test.extend(bucket[per_hop_val:])
    return val, test
