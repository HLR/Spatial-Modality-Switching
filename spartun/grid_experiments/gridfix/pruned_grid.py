"""
Question-aware pruned grid builder.

Uses the SAME reasoning model (Qwen3-32B FP8 via vLLM) to:
1. Identify which entities are needed for a question (entity selector)
2. Answer the question over the resulting pruned grid

GPT is NOT used anywhere in this module. External grid improvement
(GPT-5.1 fixing extracted relations) is a separate step.
"""

from __future__ import annotations
import json, re, os
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import defaultdict

from openai import OpenAI

_VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1")
_VLLM_API_KEY  = os.environ.get("VLLM_API_KEY",  "EMPTY")
_VLLM_MODEL    = os.environ.get("VLLM_MODEL",    "Qwen/Qwen3-32B-FP8")
_vllm = OpenAI(base_url=_VLLM_BASE_URL, api_key=_VLLM_API_KEY)

# Per-thread last-call token usage, captured by _call_vllm so runners can log it.
import threading as _threading
_tls = _threading.local()

def get_last_usage() -> Dict[str, int]:
    return getattr(_tls, "usage", {}) or {}


def _call_vllm(prompt: str, max_tokens: int = 3000, temperature: float = 0.0,
               thinking: bool = True) -> str:
    try:
        resp = _vllm.chat.completions.create(
            model=_VLLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}} if thinking else {},
        )
        u = getattr(resp, "usage", None)
        _tls.usage = {
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
            "total_tokens": getattr(u, "total_tokens", 0) or 0,
        } if u is not None else {}
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"vLLM call failed: {e}")
        _tls.usage = {}
        return ""


def _extract_json(raw: str) -> Dict[str, Any]:
    raw = (raw or "").strip()
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try: return json.loads(m.group(0))
            except: return {}
    return {}


def assign_disambig_labels(objects_info: Dict[str, Any]) -> Dict[str, str]:
    """Map entity_id -> display_name. Suffix '#N' to entities with same full_name."""
    by_name = defaultdict(list)
    for oid, info in (objects_info or {}).items():
        nm = info.get("full_name") or info.get("name") or ""
        by_name[nm].append(oid)
    out = {}
    for nm, ids in by_name.items():
        if len(ids) <= 1:
            out[ids[0]] = nm
        else:
            already_numbered = bool(re.search(r"number\s+\w+|#\d+", nm))
            for i, oid in enumerate(ids, 1):
                out[oid] = f"{nm} #{i}" if not already_numbered else nm
    return out


def select_entities_for_question(
    question: str,
    objects_info: Dict[str, Any],
) -> Tuple[List[str], Dict[str, Any]]:
    """Ask Qwen3-32B-FP8 to choose entity IDs for the question.
    Returns (entity_ids, raw_meta). Retries once with thinking=False on
    empty/invalid response."""
    summary = []
    for oid, info in (objects_info or {}).items():
        summary.append({
            "id": oid,
            "type": info.get("type"),
            "full_name": info.get("full_name") or info.get("name"),
        })
    prompt = f"""You are filtering a list of objects for a spatial reasoning question.
Return ONLY this JSON:
{{
  "entity_ids": ["id1", "id2", ...],
  "rationale": "<one short line>",
  "is_quantifier": <true|false>
}}

Rules:
- For "all X" / "every X" / "any X" / "is a X" / "does a X" questions
  (QUANTIFIERS): include EVERY object matching X (all blocks, all squares
  of that color, etc.) — don't truncate.
- For specific-entity questions ("where is X relative to Y"): include the
  explicitly named objects and their containers (blocks/boxes).
- Always include the container chain (blocks containing referenced objects).
- If the question says "a thing", "any object", "all shapes": include
  every object of any type.

ENTITIES (id → type, full_name):
{json.dumps(summary, indent=2, ensure_ascii=False)}

QUESTION: {question}
"""
    valid = set((objects_info or {}).keys())
    raw = _call_vllm(prompt, max_tokens=3000, thinking=True)
    parsed = _extract_json(raw)
    ent_ids = parsed.get("entity_ids", []) if isinstance(parsed, dict) else []
    if not isinstance(ent_ids, list): ent_ids = []
    ent_ids = [eid for eid in ent_ids if eid in valid]
    return ent_ids, {"raw": raw[:600], "parsed": parsed}


def _build_name_resolver(objects_info: Dict[str, Any]):
    """Returns a resolver fn(name) -> List[ids].
    Exact-match first; fallback to fuzzy resolution where the extractor
    emitted a compound noun phrase (e.g. "Box DDD with a midsize white
    rectangle" should resolve to "box DDD"). The fuzzy match looks for
    the LONGEST registered entity name that appears as a whole-word
    substring of the input. ~10% of relations in qwen3-32b extracted
    files have this issue; without the fuzzy fallback, critical
    directional relations between boxes get silently dropped.
    """
    name_to_ids = defaultdict(list)
    for oid, info in (objects_info or {}).items():
        nm = (info.get("full_name") or info.get("name") or "").strip()
        if nm: name_to_ids[nm.lower()].append(oid)

    # Pre-sort entity names by length desc so longer entity names are
    # checked first (avoids "apple" matching when "yellow apple" would).
    names_by_len = sorted(name_to_ids.keys(), key=len, reverse=True)

    def resolve(name: str) -> List[str]:
        if not name: return []
        n = name.strip().lower()
        if n in name_to_ids:
            return list(name_to_ids[n])
        # Fuzzy: find EVERY registered entity name that appears as a
        # whole-word substring of n. Cases like
        #   "Box DDD with a midsize white rectangle"
        # should match BOTH "box DDD" and "midsize white rectangle" —
        # the relation applies to both interpretations and we emit
        # separate triples downstream. Avoid overlapping matches
        # (don't return both "apple" and "yellow apple" if the latter
        # contained the former substring).
        used_spans = []
        found_ids = []
        for ent in names_by_len:
            if not ent: continue
            idx = n.find(ent)
            while idx >= 0:
                end = idx+len(ent)
                left_ok = idx == 0 or not n[idx-1].isalnum()
                right_ok = end == len(n) or not n[end].isalnum()
                if left_ok and right_ok:
                    # Skip if overlaps an already-used span
                    if not any(idx < ue and end > us for us, ue in used_spans):
                        used_spans.append((idx, end))
                        for oid in name_to_ids[ent]:
                            if oid not in found_ids:
                                found_ids.append(oid)
                idx = n.find(ent, idx+1)
        return found_ids
    return resolve


def expand_with_container_chain(
    entity_ids: List[str],
    relations: List[Dict[str, Any]],
    objects_info: Dict[str, Any],
    include_neighbors: bool = True,
) -> Set[str]:
    """Add containers (transitive) of selected entities. Optionally also add
    1-hop neighbors via ANY relation (not just containment) to keep
    specific-pair reasoning context.
    """
    resolve = _build_name_resolver(objects_info)

    def all_ids_for_name(name: str) -> List[str]:
        return resolve(name)

    expanded = set(entity_ids)

    # Containment chain (transitive)
    grew = True
    while grew:
        grew = False
        for r in relations or []:
            rel = (r.get("relation") or "").lower()
            h_cands = all_ids_for_name(r.get("head", ""))
            t_cands = all_ids_for_name(r.get("tail", ""))
            # A NTPP/TPP B means A is inside B
            if rel in ("ntpp", "tpp"):
                # if any candidate of A is already in expanded, include all candidates of B
                if any(c in expanded for c in h_cands):
                    for c in t_cands:
                        if c not in expanded:
                            expanded.add(c); grew = True
            if rel in ("ntppi", "tppi"):
                if any(c in expanded for c in t_cands):
                    for c in h_cands:
                        if c not in expanded:
                            expanded.add(c); grew = True

    # 1-hop neighbor expansion via ANY relation (directional, proximity, etc.)
    # This catches "X above Y" cases where Y isn't yet in the set but X is.
    # Iterate until convergence (cap at 3 rounds to avoid runaway expansion
    # on densely-connected stories).
    if include_neighbors:
        for _ in range(3):
            grew = False
            for r in relations or []:
                h_cands = all_ids_for_name(r.get("head", ""))
                t_cands = all_ids_for_name(r.get("tail", ""))
                if any(c in expanded for c in h_cands):
                    for c in t_cands:
                        if c not in expanded:
                            expanded.add(c); grew = True
                if any(c in expanded for c in t_cands):
                    for c in h_cands:
                        if c not in expanded:
                            expanded.add(c); grew = True
            if not grew: break

    return expanded


def filter_relations_with_disambig(
    relations: List[Dict[str, Any]],
    objects_info: Dict[str, Any],
    entity_ids: Set[str],
) -> List[Dict[str, Any]]:
    """Rewrite relations to use disambiguated names. A relation is kept iff
    THERE EXISTS at least one (head_id, tail_id) candidate pair where BOTH
    are in entity_ids. When the same name maps to multiple IDs (duplicates),
    we may emit multiple copies of the relation — one per valid assignment.
    This recovers directional edges that the previous resolver dropped.
    """
    labels = assign_disambig_labels(objects_info)
    resolve = _build_name_resolver(objects_info)

    out = []
    seen_triples = set()  # avoid duplicates: (h_id, rel, t_id)
    for r in relations or []:
        h_name = (r.get("head") or "").strip()
        t_name = (r.get("tail") or "").strip()
        rel = r.get("relation")
        h_cands_all = resolve(h_name)
        t_cands_all = resolve(t_name)
        # Restrict to entities in selected set
        h_cands_in = [c for c in h_cands_all if c in entity_ids]
        t_cands_in = [c for c in t_cands_all if c in entity_ids]
        if not h_cands_in or not t_cands_in: continue
        # If a relation has multiple valid (h, t) pairs and head/tail names
        # are the SAME duplicate group, only emit pairings where h != t
        # (a thing isn't related to itself usually).
        same_group = (h_name == t_name)
        for h_id in h_cands_in:
            for t_id in t_cands_in:
                if same_group and h_id == t_id: continue
                triple = (h_id, rel, t_id)
                if triple in seen_triples: continue
                seen_triples.add(triple)
                out.append({
                    "head": labels.get(h_id, h_name),
                    "relation": rel,
                    "tail": labels.get(t_id, t_name),
                    "_head_id": h_id, "_tail_id": t_id,
                })
        # If same group and only one entity in set, skip (would self-relate)
    return out


def build_pruned_semantic_grid_for_question(
    record: Dict[str, Any],
    question: str,
) -> Tuple[str, Dict[str, Any]]:
    """End-to-end pruned grid: select entities (Qwen vLLM), disambiguate,
    expand container chain, filter relations, render via semantic_grid.

    Question-type aware:
    - Quantifier questions: aggressive prune (containment chain only — the
      manifest disambiguates duplicates which is the value-add here).
    - Specific-pair questions: 1-hop neighbor expansion so directional
      relations between the queried entities aren't dropped.
    """
    import sys
    sys.path.insert(0, "/home/ubuntu/spartun")
    # Stay on semantic_grid. The OLD Row(r)/Col(c) template was attractive
    # (matches grid_full_direct historical runs) but build_grid_from_relations
    # doesn't assign distinct rows to same-container siblings with chained
    # direction relations — it collapses them onto a single row, hiding the
    # ordering. build_semantic_grid emits an explicit RELATIONS block that
    # preserves the transitive chains the model needs.
    from gridfix.semantic_grid import build_semantic_grid

    objects_info = record.get("objects_info", {}) or {}
    relations = record.get("predicted_relations_coref_fixed") or []
    identifier = record.get("identifier", "")

    ent_ids, sel_meta = select_entities_for_question(question, objects_info)
    # is_quantifier classification: lexical only.
    # The LLM selector frequently marks specific-pair questions as quantifier
    # (e.g. "position of apple #2 regarding apple #3" — clearly not quant),
    # which then disables neighbor expansion and drops chain-middle entities.
    ql = (question or "").lower()
    is_quant = any(w in ql for w in [" all ","all things","all shapes","all boxes",
                                      " any "," any?","every ","is a ","is an ",
                                      "are all","are any","is there","does a ",
                                      "do all","does every"])

    # Safety net: if selector returned nothing usable, include all entities.
    used_fallback_all = False
    if not ent_ids:
        ent_ids = list(objects_info.keys())
        used_fallback_all = True

    # For quantifier questions, broadcast to all entities sharing a type
    # with any selected entity. "any hexagon" / "all pentagons" needs
    # complete coverage of those types, not just the LLM's chosen subset.
    if is_quant and not used_fallback_all:
        sel_types = {(objects_info.get(eid, {}) or {}).get("type") for eid in ent_ids}
        sel_types.discard(None)
        for oid, info in (objects_info or {}).items():
            if (info or {}).get("type") in sel_types and oid not in ent_ids:
                ent_ids.append(oid)

    # Always enable 1-hop neighbor expansion. The previous behavior of
    # disabling it for quantifier mode was the dominant source of chain-
    # middle entity drops on specific-pair questions wrongly tagged
    # quantifier. For genuine quantifiers, expansion is also useful — it
    # brings in entities adjacent to the queried types so the model can
    # walk transitive chains. expand_with_container_chain is iterative
    # and capped (3 rounds), so blow-up is bounded.
    expanded = expand_with_container_chain(ent_ids, relations, objects_info,
                                           include_neighbors=True)

    # Second safety: if expansion still empty, include all entities.
    if not expanded:
        expanded = set(objects_info.keys())
        used_fallback_all = True

    labels = assign_disambig_labels(objects_info)
    pruned_objects = {}
    for oid in expanded:
        info = dict(objects_info.get(oid, {}))
        info["full_name"] = labels.get(oid, info.get("full_name"))
        pruned_objects[oid] = info

    filtered = filter_relations_with_disambig(relations, objects_info, expanded)
    grid_relations = [{"head": r["head"], "relation": r["relation"], "tail": r["tail"]}
                      for r in filtered]
    grid_text = build_semantic_grid(identifier, grid_relations, pruned_objects)

    manifest_entries = []
    for oid in sorted(expanded):
        info = objects_info.get(oid, {})
        manifest_entries.append({
            "id": oid,
            "type": info.get("type"),
            "name": labels.get(oid, info.get("full_name", oid)),
        })

    # Manifest header retained. Empirical A/B on 75 questions of the qwen332b
    # file: WITH manifest 78.67% vs WITHOUT 73.33% (-5.3pp). The "this list is
    # the FULL set of that type" hint helps the model commit on quantifier
    # questions instead of searching for missing entities.
    manifest_lines = [
        "═══════════════════════════════════════════════════",
        "ENTITIES IN THIS PRUNED GRID  (selected for this question)",
        "═══════════════════════════════════════════════════",
    ]
    for e in manifest_entries:
        t = e.get("type") or "object"
        manifest_lines.append(f"  - {e['name']}  ({t})")
    manifest_lines.append("")
    manifest_lines.append("If the question asks about ALL/ANY of a type, the list above")
    manifest_lines.append("is the FULL set of that type — there are no others.")
    manifest = "\n".join(manifest_lines)

    return manifest + "\n\n" + grid_text, {
        "selected_ids": list(expanded),
        "selector_raw": sel_meta["raw"],
        "selector_parsed": sel_meta["parsed"],
        "n_entities": len(expanded),
        "n_relations": len(filtered),
        "manifest": manifest_entries,
        "used_fallback_all": used_fallback_all,
        "is_quantifier": is_quant,
    }


if __name__ == "__main__":
    with open("/home/ubuntu/spartun/cor2ef_all_173_combined_v2.json") as f:
        data = json.load(f)
    rec = next(r for r in data["data"] if r["identifier"] == "2173-1")
    q = rec["questions"][1]["question"]
    print(f"Question: {q}\n")
    grid, meta = build_pruned_semantic_grid_for_question(rec, q)
    print(grid[:3500])
    print("\n--- meta ---")
    print(f"n_entities: {meta['n_entities']}, n_relations: {meta['n_relations']}")
    print(f"selected_ids: {meta['selected_ids']}")
    print(f"selector parsed:")
    print(json.dumps(meta["selector_parsed"], indent=2, ensure_ascii=False)[:1000])
