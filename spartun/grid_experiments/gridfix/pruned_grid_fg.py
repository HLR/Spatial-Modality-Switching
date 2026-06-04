"""Pruned grid in FG (Row(r) Col(c)) format.

Workflow:
  1. Get full grid TEXT in Row(r)/Col(c) format
       - For 100 records present in grid_repaired.jsonl: use stored full_grid_used
       - For 73 new records: build via gridfix.template_fixed.build_grid_from_relations
  2. Ask LLM selector which entities the question needs
  3. Expand selection (container chain + 1-hop neighbors, iterative;
     type-broadcast for quantifier questions)
  4. Apply deterministic line-removal pruning (prune_grid_from_full_grid)
     to keep only lines for selected entities + container headers/closings
  5. Return pruned grid TEXT in Row(r)/Col(c) format

Use with gridfix.prompts_direct.build_direct_yn/fr — those prompts
describe the Row(r)/Col(c) grammar that this grid uses.
"""
from __future__ import annotations
import json, sys
sys.path.insert(0, "/home/ubuntu/spartun")
from typing import Any, Dict, List, Set, Tuple
from collections import defaultdict

from gridfix.pruned_grid import (
    select_entities_for_question,
    expand_with_container_chain,
    assign_disambig_labels,
    _call_vllm,
)
from gridfix.template_fixed import build_grid_from_relations

# ---------- load stored FG-format grids for the 100 records ----------
_STORED_FG_GRIDS: Dict[str, str] = {}
def _ensure_stored_loaded():
    if _STORED_FG_GRIDS: return
    path = "/home/ubuntu/spartun/gridfix/grid_repaired.jsonl"
    try:
        with open(path) as f:
            for L in f:
                r = json.loads(L)
                fg = r.get("full_grid_used")
                if fg:
                    _STORED_FG_GRIDS[r["identifier"]] = fg
    except FileNotFoundError:
        pass


def get_fg_grid(record: Dict[str, Any]) -> str:
    """Returns full grid in Row(r) Col(c) format.
    ALWAYS uses the updated template_fixed builder (with multi-parent containment
    + container tangentiality markers) — stored cache is intentionally bypassed
    to ensure we test the latest grid format."""
    rid = record.get("identifier") or ""
    objects_info = record.get("objects_info") or {}
    relations = record.get("predicted_relations_coref_fixed") or []
    return build_grid_from_relations(rid, relations, objects_info)


# ---------- deterministic line-removal pruner (Row(r)/Col(c) syntax) ----------
def prune_grid_from_full_grid(full_grid: str, keep_entities: List[str]) -> str:
    """Keep only lines mentioning any name in keep_entities, plus the
    container headers above them and the closing brackets below.
    Identifier and Grid: header lines are always kept."""
    full_grid = (full_grid or "").rstrip("\n")
    if not full_grid.strip():
        return full_grid
    keep_set = {str(e).strip() for e in (keep_entities or []) if str(e).strip()}
    if not keep_set:
        return full_grid

    lines = full_grid.splitlines()

    def is_container_header(ln: str) -> bool:
        s = ln.strip()
        return ("[box " in s) or ("[block " in s) or s.startswith("[box") or s.startswith("[block")

    def is_closing(ln: str) -> bool:
        s = ln.strip()
        if s in ("]", "],", "]]", "]]]", "]]],"):
            return True
        return ("Row(" in ln and s.endswith("]")) or ("Row(" in ln and s.endswith("]    "))

    keep = [False] * len(lines)

    # always keep identifier
    for i, ln in enumerate(lines):
        if ln.strip().startswith("identifier:"):
            keep[i] = True
            break

    direct_idxs = []
    for i, ln in enumerate(lines):
        for ent in keep_set:
            if ent and ent in ln:
                keep[i] = True
                direct_idxs.append(i)
                break

    for i in direct_idxs:
        j = i
        while j >= 0:
            if is_container_header(lines[j]):
                keep[j] = True
                break
            j -= 1
        k = i
        while k < len(lines):
            if is_closing(lines[k]):
                keep[k] = True
                break
            k += 1

    pruned_lines = [ln for i, ln in enumerate(lines) if keep[i]]

    # keep "Grid:" header line if not already there
    if not any("Grid:" in ln for ln in pruned_lines):
        for ln in lines:
            if "Grid:" in ln:
                ins = 1 if (pruned_lines and pruned_lines[0].strip().startswith("identifier:")) else 0
                pruned_lines.insert(ins, ln)
                break

    return "\n".join(pruned_lines).strip()


# ---------- main entry point ----------
def build_pruned_fg_grid_for_question(
    record: Dict[str, Any],
    question: str,
) -> Tuple[str, Dict[str, Any]]:
    """Selector → expansion → deterministic line-removal pruning on the
    FG-format grid. Returns (pruned_grid_text, meta)."""
    objects_info = record.get("objects_info") or {}
    relations = record.get("predicted_relations_coref_fixed") or []

    # 1. Selector picks entity IDs
    ent_ids, sel_meta = select_entities_for_question(question, objects_info)
    parsed_sel = sel_meta.get("parsed") or {}

    # 2. Quantifier classification — lexical only (LLM flag is unreliable)
    ql = (question or "").lower()
    is_quant = any(w in ql for w in [
        " all ","all things","all shapes","all boxes",
        " any "," any?","every ","is a ","is an ",
        "are all","are any","is there","does a ",
        "do all","does every"])

    # 3. Safety: if selector returned nothing, use all entities
    used_fallback_all = False
    if not ent_ids:
        ent_ids = list(objects_info.keys())
        used_fallback_all = True

    # 4. Type-broadcast for quantifiers
    if is_quant and not used_fallback_all:
        sel_types = {(objects_info.get(eid, {}) or {}).get("type") for eid in ent_ids}
        sel_types.discard(None)
        for oid, info in objects_info.items():
            if (info or {}).get("type") in sel_types and oid not in ent_ids:
                ent_ids.append(oid)

    # 5. Container chain + iterative 1-hop neighbor expansion
    expanded = expand_with_container_chain(
        ent_ids, relations, objects_info, include_neighbors=True
    )
    if not expanded:
        expanded = set(objects_info.keys())
        used_fallback_all = True

    # 6. Get the full FG-format grid for this record
    full_grid = get_fg_grid(record)

    # 7. Build the keep-set of NAMES (the prune function matches by substring).
    #    Use both full_name and the disambiguated label so duplicates don't
    #    get filtered out by accident.
    labels = assign_disambig_labels(objects_info)
    keep_names = set()
    for oid in expanded:
        info = objects_info.get(oid, {}) or {}
        nm = (info.get("full_name") or info.get("name") or "").strip()
        if nm: keep_names.add(nm)
        lbl = labels.get(oid)
        if lbl: keep_names.add(lbl)

    # 8. Deterministic line-removal
    pruned_text = prune_grid_from_full_grid(full_grid, list(keep_names))

    # 8b. Compute container-pair summary directly from relations.
    # For each ordered pair of containers (A → B), collect every label that
    # holds from A's perspective. This is identical to the band-format
    # summary and gives the model a direct lookup for cross-container FR.
    INV_DIR = {"above":"below","below":"above","north":"south","south":"north",
               "left":"right","right":"left","east":"west","west":"east",
               "front":"behind","behind":"front",
               "tpp":"tppi","tppi":"tpp","ntpp":"ntppi","ntppi":"ntpp"}
    SYMMETRIC = {"dc","ec","po","near","far"}
    # Determine which entities are containers
    is_container_ = lambda n: n and (n.lower().startswith("box ") or
                                      n.lower().startswith("block ") or
                                      n.lower() in ("box","block"))
    pair_labels: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for r in relations:
        h = (r.get("head") or "").strip()
        t = (r.get("tail") or "").strip()
        rel = (r.get("relation") or "").lower()
        if not h or not t or not rel: continue
        if not is_container_(h) or not is_container_(t): continue
        if rel in INV_DIR:
            pair_labels[(h, t)].append(rel.upper())
            pair_labels[(t, h)].append(INV_DIR[rel].upper())
        elif rel in SYMMETRIC:
            pair_labels[(h, t)].append(rel.upper())
            pair_labels[(t, h)].append(rel.upper())
    summary_lines = []
    if pair_labels:
        summary_lines.append("")
        summary_lines.append("CONTAINER-PAIR SUMMARY  "
                              "(every label that holds from source's perspective "
                              "vs target; applies to ALL contents of source vs "
                              "ALL contents of target):")
        for (s, t), labs in sorted(pair_labels.items()):
            uniq = []
            for L in labs:
                if L not in uniq: uniq.append(L)
            summary_lines.append(f"  {s}  →  {t}:  {', '.join(uniq)}")
    pruned_text = pruned_text + "\n" + "\n".join(summary_lines) if summary_lines else pruned_text

    # 9. Manifest header (helps the model on quantifier completeness)
    manifest_lines = [
        "═══════════════════════════════════════════════════",
        "ENTITIES IN THIS PRUNED GRID  (selected for this question)",
        "═══════════════════════════════════════════════════",
    ]
    manifest_entries = []
    for oid in sorted(expanded):
        info = objects_info.get(oid, {}) or {}
        t = info.get("type") or "object"
        nm = labels.get(oid, info.get("full_name") or oid)
        manifest_lines.append(f"  - {nm}  ({t})")
        manifest_entries.append({"id": oid, "type": t, "name": nm})
    manifest_lines.append("")
    manifest_lines.append("If the question asks about ALL/ANY of a type, the list above")
    manifest_lines.append("is the FULL set of that type — there are no others.")
    manifest = "\n".join(manifest_lines)

    return manifest + "\n\n" + pruned_text, {
        "selected_ids": list(expanded),
        "selector_raw": sel_meta.get("raw"),
        "selector_parsed": sel_meta.get("parsed"),
        "n_entities": len(expanded),
        "n_relations": -1,  # not directly applicable in line-prune mode
        "manifest": manifest_entries,
        "used_fallback_all": used_fallback_all,
        "is_quantifier": is_quant,
        "full_grid_source": "stored" if (record.get("identifier") in _STORED_FG_GRIDS) else "built",
    }


if __name__ == "__main__":
    with open("/home/ubuntu/spartun/cor2ef_all_173_combined_qwen332b.json") as f:
        data = json.load(f)
    rec = next(r for r in data["data"] if r["identifier"] == "3544-2")
    q = next(q for q in rec["questions"] if q["q_id"] == 4)["question"]
    g, m = build_pruned_fg_grid_for_question(rec, q)
    print(f"Q: {q}\nn_ent={m['n_entities']}, source={m['full_grid_source']}")
    print(g)
