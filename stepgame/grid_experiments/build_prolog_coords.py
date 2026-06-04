"""
Take predicted_relations from each sample and solve them with SWI-Prolog
(StepGame.pl) to assign 2D coordinates to every agent.

Output: each input record gets a 'prolog_layout' field — a dict
    {agent_name: [x, y]}.

The Prolog coord convention here:
    - smaller x = left, larger x = right
    - smaller y = above, larger y = below   (opposite of place_relations())

That's fine for prompting the model — we just need a consistent coordinate
system. The 9-shot examples in the coords prompt will use the same convention.

Usage:
    python3 build_prolog_coords.py <input.jsonl> [output.jsonl]
"""

import os
import re
import sys
import json
from typing import Dict, List

from pyswip import Prolog

HERE = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(HERE, "StepGame.pl")

# Our relation token → Prolog predicate name (underscore variant)
REL_TO_PRED = {
    "left": "left", "right": "right",
    "above": "above", "below": "below",
    "lower-left": "lower_left", "lower-right": "lower_right",
    "upper-left": "upper_left", "upper-right": "upper_right",
    # "overlap" is intentionally skipped — Prolog would force collision and
    # often makes the constraint unsatisfiable. We carry overlap pairs
    # separately so the layout still has both agents at the same coords.
}

# A single thread-local Prolog interpreter shared across calls. pyswip
# doesn't support multiple Prolog instances per process — but consult() once
# is enough.
_PROLOG_SINGLETON = None


def _prolog():
    global _PROLOG_SINGLETON
    if _PROLOG_SINGLETON is None:
        _PROLOG_SINGLETON = Prolog()
        _PROLOG_SINGLETON.consult(KB_PATH)
    return _PROLOG_SINGLETON


def _sanitize(name: str) -> str:
    """Convert an agent name (any case, possibly multi-char) into a valid
    Prolog atom: lowercase, no special chars. We'll need a mapping back."""
    out = re.sub(r"[^A-Za-z0-9]", "", name).lower()
    if not out:
        out = "x"
    if not out[0].isalpha():
        out = "a" + out
    return out


def solve_layout(relations: List[Dict]) -> Dict[str, List[int]]:
    """Return {agent: [x, y]} after solving the Prolog constraints. If no
    consistent layout exists, returns {}."""
    if not relations:
        return {}
    p = _prolog()
    # Build a unique-name mapping (Prolog atom <-> original name)
    name_to_atom = {}
    atom_to_name = {}
    overlap_pairs = []
    constraint_lits = []

    for r in relations:
        h = r.get("head", "")
        t = r.get("tail", "")
        rel = r.get("relation", "")
        if not h or not t or not rel:
            continue
        if h not in name_to_atom:
            atom = _sanitize(h)
            base = atom; k = 1
            while atom in atom_to_name:
                atom = f"{base}{k}"; k += 1
            name_to_atom[h] = atom; atom_to_name[atom] = h
        if t not in name_to_atom:
            atom = _sanitize(t)
            base = atom; k = 1
            while atom in atom_to_name:
                atom = f"{base}{k}"; k += 1
            name_to_atom[t] = atom; atom_to_name[atom] = t
        if rel == "overlap":
            overlap_pairs.append((name_to_atom[h], name_to_atom[t]))
        elif rel in REL_TO_PRED:
            pred = REL_TO_PRED[rel]
            constraint_lits.append(
                f"{pred}(Objs,{name_to_atom[h]},{name_to_atom[t]})"
            )

    if not constraint_lits and not overlap_pairs:
        return {}

    objs = list(atom_to_name.keys())
    objs_text = ",".join(objs)
    query = f"make_objs([{objs_text}], Objs)"
    if constraint_lits:
        query += ", " + ", ".join(constraint_lits)
    query += ", flatten_vars(Objs, Vars), labeling([ffc,bisect], Vars)"
    obj_q = [f"xy(Objs,{a},X{i+1},Y{i+1})" for i, a in enumerate(objs)]
    query += ", " + ", ".join(obj_q)

    try:
        sol = next(p.query(query))
    except StopIteration:
        return {}
    except Exception:
        return {}

    out = {}
    for i, a in enumerate(objs):
        x = sol.get(f"X{i+1}")
        y = sol.get(f"Y{i+1}")
        if x is not None and y is not None:
            out[atom_to_name[a]] = [int(x), int(y)]
    # Apply overlap relations by copying coordinates
    for h_atom, t_atom in overlap_pairs:
        h_name = atom_to_name[h_atom]; t_name = atom_to_name[t_atom]
        if h_name in out and t_name not in out:
            out[t_name] = list(out[h_name])
        elif t_name in out and h_name not in out:
            out[h_name] = list(out[t_name])
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: python3 build_prolog_coords.py <input.jsonl> [output.jsonl]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        HERE, os.path.splitext(os.path.basename(inp))[0] + "_with_coords.jsonl"
    )

    n_ok = 0; n_fail = 0; n_total = 0
    with open(inp) as fin, open(out, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            d = json.loads(line)
            rels = d.get("predicted_relations") or d.get("relations") or []
            try:
                layout = solve_layout(rels)
            except Exception:
                layout = {}
            d["prolog_layout"] = layout
            if layout: n_ok += 1
            else: n_fail += 1
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
            if n_total % 200 == 0:
                print(f"  {n_total} processed (ok={n_ok}, fail={n_fail})")

    print(f"✅ wrote {n_total} records (ok={n_ok}, fail={n_fail}) → {out}")


if __name__ == "__main__":
    main()
