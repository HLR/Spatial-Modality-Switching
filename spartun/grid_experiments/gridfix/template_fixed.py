"""
Drop-in replacement for template.build_grid_from_relations that:

  1) Encodes every relation from `relations` (containment, direction, tags).
  2) Minimizes EXTRA layout-implied relations:
        - objects without an explicit above/below relation share a row
        - objects without an explicit left/right relation share a column
        - top-level containers without an explicit above/below sit on the
          SAME row band (different cols) so we don't leak fake above/below.
          (If no left/right is provided either, we still place them in
          different cols; this is the unavoidable minimum for a tabular grid.)
  3) Non-directional relations (dc/ec/po/near/far/behind/front) become tags.

The output is the same SPaRT-style textual grid the rest of the pipeline
already consumes — so it's a true drop-in for `template.py`.

Signature mirrors the original.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _norm(s: Any) -> str:
    return str(s).strip()


def _is_container(name: str) -> bool:
    n = _norm(name).lower()
    return n.startswith("box ") or n.startswith("block ")


def _display_name(obj_id: str, objects_info: Dict[str, Any]) -> str:
    info = objects_info.get(obj_id, {})
    if isinstance(info, dict):
        for k in ("full_name", "general_name", "name"):
            v = info.get(k)
            if v:
                return _norm(v)
    return _norm(obj_id)


_DIRECT_ROW = {"above": +1, "below": -1, "north": +1, "south": -1}
_DIRECT_COL = {"left": +1, "right": -1, "east": -1, "west": +1}
_CONTAIN_FWD = {"ntpp": "ntpp", "tpp": "tpp"}
_CONTAIN_INV = {"ntppi": "ntpp", "tppi": "tpp"}
_TAG_RELS = {"dc", "ec", "po", "near", "far", "behind", "front"}


def _triples_from(rels: List[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    out = []
    for r in rels or []:
        if not isinstance(r, dict):
            continue
        h = _norm(r.get("head") or r.get("head_id") or "")
        rel = _norm(r.get("relation") or r.get("relation_type") or "").lower()
        t = _norm(r.get("tail") or r.get("tail_id") or "")
        if h and rel and t:
            out.append((h, rel, t))
    return out


def _layered_order(nodes: List[str],
                   edges: List[Tuple[str, str]]) -> Dict[str, int]:
    """edges: (a,b) means a should come before b (smaller level).
    Nodes with no edges all stay at level 0 → they share a row."""
    nodes_set = set(nodes)
    rev: Dict[str, Set[str]] = defaultdict(set)
    for a, b in edges:
        if a in nodes_set and b in nodes_set and a != b:
            rev[b].add(a)

    level: Dict[str, int] = {n: 0 for n in nodes}
    for _ in range(50):
        changed = False
        for n in nodes:
            preds = rev.get(n, set())
            new = 0 if not preds else max(level[p] + 1 for p in preds)
            if level[n] != new:
                level[n] = new
                changed = True
        if not changed:
            break
    return level


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------

def build_grid_from_relations(identifier: str,
                              relations: List[Dict[str, Any]],
                              objects_info: Dict[str, Any]) -> str:

    triples = _triples_from(relations)
    if not triples:
        return f"identifier: {identifier}\nGrid:\n           Col(1)"

    raw_names: Set[str] = set()
    for h, _, t in triples:
        raw_names.add(h)
        raw_names.add(t)

    name_map: Dict[str, str] = {n: _display_name(n, objects_info) for n in raw_names}
    display_names: Set[str] = set(name_map.values())

    # ---- DROP CONTRADICTORY RELATIONS ----
    # 1. directional contradictions: both "A above B" and "B above A" present
    INV_DIR_REL = {"above":"below","below":"above","left":"right","right":"left",
                    "front":"behind","behind":"front",
                    "north":"south","south":"north","east":"west","west":"east"}
    # Normalize directional triples to a canonical direction per unordered pair
    pair_dirs: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for h, rel, t in triples:
        if rel not in INV_DIR_REL: continue
        H, T = name_map[h], name_map[t]
        pair_dirs[(H, T)].add(rel)
    contradictory_pairs: Set[Tuple[str, str]] = set()
    for (h, t), rs in pair_dirs.items():
        # Any axis represented in BOTH directions?
        opp = pair_dirs.get((t, h), set())
        # X above Y AND Y above X → conflict
        for r in rs:
            inv = INV_DIR_REL[r]
            if r in opp:  # both directions claim "above" from their POV → conflict
                contradictory_pairs.add(tuple(sorted([h, t])))
        # X above Y AND X below Y → conflict
        if any(r in rs and INV_DIR_REL[r] in rs for r in rs):
            contradictory_pairs.add(tuple(sorted([h, t])))

    # 2. containment contradictions: entity claimed inside multiple non-nested containers
    # Pre-compute inside graph from non-contradictory containment edges
    raw_inside: Dict[str, Set[str]] = defaultdict(set)
    for h, rel, t in triples:
        H, T = name_map[h], name_map[t]
        if rel in _CONTAIN_FWD:
            raw_inside[H].add(T)
        elif rel in _CONTAIN_INV:
            raw_inside[T].add(H)
    # Transitive closure
    inside_closed: Dict[str, Set[str]] = {k: set(v) for k, v in raw_inside.items()}
    changed = True; iters = 0
    while changed and iters < 50:
        changed = False; iters += 1
        for x in list(inside_closed.keys()):
            for p in list(inside_closed[x]):
                for gp in inside_closed.get(p, set()):
                    if gp != x and gp not in inside_closed[x]:
                        inside_closed[x].add(gp); changed = True
    # Find children with non-chain parent sets — mark which parents to drop
    drop_containment: Set[Tuple[str, str]] = set()  # (child_display, dropped_parent_display)
    for child, parents in raw_inside.items():
        if len(parents) <= 1: continue
        # If parents form a chain (one is innermost, others are its ancestors), OK.
        chained = False
        for y in parents:
            others = parents - {y}
            if all(o in inside_closed.get(y, set()) for o in others):
                chained = True; break
        if not chained:
            # Keep only first parent encountered in triples, drop rest.
            kept = None
            for h, rel, t in triples:
                H, T = name_map[h], name_map[t]
                if rel in _CONTAIN_FWD and H == child and T in parents:
                    kept = T; break
                if rel in _CONTAIN_INV and T == child and H in parents:
                    kept = H; break
            for p in parents:
                if p != kept:
                    drop_containment.add((child, p))

    # ---- collect dropped relations for reporting ----
    _dropped: List[str] = []
    def _should_drop(h: str, rel: str, t: str) -> bool:
        H, T = name_map[h], name_map[t]
        if rel in INV_DIR_REL:
            if tuple(sorted([H, T])) in contradictory_pairs:
                _dropped.append(f"{H} -[{rel.upper()}]- {T}")
                return True
        if rel in _CONTAIN_FWD and (H, T) in drop_containment:
            _dropped.append(f"{H} -[{rel.upper()}]- {T}")
            return True
        if rel in _CONTAIN_INV and (T, H) in drop_containment:
            _dropped.append(f"{H} -[{rel.upper()}]- {T}")
            return True
        return False

    # Filter triples
    triples = [(h, r, t) for (h, r, t) in triples if not _should_drop(h, r, t)]

    # ---- ingest triples ----
    # CHANGE: collect ALL containment candidates per child (was: last-write-wins).
    cand_parents: Dict[str, List[Tuple[str, str]]] = defaultdict(list)  # child -> [(parent, kind), ...]
    above_edges: List[Tuple[str, str]] = []
    left_edges: List[Tuple[str, str]] = []
    tag_lines: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    touching: Dict[str, Set[str]] = defaultdict(set)

    for h, rel, t in triples:
        H, T = name_map[h], name_map[t]
        if rel in _DIRECT_ROW:
            if _DIRECT_ROW[rel] > 0:
                above_edges.append((H, T))
            else:
                above_edges.append((T, H))
            # Also emit as tag so the relation is encoded even if row/col layout
            # can't satisfy contradictory above/below in GT.
            if rel in ("above","north"):
                tag_lines[H].append(("above", T))
                tag_lines[T].append(("below", H))
            else:  # below/south
                tag_lines[H].append(("below", T))
                tag_lines[T].append(("above", H))
        elif rel in _DIRECT_COL:
            if _DIRECT_COL[rel] > 0:
                left_edges.append((H, T))
            else:
                left_edges.append((T, H))
            if rel in ("left","west"):
                tag_lines[H].append(("left", T))
                tag_lines[T].append(("right", H))
            else:  # right/east
                tag_lines[H].append(("right", T))
                tag_lines[T].append(("left", H))
        elif rel in _CONTAIN_FWD:
            cand_parents[H].append((T, _CONTAIN_FWD[rel]))
        elif rel in _CONTAIN_INV:
            cand_parents[T].append((H, _CONTAIN_INV[rel]))
        elif rel in ("touching", "touches"):
            touching[H].add(T)
            touching[T].add(H)
        elif rel == "ec":
            touching[H].add(T)
            touching[T].add(H)
            tag_lines[H].append(("ec", T))
            tag_lines[T].append(("ec", H))
        elif rel in _TAG_RELS:
            tag_lines[H].append((rel, T))
            if rel in ("dc", "po", "near", "far"):
                tag_lines[T].append((rel, H))
            elif rel == "behind":
                tag_lines[T].append(("front", H))
            elif rel == "front":
                tag_lines[T].append(("behind", H))

    # ---- pick most-specific parent per child ----
    # Step 1: build raw "X is inside Y" set from candidates (only parent names).
    inside_raw: Dict[str, Set[str]] = defaultdict(set)
    for child, cands in cand_parents.items():
        for p, _kind in cands:
            inside_raw[child].add(p)
    # Step 2: transitively close.
    inside: Dict[str, Set[str]] = {k: set(v) for k, v in inside_raw.items()}
    changed = True
    iters = 0
    while changed and iters < 50:
        changed = False; iters += 1
        for x in list(inside.keys()):
            cur = set(inside[x])
            for p in list(cur):
                for gp in inside.get(p, set()):
                    if gp not in inside[x] and gp != x:
                        inside[x].add(gp); changed = True
    # Step 3: pick immediate parent = candidate with no descendant in candidate set.
    parent_of: Dict[str, Optional[str]] = {}
    parent_kind: Dict[str, str] = {}
    for D in display_names:
        cands = cand_parents.get(D, [])
        if not cands:
            parent_of[D] = None
            continue
        cand_set = {p for p, _ in cands}
        kinds_for: Dict[str, str] = {}
        for p, k in cands:
            # If both kinds claimed for same parent, prefer tpp (more specific tangentiality)
            if p in kinds_for and kinds_for[p] == "tpp":
                pass
            else:
                kinds_for[p] = k
        chosen = None
        for y in cand_set:
            has_inner = any(
                z != y and y in inside.get(z, set())
                for z in cand_set
            )
            if not has_inner:
                chosen = y; break
        if chosen is None:
            chosen = next(iter(cand_set))
        parent_of[D] = chosen
        parent_kind[D] = kinds_for[chosen]

        # For any OTHER candidate parent that is not in the ancestor chain of
        # chosen, emit a #tpp/#ntpp tag so the relation is still encoded.
        chosen_ancestors = inside.get(chosen, set()) | {chosen}
        for other_parent in cand_set - {chosen}:
            if other_parent in chosen_ancestors:
                continue  # already encoded transitively via chosen's chain
            kind_o = kinds_for[other_parent]
            # Emit relation tag on entity and inverse on container
            tag_lines[D].append((kind_o, other_parent))
            tag_lines[other_parent].append((kind_o + "i", D))

    def kids_of(node: Optional[str]) -> List[str]:
        return [d for d in sorted(display_names) if parent_of.get(d) == node]

    # ---- render ----
    out_body: List[str] = []
    used_cols: Set[int] = set()

    def fmt_tags(entity: str) -> str:
        tags = tag_lines.get(entity, [])
        seen: Set[Tuple[str, str]] = set()
        uniq: List[Tuple[str, str]] = []
        for kv in tags:
            if kv in seen:
                continue
            seen.add(kv)
            uniq.append(kv)
        out: List[str] = [f"#{k}({v})" for k, v in uniq]
        if touching.get(entity):
            out.append("#touching: " + ", ".join(sorted(touching[entity])))
        return "  " + ", ".join(out) if out else ""

    def render_container(c: str, start_row: int, base_col: int,
                         depth: int) -> int:
        """Render container at start_row in base_col. Returns first row AFTER this container."""
        indent = "  " * depth
        used_cols.add(base_col)
        tag_str = fmt_tags(c)
        header_row = start_row
        # Tangentiality marker for nested containers: if this container is TPP
        # inside its parent, mark touch-edge; if NTPP, mark inside-clear.
        # Top-level containers (no parent) get no marker.
        containment_marker = ""
        parent = parent_of.get(c)
        if parent is not None:
            kind = parent_kind.get(c, "ntpp")
            marker = "#touch-edge" if kind == "tpp" else "#inside-clear"
            containment_marker = f"  {marker}"
        out_body.append(f"Row({header_row}) Col({base_col})  {indent}[{c}:{containment_marker}{tag_str}")

        kids = kids_of(c)
        if not kids:
            close_row = header_row + 1
            out_body.append(f"Row({close_row}) Col({base_col})  {indent}]")
            return close_row + 1

        row_lvls = _layered_order(kids,
                                  [(a, b) for (a, b) in above_edges
                                   if a in kids and b in kids])
        col_lvls = _layered_order(kids,
                                  [(a, b) for (a, b) in left_edges
                                   if a in kids and b in kids])
        if not any(col_lvls.values()):
            for k in kids:
                col_lvls[k] = 0

        # bucket kids by their row level
        by_row_lvl: Dict[int, List[str]] = defaultdict(list)
        for k in kids:
            by_row_lvl[row_lvls[k]].append(k)

        next_band_row = header_row + 1
        for lvl in sorted(by_row_lvl):
            members = sorted(by_row_lvl[lvl], key=lambda x: (col_lvls[x], x))
            band_end_row = next_band_row
            for m in members:
                k_col = base_col + col_lvls[m]
                used_cols.add(k_col)
                if _is_container(m):
                    next_after = render_container(m, next_band_row,
                                                   k_col, depth + 1)
                    band_end_row = max(band_end_row, next_after)
                else:
                    containment_tag = "#inside-clear"
                    if parent_of.get(m) == c and parent_kind.get(m) == "tpp":
                        containment_tag = "#touch-edge"
                    tag_str = fmt_tags(m)
                    out_body.append(
                        f"Row({next_band_row}) Col({k_col})  {indent}  "
                        f"{m}_in({c})   {containment_tag}{tag_str}"
                    )
                    band_end_row = max(band_end_row, next_band_row + 1)
            next_band_row = band_end_row

        close_row = next_band_row
        out_body.append(f"Row({close_row}) Col({base_col})  {indent}]")
        return close_row + 1

    # ---- top-level placement ----
    tops = kids_of(None)

    if not tops:
        for e in sorted(display_names):
            out_body.append(f"Row(1) Col(1)  {e}")
        used_cols.add(1)
    else:
        top_row_lvls = _layered_order(tops,
                                      [(a, b) for (a, b) in above_edges
                                       if a in tops and b in tops])
        top_col_lvls = _layered_order(tops,
                                      [(a, b) for (a, b) in left_edges
                                       if a in tops and b in tops])
        # If no explicit left/right between tops, give each its own col
        # (different cols, same row band) — avoids fake above/below.
        if not any(top_col_lvls.values()):
            for i, t in enumerate(sorted(tops)):
                top_col_lvls[t] = i

        by_row_lvl: Dict[int, List[str]] = defaultdict(list)
        for t in tops:
            by_row_lvl[top_row_lvls[t]].append(t)

        next_band_row = 1
        for lvl in sorted(by_row_lvl):
            members = sorted(by_row_lvl[lvl], key=lambda x: (top_col_lvls[x], x))
            band_end_row = next_band_row
            for m in members:
                col = top_col_lvls[m] + 1
                used_cols.add(col)
                if _is_container(m):
                    next_after = render_container(m, next_band_row,
                                                   col, depth=0)
                    band_end_row = max(band_end_row, next_after)
                else:
                    tag_str = fmt_tags(m)
                    out_body.append(
                        f"Row({next_band_row}) Col({col})  {m}{tag_str}"
                    )
                    band_end_row = max(band_end_row, next_band_row + 1)
            next_band_row = band_end_row

    cols_sorted = sorted(used_cols or {1})
    header = "           " + "          ".join(f"Col({c})" for c in cols_sorted)
    lines = [f"identifier: {identifier}", "Grid:", header]
    lines.extend(out_body)
    if _dropped:
        lines.append("")
        lines.append(f"# DROPPED {len(_dropped)} contradictory relation(s):")
        for d in _dropped:
            lines.append(f"#   {d}")
    return "\n".join(lines).rstrip()
