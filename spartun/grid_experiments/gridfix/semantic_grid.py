"""
Semantic grid format from the README — the "improved grid" target.

Concrete shape (matches the README's worked example):

    ROW 1
      COL 1:
        [block BBB]  #dc(block AAA), #far(block AAA)
          - medium black square_in(block BBB)
              #inside-clear
          - [block CCC_in(block BBB)]
              - medium blue square_in(block CCC)
                  #inside-clear
              - medium black square_in(block CCC)
                  #inside-clear

    ROW 2
      COL 1:
        [block AAA]  #dc(block BBB), #far(block BBB)
          - medium yellow square_in(block AAA)
              #inside-clear, #touching: medium blue square, #ec(medium blue square)
          - medium blue square_in(block AAA)
              #inside-clear, #touching: medium yellow square, #ec(medium yellow square)

    RELATIONS:
      Boxes:
        - block BBB ABOVE block AAA
        - block AAA DC block BBB
        - block AAA FAR block BBB
      Containment:
        - block CCC NTPP block BBB
        - block AAA NTPPI medium yellow square
        - block AAA NTPPI medium blue square
        - block BBB NTPPI medium black square
        - block BBB NTPPI block CCC
        - block CCC NTPPI medium blue square
        - block CCC NTPPI medium black square
      Object relations:
        - medium yellow square EC medium blue square
        - medium yellow square TOUCHING medium blue square

Layout rules:

  * Top-level containers (and any free-standing objects) are placed into
    ROW bands and COL slots that come ONLY from explicit above/below /
    left/right relations between them. Containers with no directional
    relation between them share the same ROW band AND the same COL slot
    (they just appear in sequence under that COL).
  * Inside each container, contents are grouped the same way: ROW bands
    by explicit above/below edges, COL slots by explicit left/right edges.
    Unrelated contents share the same row and column — no layout leakage.
  * Nested containers appear as  `- [box Y_in(box X)]`  inside their parent
    and their own contents are indented under them.
  * Tags on container header lines apply at the box level.
  * Containment markers go on each entity's indented tag line
    (`#inside-clear` / `#touch-edge`), and may be followed by
    `#touching: Y`, `#ec(Y)`, etc.

Public function:

    build_semantic_grid(identifier, relations, objects_info) -> str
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


def _display(obj_id: str, objects_info: Dict[str, Any]) -> str:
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
_TAG_RELS = {"dc", "ec", "po", "near", "far", "behind", "front",
             "above", "below", "left", "right"}

_REL_PRETTY = {
    "above": "ABOVE", "below": "BELOW",
    "left": "LEFT", "right": "RIGHT",
    "north": "ABOVE", "south": "BELOW",
    "east": "RIGHT", "west": "LEFT",
    "dc": "DC", "ec": "EC", "po": "PO",
    "near": "NEAR", "far": "FAR",
    "behind": "BEHIND", "front": "FRONT",
    "ntpp": "NTPP", "tpp": "TPP",
    "ntppi": "NTPPI", "tppi": "TPPI",
}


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
    """edges (a,b): a should come strictly before b (smaller index).
    Nodes not in any edge stay at level 0 → share the same band."""
    nodes_set = set(nodes)
    rev: Dict[str, Set[str]] = defaultdict(set)
    for a, b in edges:
        if a in nodes_set and b in nodes_set and a != b:
            rev[b].add(a)
    level = {n: 0 for n in nodes}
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

def build_semantic_grid(identifier: str,
                        relations: List[Dict[str, Any]],
                        objects_info: Dict[str, Any]) -> str:
    triples = _triples_from(relations)
    if not triples:
        return (f"identifier: {identifier}\n"
                f"(no relations)\n\nRELATIONS:\n  (none)")

    # display-name space
    raw_names: Set[str] = set()
    for h, _, t in triples:
        raw_names.add(h)
        raw_names.add(t)
    name = {n: _display(n, objects_info) for n in raw_names}
    display: List[str] = sorted(set(name.values()))

    # buckets
    parent_of: Dict[str, Optional[str]] = {d: None for d in display}
    containment_kind: Dict[str, str] = {}  # entity -> "tpp" or "ntpp"
    above_edges: List[Tuple[str, str]] = []
    left_edges: List[Tuple[str, str]] = []
    tag_lines: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    # entity name -> set of touching partners
    touching: Dict[str, Set[str]] = defaultdict(set)

    # box-level (container header) tags: container -> list of (tag, target)
    box_tags: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    # explicit RELATIONS lines, grouped
    rel_boxes: List[str] = []
    rel_contain: List[str] = []
    rel_obj: List[str] = []

    for h, rel, t in triples:
        H, T = name[h], name[t]
        H_is_box = _is_container(H)
        T_is_box = _is_container(T)

        if rel in _CONTAIN_FWD:
            parent_of[H] = T
            containment_kind[H] = rel
            rel_contain.append(f"  - {H} {_REL_PRETTY[rel]} {T}")
        elif rel in _CONTAIN_INV:
            parent_of[T] = H
            containment_kind[T] = _CONTAIN_INV[rel]
            rel_contain.append(f"  - {H} {_REL_PRETTY[rel]} {T}")

        elif rel in _DIRECT_ROW:
            if _DIRECT_ROW[rel] > 0:
                above_edges.append((H, T))
            else:
                above_edges.append((T, H))
            line = f"  - {H} {_REL_PRETTY[rel]} {T}"
            (rel_boxes if (H_is_box and T_is_box) else rel_obj).append(line)
            # box-level tag emission (so prompts that look at #tags pick this up)
            inv_rel = {"above":"below","below":"above","north":"south","south":"north"}[rel]
            if H_is_box and T_is_box:
                box_tags[H].append((rel, T))
                box_tags[T].append((inv_rel, H))  # bidirectional
            elif H_is_box:
                box_tags[H].append((rel, T))
            elif T_is_box:
                tag_lines[H].append((rel, T))
        elif rel in _DIRECT_COL:
            if _DIRECT_COL[rel] > 0:
                left_edges.append((H, T))
            else:
                left_edges.append((T, H))
            line = f"  - {H} {_REL_PRETTY[rel]} {T}"
            (rel_boxes if (H_is_box and T_is_box) else rel_obj).append(line)
            inv_rel = {"left":"right","right":"left","east":"west","west":"east"}[rel]
            if H_is_box and T_is_box:
                box_tags[H].append((rel, T))
                box_tags[T].append((inv_rel, H))  # bidirectional
            elif H_is_box:
                box_tags[H].append((rel, T))
            elif T_is_box:
                tag_lines[H].append((rel, T))

        elif rel == "ec":
            touching[H].add(T)
            touching[T].add(H)
            tag_lines[H].append(("ec", T))
            tag_lines[T].append(("ec", H))
            line = f"  - {H} EC {T}"
            (rel_boxes if (H_is_box and T_is_box) else rel_obj).append(line)
            rel_obj.append(f"  - {H} TOUCHING {T}")

        elif rel in ("touching", "touches"):
            touching[H].add(T)
            touching[T].add(H)
            rel_obj.append(f"  - {H} TOUCHING {T}")

        elif rel in _TAG_RELS:
            # box-level if either side is a container
            if H_is_box:
                box_tags[H].append((rel, T))
            else:
                tag_lines[H].append((rel, T))
            line = f"  - {H} {_REL_PRETTY[rel]} {T}"
            (rel_boxes if (H_is_box and T_is_box) else rel_obj).append(line)
            # symmetric mirror so the box on the other side ALSO carries the
            # tag (matches README example: AAA #dc(BBB) + BBB #dc(AAA))
            if rel in ("dc", "po", "near", "far"):
                if T_is_box:
                    box_tags[T].append((rel, H))
                else:
                    tag_lines[T].append((rel, H))
            # inverse mirror for ec (symmetric), behind ↔ front
            elif rel == "ec":
                if T_is_box:
                    box_tags[T].append((rel, H))
                else:
                    tag_lines[T].append((rel, H))
            elif rel in ("behind", "front"):
                inv = "front" if rel == "behind" else "behind"
                if T_is_box:
                    box_tags[T].append((inv, H))
                else:
                    tag_lines[T].append((inv, H))

    # ---- containment inferences for the RELATIONS block (every nesting → ntppi/tppi) ----
    for child, parent in parent_of.items():
        if parent is None:
            continue
        kind = containment_kind.get(child, "ntpp")
        rel_contain.append(f"  - {parent} {_REL_PRETTY[kind+'i']} {child}")

    # ---- children map ----
    children_of: Dict[Optional[str], List[str]] = defaultdict(list)
    for d in display:
        children_of[parent_of[d]].append(d)
    for k in children_of:
        children_of[k].sort()

    # ---- layout assignment: rows / cols ----
    # For each set of siblings (children of the same parent), compute the
    # ROW level and COL level using the explicit above/left edges between
    # those siblings only.
    sibling_rowcol: Dict[Tuple[Optional[str], str], Tuple[int, int]] = {}

    def _assign_layout(siblings: List[str]) -> Tuple[Dict[str, int],
                                                     Dict[str, int]]:
        row_lvl = _layered_order(siblings,
                                 [(a, b) for (a, b) in above_edges
                                  if a in siblings and b in siblings])
        col_lvl = _layered_order(siblings,
                                 [(a, b) for (a, b) in left_edges
                                  if a in siblings and b in siblings])
        return row_lvl, col_lvl

    # ---- render ----
    out_lines: List[str] = [f"identifier: {identifier}"]

    def _fmt_box_tags(box: str) -> str:
        tags = box_tags.get(box, [])
        seen = set(); uniq = []
        for kv in tags:
            if kv in seen: continue
            seen.add(kv); uniq.append(kv)
        if not uniq:
            return ""
        return "  " + ", ".join(f"#{k}({v})" for k, v in uniq)

    def _fmt_entity_tag_line(ent: str) -> str:
        """Build the indented tag line under `- <ent>_in(<container>)`."""
        bits: List[str] = []
        kind = containment_kind.get(ent)
        if kind == "tpp":
            bits.append("#touch-edge")
        else:
            bits.append("#inside-clear")
        # other tags (dc, ec, po, near, far, behind, front)
        seen = set()
        for (k, v) in tag_lines.get(ent, []):
            if (k, v) in seen: continue
            seen.add((k, v))
            bits.append(f"#{k}({v})")
        if touching.get(ent):
            bits.append("#touching: " + ", ".join(sorted(touching[ent])))
        return ", ".join(bits)

    def _render_container(box: str, indent: str):
        """Render `[box X] ...` and its contents, given a base indent that
        ends with the COL column. The header line is emitted at `indent`,
        contents are indented one extra level."""
        out_lines.append(f"{indent}[{box}]{_fmt_box_tags(box)}")
        kids = children_of.get(box, [])
        if not kids:
            return
        row_lvl, col_lvl = _assign_layout(kids)
        # ALL kids on level 0,0 → no nested ROW/COL bands needed; flat.
        rows_used = sorted({row_lvl[k] for k in kids})
        cols_used = sorted({col_lvl[k] for k in kids})
        multi_row = len(rows_used) > 1
        multi_col = len(cols_used) > 1
        kid_indent_flat = indent + "  "
        if not multi_row and not multi_col:
            # flat list of children under the container
            for k in sorted(kids, key=lambda x: x.lower()):
                _render_child(k, kid_indent_flat)
            return

        # group by row then col
        by_rc: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        for k in kids:
            by_rc[(row_lvl[k], col_lvl[k])].append(k)
        for rN, r in enumerate(rows_used, start=1):
            out_lines.append(f"{indent}  ROW {rN}")
            cols_in_row = sorted({col_lvl[k] for k in kids if row_lvl[k] == r})
            for cN_idx, c in enumerate(cols_in_row, start=1):
                # all cols in this row indexed from 1
                col_indent = indent + "    "
                if multi_col:
                    out_lines.append(f"{col_indent}COL {cN_idx}:")
                    item_indent = col_indent + "  "
                else:
                    item_indent = col_indent
                for k in sorted(by_rc.get((r, c), []), key=lambda x: x.lower()):
                    _render_child(k, item_indent)

    def _render_child(k: str, indent: str):
        if _is_container(k):
            parent = parent_of.get(k)
            header = f"{indent}- [{k}_in({parent})]" if parent else f"{indent}- [{k}]"
            box_tag_str = _fmt_box_tags(k)
            if box_tag_str:
                header += box_tag_str
            out_lines.append(header)
            # nested contents
            kids2 = children_of.get(k, [])
            row_lvl2, col_lvl2 = _assign_layout(kids2)
            rows_used = sorted({row_lvl2[x] for x in kids2})
            cols_used = sorted({col_lvl2[x] for x in kids2})
            multi_row = len(rows_used) > 1
            multi_col = len(cols_used) > 1
            inner_indent = indent + "    "
            if not multi_row and not multi_col:
                for k2 in sorted(kids2, key=lambda x: x.lower()):
                    _render_child(k2, inner_indent)
                return
            for rN, r in enumerate(rows_used, start=1):
                out_lines.append(f"{indent}  ROW {rN}")
                cols_in_row = sorted({col_lvl2[x] for x in kids2 if row_lvl2[x] == r})
                for cN_idx, c in enumerate(cols_in_row, start=1):
                    col_indent = indent + "    "
                    if multi_col:
                        out_lines.append(f"{col_indent}COL {cN_idx}:")
                        item_indent = col_indent + "  "
                    else:
                        item_indent = col_indent
                    for k2 in sorted([x for x in kids2 if row_lvl2[x]==r and col_lvl2[x]==c], key=lambda x: x.lower()):
                        _render_child(k2, item_indent)
        else:
            parent = parent_of.get(k)
            head = f"{indent}- {k}_in({parent})" if parent else f"{indent}- {k}"
            out_lines.append(head)
            out_lines.append(f"{indent}    {_fmt_entity_tag_line(k)}")

    # ---- top-level layout ----
    tops = children_of.get(None, [])
    if not tops:
        out_lines.append("(no top-level containers or objects)")
    else:
        row_lvl, col_lvl = _assign_layout(tops)
        rows_used = sorted({row_lvl[k] for k in tops})
        cols_used = sorted({col_lvl[k] for k in tops})
        multi_row = len(rows_used) > 1
        multi_col = len(cols_used) > 1
        for rN, r in enumerate(rows_used, start=1):
            if multi_row:
                out_lines.append(f"ROW {rN}")
            cols_in_row = sorted({col_lvl[k] for k in tops if row_lvl[k] == r})
            for cN_idx, c in enumerate(cols_in_row, start=1):
                # COL label always shown for top level when multi_col or multi_row
                if multi_row or multi_col:
                    col_indent = "  "
                    out_lines.append(f"{col_indent}COL {cN_idx}:")
                    container_indent = col_indent + "  "
                else:
                    container_indent = ""
                members = [k for k in tops if row_lvl[k] == r and col_lvl[k] == c]
                for m in sorted(members, key=lambda x: x.lower()):
                    if _is_container(m):
                        _render_container(m, container_indent)
                    else:
                        out_lines.append(f"{container_indent}- {m}")
                        out_lines.append(f"{container_indent}    {_fmt_entity_tag_line(m)}")
                out_lines.append("")  # blank line between cols/rows

    # ---- RELATIONS block ----
    def _dedupe(lst: List[str]) -> List[str]:
        seen = set(); out = []
        for x in lst:
            if x in seen: continue
            seen.add(x); out.append(x)
        return out

    rel_boxes_u = _dedupe(rel_boxes)
    rel_contain_u = _dedupe(rel_contain)
    rel_obj_u = _dedupe(rel_obj)

    out_lines.append("RELATIONS:")
    if rel_boxes_u:
        out_lines.append("  Boxes:")
        out_lines.extend("  " + r for r in rel_boxes_u)
    if rel_contain_u:
        out_lines.append("  Containment:")
        out_lines.extend("  " + r for r in rel_contain_u)
    if rel_obj_u:
        out_lines.append("  Object relations:")
        out_lines.extend("  " + r for r in rel_obj_u)
    if not (rel_boxes_u or rel_contain_u or rel_obj_u):
        out_lines.append("  (none)")

    # ----- container-pair summary -----
    # For each ordered pair of containers A → B, collect every label that
    # holds from A's perspective. Boxes often carry 3-4 labels at once
    # (#above, #behind, #dc, #far) — listing them grouped per pair makes
    # it easier for the model to enumerate ALL of them. This is a pure
    # presentation transform of box_tags, no new info.
    container_ids = sorted([d for d in display
                            if d in box_tags or any(d in t for tags in box_tags.values() for _, t in tags)])
    # Just use box_tags directly: keys are containers
    pair_labels: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for src, kvs in box_tags.items():
        for rel, tgt in kvs:
            pair_labels[(src, tgt)].append(rel.upper())
    if pair_labels:
        out_lines.append("")
        out_lines.append("CONTAINER-PAIR SUMMARY  "
                          "(every label that holds for source vs target,"
                          " plus all contents of source vs all contents of target):")
        seen_pairs = set()
        for (s, t), labs in sorted(pair_labels.items()):
            if (s, t) in seen_pairs: continue
            seen_pairs.add((s, t))
            uniq = []
            for L in labs:
                if L not in uniq: uniq.append(L)
            out_lines.append(f"  {s}  →  {t}:  {', '.join(uniq)}")

    return "\n".join(out_lines).rstrip()


# ---------------------------------------------------------------------------
# Parser counterpart (kept for round-trip diagnostics).
# ---------------------------------------------------------------------------

def parse_semantic_relations_block(text: str) -> List[Dict[str, str]]:
    """Extract relation triples from the RELATIONS block of a semantic grid."""
    import re
    out: List[Dict[str, str]] = []
    in_block = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("relations:"):
            in_block = True
            continue
        if not in_block:
            continue
        # subheader lines like "Boxes:", "Containment:", "Object relations:" are skipped
        if stripped.endswith(":") and not stripped.startswith("-"):
            continue
        if not stripped or not stripped.startswith("-"):
            continue
        body = stripped[1:].strip()
        parts = body.split()
        rel_idx = -1
        for i, p in enumerate(parts):
            if p.upper() in {"ABOVE", "BELOW", "LEFT", "RIGHT", "DC", "EC", "PO",
                             "NEAR", "FAR", "BEHIND", "FRONT",
                             "NTPP", "TPP", "NTPPI", "TPPI", "TOUCHING"}:
                rel_idx = i
                break
        if rel_idx < 0:
            continue
        head = " ".join(parts[:rel_idx]).strip()
        rel = parts[rel_idx].lower()
        tail = " ".join(parts[rel_idx + 1:]).strip()
        if rel == "touching":
            rel = "ec"
        if head and tail:
            out.append({"head": head, "relation": rel, "tail": tail})
    return out
