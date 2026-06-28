"""
NO-EXTRACTION-CHANGE grid construction v2: path-composition.

Reuses the ORIGINAL predicted_relations. Instead of greedy whole-graph
place_relations (which drops agents in other components and picks bad spanning
trees), we compose the relation vector along the shortest path between the two
QUERIED agents and render a minimal, clean pruned grid of just those two.

Falls back to greedy place_relations only when the two agents are not connected
by any path (disconnected graph -> genuinely missing relation).

No LM, no re-extraction. Construction only.

Usage: python3 run_gridrebuild_pathcomp.py <input.jsonl> <output.jsonl> [limit]
"""
import os, re, sys, json
from collections import deque, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(HERE, "..", "shared")
for _p in (HERE, SHARED):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import grid_pipeline as rq  # noqa: E402  (shared core: lm2, place_relations, VEC, prompts, parse_reasoning_label, ...)

VEC = rq.VEC  # label -> (dx, dy); dx>0 right, dy>0 above


def clean_rels(rels):
    pd = {}
    for r in rels:
        if r["head"] == r["tail"]:
            continue
        if r["relation"] != "overlap":
            pd.setdefault(frozenset([r["head"], r["tail"]]), set()).add(r["relation"])
    out, seen = [], set()
    for r in rels:
        if r["head"] == r["tail"]:
            continue
        if r["relation"] == "overlap" and frozenset([r["head"], r["tail"]]) in pd:
            continue
        k = (r["head"], r["relation"], r["tail"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def path_offset(rels, a, b):
    """Vector from b to a (so a relative to b = this), via BFS over relation
    edges. Returns (dx, dy) or None if disconnected."""
    g = defaultdict(list)
    for r in rels:
        if r["relation"] not in VEC:
            continue
        dx, dy = VEC[r["relation"]]
        g[r["tail"]].append((r["head"], dx, dy))   # head = tail + vec
        g[r["head"]].append((r["tail"], -dx, -dy))
    if a == b:
        return (0, 0)
    seen = {a: (0, 0)}
    q = deque([a])
    while q:
        u = q.popleft()
        for v, dx, dy in g[u]:
            if v not in seen:
                seen[v] = (seen[u][0] + dx, seen[u][1] + dy)
                q.append(v)
    if b not in seen:
        return None
    bx, by = seen[b]            # vector a->b
    return (-bx, -by)           # a relative to b


def render_two(a, b, dx, dy):
    """Render a minimal pruned grid with b at origin and a offset by (dx,dy).
    dy>0 => a is above b (smaller row). dx>0 => a further right (larger col)."""
    # rows: smaller row index = higher = larger dy. Put the higher one in row 1.
    ay = -dy  # row coordinate (up = negative -> will sort to top)
    by = 0
    ax = dx
    bx = 0
    pos = {a: (ay, ax), b: (by, bx)}
    rows = sorted({ay, by})
    cols = sorted({ax, bx})
    rmap = {r: i + 1 for i, r in enumerate(rows)}
    cmap = {c: j + 1 for j, c in enumerate(cols)}
    cell = {}
    for sym, (ry, cx) in pos.items():
        key = (rmap[ry], cmap[cx])
        cell[key] = (cell.get(key, "") + "/" + sym).lstrip("/")
    nr, nc = len(rows), len(cols)
    w = max([len(v) for v in cell.values()] + [4])
    hdr = "      " + " ".join(f"Col({j})".ljust(w) for j in range(1, nc + 1))
    lines = [hdr]
    for i in range(1, nr + 1):
        lines.append((f"Row({i}) " + " ".join(cell.get((i, j), "_").ljust(w)
                      for j in range(1, nc + 1))).rstrip())
    return "\n".join(lines)


def build(sample):
    rels = clean_rels(sample.get("predicted_relations") or [])
    q = sample.get("question", "")
    ents = re.findall(r"agent (\w)", q)
    a = ents[0] if len(ents) >= 1 else ""
    b = ents[1] if len(ents) >= 2 else ""
    grid = ""
    method = "pathcomp"
    if a and b:
        off = path_offset(rels, a, b)
        if off is not None:
            grid = render_two(a, b, off[0], off[1])
        else:
            # disconnected: fall back to greedy whole-graph placement
            coords = rq.place_relations(rels)
            grid = rq.render_pruned_grid_str(coords, (a, b)) if coords else ""
            grid = rq.normalize_pruned_grid(grid) if grid else ""
            method = "greedy_fallback"
    return {
        "id": sample.get("id"), "dataset_id": sample.get("dataset_id"),
        "index": sample.get("index"), "k_hop": sample.get("k_hop"),
        "source": sample.get("source"), "label": sample.get("label"),
        "story": sample.get("story", ""), "question": q,
        "predicted_relations": rels, "pruned_grid": grid, "build_method": method,
    }


def main():
    inp, out = sys.argv[1], sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    n = 0
    with open(inp, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as fo:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fo.write(json.dumps(build(json.loads(line)), ensure_ascii=False) + "\n")
            n += 1
            if lim and n >= lim:
                break
    print(f"built {n} grids -> {out}")


if __name__ == "__main__":
    main()
