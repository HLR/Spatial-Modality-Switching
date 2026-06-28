"""
Improved single-call pruned-grid reader for LLaMA-3.1-70B (StepGame).

Key change vs run_gridunified_only.py: the live prompt ends with `Reasoning:`
(not `Answer:`), forcing the model to write out each agent's Row/Col and apply
the decision rule BEFORE emitting the JSON answer -- i.e. the 3-step coords ->
rule decomposition collapsed into ONE call. Baseline jumped straight to JSON
(~7 completion tokens, no reasoning) and scored ~70.6%.

Input: samples file with `pruned_grid` and `label`.
Backend: vLLM via run_qwen32b.lm2 (set VLLM_MODEL=...-70B... before importing).

Usage:
    VLLM_MODEL=RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8 \
    python3 run_prunedgrid_cot_70b.py <input.jsonl> <output.jsonl> [limit] [workers]
"""
import os, re, sys, json, time, threading
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(HERE, "..", "shared")
for _p in (HERE, SHARED):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import grid_pipeline as rq  # noqa: E402  (shared core: lm2, place_relations, VEC, prompts, parse_reasoning_label, ...)


def _parse_compact(g):
    """Parse a grid in EITHER 'R1 ...' compact or 'Row(1) ...' notation ->
    {(row,col): token}, maxr, maxc. Headers (C1/Col(1)) are skipped."""
    pos, maxr, maxc = {}, 0, 0
    for line in g.split("\n"):
        m = re.match(r"\s*(?:Row\((\d+)\)|R(\d+))\s+(.*)", line)
        if not m:
            continue
        rr = int(m.group(1) or m.group(2)); maxr = max(maxr, rr)
        toks = re.findall(r"[A-Za-z]+/[A-Za-z]+|[A-Za-z]+|_|-", m.group(3))
        for ci, tok in enumerate(toks, start=1):
            maxc = max(maxc, ci)
            if tok in ("_", "-"):
                continue
            pos[(rr, ci)] = tok
    return pos, maxr, maxc


def normalize_grid(g):
    """Re-render any grid (R1/C1 or Row(1)/Col(1)) into clean aligned
    Row(i)/Col(j) notation matching the few-shot examples. Drops all-empty
    rows and columns and re-indexes to consecutive 1..k, so a same-column case
    renders as a single column instead of carrying a confusing empty Col(2)
    (relative order -> the relation label is preserved)."""
    if not g:
        return g
    pos, maxr, maxc = _parse_compact(g)
    if maxr == 0 or maxc == 0:
        return g.strip()
    occ_rows = sorted({r for (r, _c) in pos})
    occ_cols = sorted({c for (_r, c) in pos})
    if not occ_rows or not occ_cols:
        return g.strip()
    rmap = {r: i + 1 for i, r in enumerate(occ_rows)}
    cmap = {c: j + 1 for j, c in enumerate(occ_cols)}
    cpos = {(rmap[r], cmap[c]): tok for (r, c), tok in pos.items()}
    nr, nc = len(occ_rows), len(occ_cols)
    w = max([len(c) for c in list(pos.values()) + ["_"]] + [4])
    hdr = "      " + " ".join(f"Col({j})".ljust(w) for j in range(1, nc + 1))
    lines = [hdr]
    for i in range(1, nr + 1):
        row = f"Row({i}) " + " ".join((cpos.get((i, j), "_")).ljust(w) for j in range(1, nc + 1))
        lines.append(row.rstrip())
    return "\n".join(lines)

lm2 = rq.lm2
timed_invoke = rq.timed_invoke
parse_reasoning_label = rq.parse_reasoning_label
_canon_rel = rq._canon_rel

GRID_FIELD = os.environ.get("GRID_FIELD", "pruned_grid")

_PREAMBLE = rq._GRID_UNIFIED_PREAMBLE
_SHOTS = rq._GRID_UNIFIED_SHOTS

# ============================================================================
# Prompt under iteration. Edit PROMPT_VERSION + the corresponding builder.
# Fully textual rules (LLaMA inverts rx<ry math), single call, reasoning lives
# entirely in the prompt.
# ============================================================================
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v3")

_V3_PREAMBLE = """You are reading a small spatial grid (a picture made of rows and columns) and must say where one agent is relative to another.

HOW TO READ THE GRID (read carefully, this is the most common mistake):
- The grid is drawn top-to-bottom: Row(1) is the TOP row, Row(2) is just under it, and so on. The LAST row is the BOTTOM.
- So an agent sitting in a SMALLER-numbered row is HIGHER UP in the picture; an agent in a LARGER-numbered row is LOWER DOWN. Higher up = ABOVE. Lower down = BELOW.
- Columns go left-to-right: Col(1) is the LEFTMOST column. A SMALLER-numbered column is further LEFT; a LARGER-numbered column is further RIGHT.
- '_' is an empty cell, ignore it. A cell written 'X/Y' means X and Y are stacked in the SAME cell (they overlap).

HOW TO PICK THE ANSWER:
First find the FIRST agent named in the question (call it X) and the SECOND agent (call it Y). Locate each one's cell.
Then ask two plain questions about X compared to Y:
  (a) Vertically: is X higher up (above), lower down (below), or in the same row?
  (b) Horizontally: is X further left, further right, or in the same column?
Now combine the two answers into ONE label:
  - same row AND same column  -> overlap
  - same row, X further left   -> left
  - same row, X further right  -> right
  - same column, X higher up   -> above
  - same column, X lower down  -> below
  - higher up AND further left  -> upper-left
  - higher up AND further right -> upper-right
  - lower down AND further left -> lower-left
  - lower down AND further right-> lower-right
IMPORTANT: if X and Y are in a different row AND a different column, the answer is ALWAYS a two-word diagonal label (upper-left, upper-right, lower-left, lower-right). Never answer just "above"/"below"/"left"/"right" in that case.
Allowed answers: left, right, above, below, upper-left, upper-right, lower-left, lower-right, overlap."""

_V3_SHOTS = """Example A
GRID:
      Col(1) Col(2)
Row(1) X      Y
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(1),Col(1) and Y is in Row(1),Col(2). Same row, and X is further left. So: left.
{"answer": "left"}

Example B
GRID:
      Col(1)
Row(1) X
Row(2) Y
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(1) (higher up) and Y is in Row(2) (lower down), same column. Higher up + same column = above.
{"answer": "above"}

Example C
GRID:
      Col(1)
Row(1) Y
Row(2) X
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(2) (lower down) and Y is in Row(1) (higher up), same column. Lower down + same column = below.
{"answer": "below"}

Example D
GRID:
      Col(1) Col(2)
Row(1) _      Y
Row(2) X      _
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(2) (lower down) and Col(1) (further left); Y is in Row(1) (higher up) and Col(2). X is lower down AND further left = lower-left.
{"answer": "lower-left"}

Example E
GRID:
      Col(1) Col(2)
Row(1) X      _
Row(2) _      Y
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(1) (higher up) and Col(1) (further left); Y is in Row(2) and Col(2). Higher up AND further left = upper-left.
{"answer": "upper-left"}

Example F
GRID:
      Col(1) Col(2)
Row(1) _      X
Row(2) Y      _
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(1) (higher up) and Col(2) (further right); Y is in Row(2) and Col(1). Higher up AND further right = upper-right.
{"answer": "upper-right"}

Example G
GRID:
      Col(1) Col(2)
Row(1) Y      _
Row(2) _      X
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(2) (lower down) and Col(2) (further right); Y is in Row(1) and Col(1). Lower down AND further right = lower-right.
{"answer": "lower-right"}

Example H
GRID:
      Col(1)
Row(1) X/Y
Question: What is the relation of the agent X to the agent Y?
Reasoning: X and Y are written in the same cell (X/Y), so they overlap.
{"answer": "overlap"}

Example I
GRID:
      Col(1) Col(2)
Row(1) _      _
Row(2) _      X
Row(3) Y      _
Question: What is the relation of the agent X to the agent Y?
Reasoning: X is in Row(2) (higher up than Row(3)) and Col(2) (further right); Y is in Row(3) and Col(1). Higher up AND further right = upper-right.
{"answer": "upper-right"}"""


_STRICT_RULES = (
    "STRICT PROCEDURE (follow exactly):\n"
    "1. Find the FIRST agent X and the SECOND agent Y from the question.\n"
    "2. Write X's cell as Row(rx),Col(cx) and Y's cell as Row(ry),Col(cy). "
    "Read them directly off the grid; do not guess.\n"
    "3. Compare rows: rx<ry means X is ABOVE; rx>ry means X is BELOW; rx==ry means SAME ROW.\n"
    "4. Compare cols: cx<cy means X is LEFT; cx>cy means X is RIGHT; cx==cy means SAME COLUMN.\n"
    "5. Combine BOTH comparisons:\n"
    "   - same row + same col  -> overlap\n"
    "   - same row, X left      -> left;   same row, X right -> right\n"
    "   - same col, X above     -> above;  same col, X below -> below\n"
    "   - DIFFERENT row AND DIFFERENT col -> a DIAGONAL label "
    "(upper-left / upper-right / lower-left / lower-right). "
    "You MUST NOT answer left/right/above/below when both the row and the column differ.\n"
    "Use 'overlap' ONLY when X and Y share the exact same cell (written X/Y).\n"
)


_V4_FALLBACK = """FALLBACK (use ONLY when the grid is missing an agent):
Sometimes the grid is incomplete and one or both agents from the question do NOT appear in it. In that case, IGNORE the grid and read the Story sentences below instead. Trace the spatial relations in the story step by step to work out where the first agent is relative to the second, then give the same kind of label. Never answer that it is impossible — always commit to one label."""


def _agents_in_question(question: str):
    ents = re.findall(r"agent (\w)", question or "")
    return ents[:2]


def _agent_missing(grid_text: str, question: str) -> bool:
    """True if either queried agent does not appear in a grid CELL (parsed via
    _parse_compact so the C1/R1 headers are never mistaken for agents)."""
    ents = _agents_in_question(question)
    if len(ents) < 2:
        return False
    pos, _, _ = _parse_compact(grid_text or "")
    present = set()
    for tok in pos.values():
        for e in str(tok).split("/"):
            present.add(e)
    return not all(e in present for e in ents)


_V4_COLRULE = """READING COLUMNS (critical, do not skip):
- An agent's column is its Col number, NOT its left-to-right order on the page. Ignore the '_' empty cells.
- Col(1) is the leftmost column. An agent in Col(2) is to the RIGHT of an agent in Col(1), even if it is printed on a higher row.
- Example trap: in
      Col(1) Col(2)
  Row(1) _    Q
  Row(2) B    _
  Q is in Col(2) so Q is to the RIGHT of B (which is in Col(1)). Q is also higher up. So Q is upper-RIGHT of B (NOT upper-left)."""

_V4_PERSP = """WHICH AGENT FIRST (critical):
- The question 'relation of X to Y' asks where X (the FIRST agent) sits relative to Y (the SECOND agent).
- Describe X's position FROM Y. If you accidentally describe Y relative to X you will get the exact opposite answer (left<->right, above<->below, upper-left<->lower-right, upper-right<->lower-left)."""


def build_cot_prompt(grid_text: str, question: str, story: str = "") -> str:
    # GRID ONLY (no story) + fully textual rules + column/perspective guards (v4).
    grid = normalize_grid(grid_text) or "(empty grid)"
    ents = re.findall(r"agent (\w)", question)
    xy = ""
    if len(ents) >= 2:
        xy = (f"(Here X={ents[0]} is the first agent, Y={ents[1]} is the second; "
              f"answer where {ents[0]} is relative to {ents[1]}.)\n")
    return (
        f"{_V3_PREAMBLE}\n\n"
        f"{_V4_COLRULE}\n\n"
        f"{_V4_PERSP}\n\n"
        f"Examples:\n{_V3_SHOTS}\n\n"
        "Now solve this one. Write ONE short Reasoning line: first say each "
        "agent's Row number and Col number, then whether the FIRST agent is "
        "higher up/lower down and further left/further right than the SECOND, "
        "then output the JSON answer on the next line.\n"
        f"GRID:\n{grid}\nQuestion: {question}\n{xy}Reasoning:"
    )


def process_sample(sample: Dict[str, Any], timeout_s: int = 890) -> Dict[str, Any]:
    lm2.reset_log()
    t0 = time.time()
    grid = sample.get(GRID_FIELD, "") or ""
    question = sample.get("question", "")
    label_gt = _canon_rel(sample.get("label", ""))
    b = lm2.log_size()
    prompt = build_cot_prompt(grid, question, sample.get("story", ""))
    raw = timed_invoke(lm2, prompt, timeout_s=timeout_s)
    calls = lm2.log_slice(b)
    pred = (parse_reasoning_label(raw) or "").lower()
    return {
        "meta": {
            "id": sample.get("id"),
            "dataset_id": sample.get("dataset_id"),
            "index": sample.get("index"),
            "k_hop": sample.get("k_hop"),
            "source": sample.get("source"),
            "label_gold": label_gt,
            "grid_field": GRID_FIELD,
        },
        "question": question,
        "grid": grid,
        "pruned_grid_cot": {
            "raw": raw,
            "predicted": pred,
            "correct": (pred == label_gt),
            "usage": lm2.summarize(calls),
        },
    }


def _load_done(path):
    if not os.path.exists(path):
        return set()
    text = open(path, encoding="utf-8").read()
    dec = json.JSONDecoder(); i, n, done = 0, len(text), set()
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        sid = obj.get("meta", {}).get("id")
        if sid is not None:
            done.add(sid)
        i = end
    return done


def run(inp, out, limit=None, workers=12, timeout_s=890):
    done_ids = _load_done(out)
    samples = []
    with open(inp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("id") in done_ids:
                continue
            samples.append(d)
            if limit is not None and len(samples) >= limit:
                break
    print(f"  processing {len(samples)} (skipped {len(done_ids)}) workers={workers} GRID_FIELD={GRID_FIELD}")
    lock = threading.Lock(); done = 0; total = len(samples)

    def worker(s):
        try:
            return process_sample(s, timeout_s=timeout_s)
        except Exception as e:
            return {"error": str(e), "meta": {"id": s.get("id"), "k_hop": s.get("k_hop"),
                                              "dataset_id": s.get("dataset_id")}}

    with open(out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, s): s for s in samples}
        for fut in as_completed(futs):
            rep = fut.result()
            with lock:
                fout.write(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
                fout.flush(); done += 1
                if done % 25 == 0 or done == total:
                    print(f"  done {done}/{total}")
    print(f"wrote {done} -> {out}")


if __name__ == "__main__":
    inp = sys.argv[1]
    out = sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    wks = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    print(f"backend=vLLM model={rq.VLLM_MODEL} temp={rq.VLLM_TEMPERATURE}")
    run(inp, out, limit=lim, workers=wks)
