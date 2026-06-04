"""
Basic 0-shot SINGLE-CALL relation extraction vs my method (line-by-line), on the
SAME 250 samples (25/hop, seed 0), SAME model (live Qwen3-32B at :8016), SAME GT
(regex sentence_to_relation), SAME F1 metric. One LM call per record for baseline.
"""
import os, sys, re, json, random, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, "/home/ubuntu/stepgame/stepgame_release")
sys.path.insert(0, "/home/ubuntu/stepgame/SpatialLM-StepGame")
import grid_pipeline as rq
from sentence_to_relation import sentence_to_relation as S2R

lm2 = rq.lm2; timed_invoke = rq.timed_invoke
WORKERS = int(os.environ.get("WORKERS", "8"))
N_PER_HOP = int(os.environ.get("N_PER_HOP", "25"))
SRC = "/home/ubuntu/stepgame/overnight_smoke/relext_v3_5k_out.jsonl"

NORM = {"upperleft":"upper-left","upperright":"upper-right","lowerleft":"lower-left","lowerright":"lower-right",
        "over":"above","above":"above","under":"below","below":"below","left":"left","right":"right","overlap":"overlap"}
INV = {"left":"right","right":"left","above":"below","below":"above","upper-left":"lower-right",
       "lower-right":"upper-left","upper-right":"lower-left","lower-left":"upper-right","overlap":"overlap"}
def nrel2(r):
    r = (r or "").strip().lower().replace("_","-")
    return {"upperleft":"upper-left","upperright":"upper-right","lowerleft":"lower-left",
            "lowerright":"lower-right","over":"above","under":"below"}.get(r.replace("-",""), r)
def rx_sentence(s):
    s = s.strip()
    if not s.endswith('.'): s += '.'
    for pat, repl in S2R.items():
        if "_query_" in repl: continue
        try: m = re.fullmatch(pat, s)
        except re.error: continue
        if m:
            p = m.expand(repl).split("_")
            if len(p) == 3: return (p[0].upper(), NORM.get(p[1], p[1]), p[2].upper())
    return None
def regex_gt(sents): return [r for s in (sents or []) if (r := rx_sentence(s))]
def canon(t):
    h, r, ta = t; return (h, r, ta) if h <= ta else (ta, INV.get(r, r), h)
def to_trips(rels):
    out = []
    for t in rels or []:
        if isinstance(t, (list, tuple)) and len(t) == 3: h, r, ta = t
        elif isinstance(t, dict): h, r, ta = t.get("head",""), t.get("relation",""), t.get("tail","")
        else: continue
        h = str(h).strip().upper(); ta = str(ta).strip().upper(); r = nrel2(r)
        if re.fullmatch(r"[A-Z]", h) and re.fullmatch(r"[A-Z]", ta): out.append((h, r, ta))
    return out

# ---------- basic 0-shot single-call prompt ----------
ZS_PROMPT = """You are given a short story describing spatial relations between single-letter agents.
Extract EVERY stated spatial relation as a triple (head, relation, tail) meaning "head is <relation> of tail".
Allowed relation labels (use exactly these): left, right, above, below, upper-left, upper-right, lower-left, lower-right, overlap.
Output ONLY a JSON array, e.g. [{{"head": "A", "relation": "left", "tail": "B"}}].

Story:
{story}
"""
def parse_zs(raw):
    if not raw: return []
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m: return []
    try: return to_trips(json.loads(m.group(0)))
    except Exception: return []

def iter_concat(path):
    t = open(path).read(); dec = json.JSONDecoder(); i, n = 0, len(t)
    while i < n:
        while i < n and t[i].isspace(): i += 1
        if i >= n: break
        try: o, e = dec.raw_decode(t, i)
        except: break
        yield o; i = e

# ---------- sample 25/hop ----------
byhop = defaultdict(list)
for o in iter_concat(SRC):
    byhop[int(o["meta"]["k_hop"])].append(o)
rng = random.Random(0)
samples = []
for h in sorted(byhop):
    b = byhop[h][:]; rng.shuffle(b); samples.extend(b[:N_PER_HOP])
print(f"sampled {len(samples)} ({N_PER_HOP}/hop) | model={rq.VLLM_MODEL} workers={WORKERS}", flush=True)

def process(o):
    sents = o["story_sentences"]
    story = " ".join(s if s.strip().endswith((".","!","?")) else s.strip()+"." for s in sents)
    gt = regex_gt(sents)
    # baseline: ONE call
    raw = timed_invoke(lm2, ZS_PROMPT.format(story=story), timeout_s=300)
    zs = parse_zs(raw)
    # my method: line-by-line multi-call
    try: mm = to_trips(rq.extract_relations_with_sources(story).get("relations", []))
    except Exception: mm = []
    return {"k": int(o["meta"]["k_hop"]), "gt": gt, "zs": zs, "mm": mm}

results = []
lock = threading.Lock()
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(process, o) for o in samples]
    done = 0
    for fu in as_completed(futs):
        results.append(fu.result()); done += 1
        if done % 25 == 0: print(f"  {done}/{len(samples)}", flush=True)

def f1(key, lenient):
    tp = fp = fn = 0; byh = defaultdict(lambda: [0,0,0])
    for r in results:
        P, G = r[key], r["gt"]
        if lenient: Ps, Gs = {canon(t) for t in P}, {canon(t) for t in G}
        else: Ps, Gs = set(P), set(G)
        tp += len(Ps & Gs); fp += len(Ps - Gs); fn += len(Gs - Ps)
    p = tp/(tp+fp) if tp+fp else 0; rr = tp/(tp+fn) if tp+fn else 0
    return p, rr, (2*p*rr/(p+rr) if p+rr else 0)

print(f"\n=== Relation-extraction F1 vs regex-GT (Qwen3-32B, n={len(results)}, 25/hop) ===")
print(f"{'method':<28}{'P':>7}{'R':>7}{'F1':>7}")
for name, key in [("Basic 0-shot (1 call/rec)", "zs"), ("My method (line-by-line)", "mm")]:
    for ev in (False, True):
        p, rr, ff = f1(key, ev)
        print(f"{name+(' [lenient]' if ev else ' [strict] '):<28}{p:>7.3f}{rr:>7.3f}{ff:>7.3f}")
out = "/home/ubuntu/stepgame/overnight_smoke/relext_0shot_vs_method.json"
json.dump({"n": len(results),
           "zs_lenient": f1("zs", True), "zs_strict": f1("zs", False),
           "mm_lenient": f1("mm", True), "mm_strict": f1("mm", False)},
          open(out, "w"), indent=2)
print(f"\nsaved {out}")
