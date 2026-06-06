#!/usr/bin/env python3
"""
Whole-story relation extractor v5 — refines v4 (best: 0.810/0.686).

v4 error analysis (Llama 70B, 173): remaining loss = 194 naming-only (coref-pass
territory), 133 truly-missing (RECALL, mostly containment of multi-content
boxes + per-instance directionals), and some FPs from generic placeholder names
("thing", "object").

v5 keeps everything in v4 and adds RECALL + anti-placeholder pressure:
  - explicit COVERAGE re-scan: every object in a container gets its own
    containment triple (N objects in one box -> N triples); every stated
    direction/touch/proximity captured; per-instance when multiple numbered
    instances are involved.
  - NEVER use a bare placeholder ("thing/object/shape") as head/tail — always
    the full size+colour+type name.
Still pure prompting (no regex / no objects_info / no coref pass here).
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, "/home/ubuntu/spartun")
import extract_relations_pipeline as P
import baseline_relation_extraction as B


PROMPT_V7 = r"""You are a meticulous spatial-relation extractor. Read the ENTIRE story and
output EVERY spatial/topological relation it expresses. Be exhaustive: list every
relation the story states; do NOT summarize, and do NOT stop early.

════════════════════════════════════════
ALLOWED RELATIONS (use ONLY these tokens):
  above, below, left, right, front, behind,
  near, far, dc, ec, po, tpp, ntpp, tppi, ntppi
COMPASS: west=left east=right north=above south=below  | over=above under=below
"in front of"=front  behind=behind  | near/close=near  far/"far away"=far
touching/touches=ec   overlapping=po   disconnected/separate=dc
(use ec ONLY when touching is literally stated; never infer it from a direction)
A sentence can express SEVERAL relations — emit one triple per relation
(e.g. "west of and touching" -> a left triple AND an ec triple).

CONTAINMENT — #1 error source.
DEFAULT IS "NOT TOUCHING". "in / inside / within / contains / has / holds":
    "X is in / inside / within Y"   -> X ntpp  Y     (small object is head)
    "Y has / contains / holds X"    -> Y ntppi X     (container is head)
Use TOUCHING tokens ONLY when touching/covering is EXPLICIT:
    "X inside and touching Y" / "X covered by Y" -> X tpp  Y
    "Y covers X"                                 -> Y tppi X
  "i" suffix = CONTAINER is head; "n" = NOT touching. When unsure -> NOT touching.
  Keep head/tail in the stated order; don't emit the inverse unless both stated.

★ COVERAGE (do this before you finish — it is where most points are lost):
  1. For EVERY object the story places inside a box/block, emit its containment
     triple — if one container holds several objects, emit ONE triple PER object
     (do not merge or skip any).
  2. Capture EVERY stated direction / touch / proximity fact, sentence by sentence.
  3. If a fact involves an object that has multiple numbered instances, emit a
     triple for EACH instance the sentence applies to.

ENTITY NAMES (derive yourself from the story text):
  Shortest unambiguous name ("box one", "block AAA", "medium orange apple");
  strip "named.../which.../that.../with..." clauses.
  NEVER output a bare placeholder like "thing", "object", or "shape" as a
  head/tail — always use the full size+colour+type description.
  NUMBERING — be CONSERVATIVE:
   • DEFAULT: bare name, NO number.
   • Add "number one / number two / ..." ONLY when the story distinguishes
     instances with explicit words ("another", "the other", "first/second/third",
     "number K"); number by first appearance, and then the first also becomes
     "number one". A description appearing only ONCE is NEVER numbered.
  Resolve "it"/"this box"/"that object" to the most recent matching object.

════════════════════════════════════════
EXAMPLE A (one box, THREE contents -> three containment triples; singles stay bare):
STORY: There is a box called one. A medium red circle is inside and touching
box one. Box one also contains a medium blue circle and a medium green circle.
The blue circle is above the green circle.
OUTPUT:
{"relations":[
   {"head":"medium red circle","relation":"tpp","tail":"box one"},
   {"head":"box one","relation":"ntppi","tail":"medium blue circle"},
   {"head":"box one","relation":"ntppi","tail":"medium green circle"},
   {"head":"medium blue circle","relation":"above","tail":"medium green circle"}
]}

EXAMPLE B (numbering only via "another"; covers=tppi; contains=ntppi):
STORY: There is a block called AAA that contains a medium yellow square. Another
medium yellow square is above the first one, and block AAA covers this second square.
OUTPUT:
{"relations":[
   {"head":"block AAA","relation":"ntppi","tail":"medium yellow square number one"},
   {"head":"medium yellow square number two","relation":"above","tail":"medium yellow square number one"},
   {"head":"block AAA","relation":"tppi","tail":"medium yellow square number two"}
]}

EXAMPLE C (compass+touch=two triples; dc):
STORY: The medium green triangle is west of and touching the medium orange
triangle. The medium green triangle is disconnected from a small purple star.
OUTPUT:
{"relations":[
   {"head":"medium green triangle","relation":"left","tail":"medium orange triangle"},
   {"head":"medium green triangle","relation":"ec","tail":"medium orange triangle"},
   {"head":"medium green triangle","relation":"dc","tail":"small purple star"}
]}

════════════════════════════════════════
NOW THIS STORY. Output valid JSON ONLY (no code fences, no prose): a single
object with ONE key "relations". Be exhaustive (run the COVERAGE check). If no
relation exists, return {"relations": []}.

STORY:
{STORY}

Return JSON with key: relations.
"""


def run_one(item, model):
    story = B.get_story_text(item)
    prompt = PROMPT_V7.replace("{STORY}", story)
    raw, usage = P.call_vllm(prompt, model=model, temperature=0.0, max_tokens=14000,
                             return_usage=True)
    out = dict(item)
    out["predicted_relations_v7"] = B.parse_relations(raw)
    out["_v7_raw"] = raw; out["_v7_model"] = model
    out["_v7_prompt_tokens"] = usage.get("prompt_tokens")
    out["_v7_completion_tokens"] = usage.get("completion_tokens")
    out["_v7_total_tokens"] = usage.get("total_tokens")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--vllm-model", required=True)
    ap.add_argument("--vllm-base-url", default="http://localhost:8016/v1")
    ap.add_argument("--parallel", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    P.VLLM_BASE_URL = args.vllm_base_url; P.VLLM_MODEL = args.vllm_model; P._vllm_client = None
    data = json.load(open(args.input)); items = data["data"] if isinstance(data, dict) else data
    if args.limit: items = items[:args.limit]
    out = [None]*len(items); t0=time.time(); done=0
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs={ex.submit(run_one,it,args.vllm_model):i for i,it in enumerate(items)}
        for fut in as_completed(futs):
            i=futs[fut]
            try: out[i]=fut.result()
            except Exception as e: out[i]={**items[i],"_v7_error":str(e),"predicted_relations_v7":[]}
            done+=1
            print(f"[{done}/{len(items)}] {out[i].get('identifier','?')}: {len(out[i].get('predicted_relations_v7') or [])} relations", flush=True)
    json.dump({"model":args.vllm_model,"method":"whole_story_v7_clean","data":out}, open(args.output,"w"), indent=2)
    print(f"\nDone. {len(out)} items in {time.time()-t0:.1f}s. Wrote {args.output}")
    pl,rl,fl=B.score(out,"predicted_relations_v7",True); ps,rs,fs=B.score(out,"predicted_relations_v7",False)
    print("\n=== v7-clean (no dataset prior) accuracy vs GT ===")
    print(f"  LENIENT  P={pl:.3f} R={rl:.3f} F1={fl:.3f}")
    print(f"  STRICT   P={ps:.3f} R={rs:.3f} F1={fs:.3f}")
    print("  v4=0.810/0.686  per-line=0.775/0.656")
    print(f"  total_pred={sum(len(r.get('predicted_relations_v7') or []) for r in out)}  empty={sum(1 for r in out if not (r.get('predicted_relations_v7') or []))}")


if __name__ == "__main__":
    main()
