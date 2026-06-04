"""Unified CoS (Chain-of-Symbol) runner for SpaRTUN — model-agnostic.

5-shot CoS prompt; extracts 'So, the correct answer is:' and grades exact-set
match. Replaces the per-model cos_vllm_<model>_runner.py files.

Example:
  python run_cos.py \
    --model Qwen/Qwen3-14B \
    --input /home/ubuntu/spartun/cor2ef_all_173_qwen3_14b.json \
    --output /home/ubuntu/sota/cos_vllm_qwen3_14b_173.json \
    --temperature 0.7 --max-tokens 5000 --thinking --workers 13
"""
from __future__ import annotations
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional
from openai import OpenAI


BASE_PROMPT = """You are a spatial reasoning expert for SpaRTUN.
Reason using only facts from the story.
Use symbolic-style spatial reasoning when helpful, but keep it concise.
If multiple labels are correct, include all of them.
End exactly with: So, the correct answer is: ...
""".strip()

FEWSHOT_BLOCK = r'''Table X: Few-shot exemplars for full CoS prompt for SpaRTUN.
Example 1 (FR):
Story: A box called DDD have a midsize white rectangle and a midsize green rectangle. Over the midsize green rectangle there is the midsize white rectangle. Box DDD covers another midsize white rectangle. A box named EEE exists in the image. Within this box is another box called JJJ. JJJ has a midsize green rectangle. JJJ has a midsize white rectangle. Above another midsize green rectangle there is the midsize green rectangle. Midsize green rectangle number two is covered by box JJJ. Another midsize green rectangle is inside box JJJ. The midsize white rectangle is over midsize green rectangle number one and is under this thing. Below midsize green rectangle number three is the object which was over midsize green rectangle number two.
Question: Where is midsize green rectangle number two regarding box DDD?
Candidate Answers: ["DC", "EC", "PO", "TPP", "NTPP", "TPPi", "NTPPi", "EQ", "Do Not Know"]
Answer:
Let's analyze the spatial relationships step by step:
DDD: 1. (mid, green, rect₁) NTPP DDD. 2. (mid, white, rect₁) NTPP DDD. 3. (mid, white, rect₁) ↑ (mid, green, rect₁). 4. (mid, white, rect₂) TPP DDD.
EEE: 1. JJJ NTPP EEE.
JJJ ⊂ EEE: 1. (mid, green, rect₂) TPP JJJ. 2. (mid, green, rect₃) NTPP JJJ. 3. (mid, white, rect₁) NTPP JJJ. 4. (mid, green, rect₁) ↑ (mid, green, rect₂). 5. (mid, white, rect₁) ↑ (mid, green, rect₁). 6. (mid, white, rect₁) ↓ (mid, green, rect₃).
Now, to find where (mid, green, rect₂) is relative to DDD: (mid, green, rect₁) NTPP DDD ∧ (mid, green, rect₁) ↑ (mid, green, rect₂) → (mid, green, rect₂) NTPP DDD.
So, the correct answer is: "NTPP".

Example 2 (YN — universal quantifier):
Story: A large green rectangle is covered by a box called DDD. Behind, disconnected from and away from another box named EEE there is box DDD. Box EEE with a midsize green rectangle is to the south of this box. South of a tiny orange shape there is the midsize object. The orange shape is within box EEE. To the north of a tiny white rectangle there is the midsize thing. The tiny white rectangle is within box EEE.
Question: Do all boxes contain all tiny shapes?
Candidate Answers: ["Yes", "No", "Do Not Know"]
Answer:
Let's analyze which tiny shapes are in which boxes step by step:
DDD: 1. (large, green, rect) NTPP DDD.
EEE: 1. (mid, green, rect) NTPP EEE. 2. (tiny, orange, shape) NTPP EEE. 3. (tiny, white, rect) NTPP EEE. 4. (tiny, orange, shape) ↑N (mid, green, rect). 5. (mid, green, rect) ↑N (tiny, white, rect).
Box relations: DDD behind EEE, DDD DC EEE, DDD far EEE, DDD ↑N EEE.
Now, the question asks: do ALL boxes contain ALL tiny shapes? Tiny shapes present: (tiny, orange, shape) and (tiny, white, rect). DDD contains only (large, green, rect) — no tiny shapes. Since DDD does not contain any tiny shapes, not all boxes contain all tiny shapes.
So, the correct answer is: "No".

Example 3 (FR — multiple correct labels):
Story: We have three boxes, named DDD, EEE and JJJ. A tiny white oval is covered by and a large white rectangle is in box DDD. Behind and disconnected from box DDD there is box EEE with a large green oval and a midsize white dimond. Above this box is box DDD. Close to the large green oval is a tiny white dimond. The tiny white dimond is inside and touching box EEE. Box EEE covers a midsize green dimond. Over the midsize white dimond there is the midsize green dimond. Box DDD is within box JJJ. A midsize green dimond is inside box JJJ.
Question: Where is the tiny white oval relative to the tiny white dimond?
Candidate Answers: ["DC", "EC", "PO", "TPP", "NTPP", "TPPi", "NTPPi", "EQ", "above", "below", "right", "left", "front", "behind", "near", "far", "Do Not Know"]
Answer:
Let's analyze the spatial relationships step by step:
DDD: 1. (tiny, white, oval) NTPP DDD. 2. (large, white, rect) NTPP DDD.
EEE: 1. (large, green, oval) NTPP EEE. 2. (mid, white, dimond) NTPP EEE. 3. (tiny, white, dimond) TPP EEE. 4. (tiny, white, dimond) near (large, green, oval). 5. (mid, green, dimond) NTPP EEE. 6. (mid, green, dimond) ↑ (mid, white, dimond).
JJJ: 1. DDD NTPP JJJ. 2. (mid, green, dimond₂) NTPP JJJ.
Box relations: EEE behind DDD, EEE DC DDD, DDD ↑ EEE.
Now, to find the relation between (tiny, white, oval) and (tiny, white, dimond): (tiny, white, oval) NTPP DDD. (tiny, white, dimond) TPP EEE. DDD ↑ EEE → (tiny, white, oval) ↑ (tiny, white, dimond). DDD front EEE → (tiny, white, oval) front (tiny, white, dimond). DDD DC EEE → (tiny, white, oval) DC (tiny, white, dimond).
So, the correct answer is: "Above", "Front", "DC".

Example 4 (YN — vertical spatial relation):
Story: A block named AAA has a medium yellow object. A medium black square is inside and touching. A medium blue square is inside this block. The yellow object is under the medium blue square. Above and touches the black thing there is this shape. The blue thing touches this object.
Question: Is the medium blue square over any medium square?
Candidate Answers: ["Yes", "No", "Do Not Know"]
Answer:
Let's analyze the spatial relationships step by step:
AAA: 1. (med, yellow, obj) NTPP AAA. 2. (med, black, sq) TPP AAA. 3. (med, blue, sq) NTPP AAA. 4. (med, blue, sq) ↑ (med, yellow, obj). 5. (med, blue, sq) ↑ (med, black, sq) ∧ touching (med, black, sq). 6. (med, blue, sq) touching (med, yellow, obj).
Now, the question asks: is (med, blue, sq) above any medium square? Medium squares present: (med, black, sq), (med, yellow, obj). From relation 5: (med, blue, sq) ↑ (med, black, sq). The medium blue square is directly above the medium black square.
So, the correct answer is: "Yes".

Example 5 (YN — containment with nested boxes):
Story: Two boxes, named one and two exist in the image. Box one covers a medium yellow apple. In box two there is this box. Box two has a medium orange apple which is to the south of a medium yellow apple and touches another medium orange apple. Box two has the medium yellow apple. Medium orange apple number two is covered by this box. South of medium orange apple number one there is medium orange apple number two.
Question: Is a medium yellow fruit in box two?
Candidate Answers: ["Yes", "No", "Do Not Know"]
Answer:
Let's analyze the spatial relationships step by step:
Box one: 1. (med, yellow, apple) NTPP one.
Box two: 1. one NTPP two. 2. (med, orange, apple₁) NTPP two. 3. (med, yellow, apple) NTPP two. 4. (med, orange, apple₂) NTPP two. 5. (med, orange, apple₁) ↓S (med, yellow, apple). 6. (med, orange, apple₁) touching (med, orange, apple₂). 7. (med, orange, apple₂) ↓S (med, orange, apple₁).
Now, the question asks: is a medium yellow fruit in box two? From relation 3: (med, yellow, apple) NTPP two. The medium yellow apple is directly stated inside box two. Additionally, one NTPP two ∧ (med, yellow, apple) NTPP one → (med, yellow, apple) also reachable via transitivity.
So, the correct answer is: "Yes".'''


def normalize_label(text: Any) -> str:
    if text is None: return ""
    return re.sub(r"\s+", " ", str(text).strip()).lower()

def canonical_label(text: str, candidates: List[str]) -> Optional[str]:
    norm = normalize_label(text)
    if not norm: return None
    for c in candidates:
        if normalize_label(c) == norm: return str(c)
    return None

def extract_selected_option(raw: str, candidates: List[str]) -> List[str]:
    if not raw: return []
    answer_line = None
    for line in reversed(raw.strip().splitlines()):
        if "So, the correct answer is:" in line:
            answer_line = line; break
    search_text = answer_line if answer_line else raw
    quoted = re.findall(r'"([^"]+)"', search_text)
    found = []
    for item in quoted:
        m = canonical_label(item, candidates)
        if m and m not in found: found.append(m)
    if found: return found
    tail = search_text.split(":", 1)[-1]
    pieces = [p.strip(" .") for p in re.split(r",|/|\band\b", tail, flags=re.IGNORECASE)]
    for p in pieces:
        m = canonical_label(p, candidates)
        if m and m not in found: found.append(m)
    return found

def check_answer_exact(selected, gold):
    if gold is None: return None
    gold_list = gold if isinstance(gold, list) else [gold]
    g = {normalize_label(x) for x in gold_list if normalize_label(x)}
    s = {normalize_label(x) for x in selected if normalize_label(x)}
    if not g or not s: return False
    return g == s

def build_prompt(story_text, question, candidate_answers):
    cand_json = json.dumps(candidate_answers, ensure_ascii=False)
    return (f"{BASE_PROMPT}\n\n{FEWSHOT_BLOCK}\n\nNow answer the following new example.\n"
            f"Story: {story_text}\nQuestion: {question}\nCandidate Answers: {cand_json}\nAnswer:\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1"))
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    ap.add_argument("--subset-keys", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=5000)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.set_defaults(thinking=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    def call_vllm(prompt):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=args.temperature, max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": args.thinking}} if args.thinking else {},
            )
            return (resp.choices[0].message.content or "").strip(), time.time()-t0
        except Exception as e:
            return f"ERROR: {e}", time.time()-t0

    keep = None
    if args.subset_keys:
        keep = set()
        with open(args.subset_keys) as f:
            for L in f:
                d = json.loads(L); keep.add((d["identifier"], d["q_id"]))

    with open(args.input) as f: data = json.load(f)
    recs = data.get("data", data) if isinstance(data, dict) else data

    items = []
    for rec in recs:
        rid = rec.get("identifier")
        story = " ".join(rec.get("story", [])) if isinstance(rec.get("story"), list) else (rec.get("story") or "")
        for q in rec.get("questions", []) or []:
            qid = q.get("q_id")
            if keep is not None and (rid, qid) not in keep: continue
            items.append({
                "identifier": rid, "q_id": qid, "q_type": q.get("q_type"),
                "story": story, "question": q.get("question"),
                "candidate_answers": q.get("candidate_answers") or ["Yes","No","Do Not Know"],
                "gold": q.get("answer"),
            })
    print(f"items: {len(items)} | model={args.model} temp={args.temperature} max_tok={args.max_tokens} thinking={args.thinking}", flush=True)

    def _one(args2):
        idx, item = args2
        prompt = build_prompt(item["story"], item["question"], item["candidate_answers"])
        raw, dt = call_vllm(prompt)
        sel = extract_selected_option(raw, item["candidate_answers"])
        correct = check_answer_exact(sel, item["gold"])
        return idx, {**item, "selected_option": sel, "correct": correct, "time_s": dt}

    results = [None] * len(items); t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_one, (i, it)) for i, it in enumerate(items)]
        completed = 0
        for fut in futs:
            idx, r = fut.result(); results[idx] = r; completed += 1
            if completed % 50 == 0 or completed == len(items):
                el = time.time() - t0
                print(f"  [progress] {completed}/{len(items)}  elapsed={el:.0f}s  eta={(len(items)-completed)*el/max(completed,1):.0f}s", flush=True)
    with open(args.output, "w") as f: json.dump(results, f, ensure_ascii=False, indent=2)
    n=len(results); nc=sum(1 for r in results if r["correct"])
    print(f"\nCoS accuracy: {nc}/{n} = {100*nc/n:.1f}%  -> {args.output}")


if __name__ == "__main__":
    main()
