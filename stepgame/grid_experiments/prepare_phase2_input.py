"""
Convert Phase 1 output (`qwen14b_5k_phase1.jsonl`) into a flat input file
usable by ToT-CoT, full-grid, and coords runners.

Each output record has the top-level fields all Phase-2 scripts expect:
    id, dataset_id, index, k_hop, source, question, label,
    story, story_sentences, predicted_relations, full_grid, pruned_grid

Usage:
    python3 prepare_phase2_input.py <phase1_output.jsonl> [out.jsonl]
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_objects(text):
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        yield obj
        i = end


def main():
    if len(sys.argv) < 2:
        print("usage: prepare_phase2_input.py <phase1_output.jsonl> [out.jsonl]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        HERE, "qwen14b_5k_phase2_input.jsonl"
    )

    with open(inp, "r", encoding="utf-8") as f:
        text = f.read()

    n = 0
    skipped = 0
    with open(out, "w", encoding="utf-8") as fout:
        for obj in parse_objects(text):
            if obj.get("error"):
                skipped += 1
                continue
            meta = obj.get("meta", {}) or {}
            rec = {
                "id":            meta.get("id"),
                "dataset_id":    meta.get("dataset_id"),
                "index":         meta.get("index"),
                "k_hop":         meta.get("k_hop"),
                "source":        meta.get("source"),
                "label":         meta.get("label_gold"),
                "story":         obj.get("story", ""),
                "story_sentences": obj.get("story_sentences", []),
                "question":      obj.get("question", ""),
                "predicted_relations": obj.get("predicted_relations", []),
                "full_grid":     obj.get("full_grid_generated", ""),
                "pruned_grid":   obj.get("pruned_grid_generated_normalized")
                                 or obj.get("pruned_grid_generated", ""),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} records ({skipped} errored skipped) -> {out}")


if __name__ == "__main__":
    main()
