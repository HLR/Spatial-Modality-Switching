#!/usr/bin/env python3
"""StepGame adaptive-switching runner — one entry point for every model.

Replaces the five ``run_switchstep_<model>.py`` drivers. Pick a model with
``--model`` and a split with ``--split``:

    # 1) validation: run the full pipeline, grid-search + select thresholds,
    #    and SAVE them (thresholds.json) so the test split can use them.
    python -m stepgame.switching.run_switching --model qwen8b --split val \
        --data reports.jsonl --out-dir runs/qwen8b

    # 2) test: REQUIRES validation-selected thresholds (or explicit --tau-*).
    #    Runs with the short-circuit cascade for efficiency and reports accuracy.
    python -m stepgame.switching.run_switching --model qwen8b --split test \
        --data reports.jsonl --out-dir runs/qwen8b

    # both, in order:
    python -m stepgame.switching.run_switching --model qwen8b --split all ...

    # quick smoke test (5 validation records):
    python -m stepgame.switching.run_switching --model qwen8b --split smoke ...

Protocol enforced by this script:
  * thresholds are tuned ONLY on the validation split;
  * the test split refuses to run unless those thresholds exist (or are passed
    explicitly), so test accuracy is never reported on un-tuned thresholds;
  * validation runs with the short-circuit OFF (every signal computed, so the
    grid-search is valid); the test run turns the short-circuit ON.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

# Allow running as a plain script (python run_switching.py) by making the repo
# root importable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.io_utils import append_jsonl, dump_json, read_jsonl  # noqa: E402
from common.metrics import evaluate_policy, summary_string  # noqa: E402
from common.switching.thresholds import (  # noqa: E402
    require_thresholds, save_thresholds, select_on_validation,
)
from stepgame.switching import data as sgdata  # noqa: E402
from stepgame.switching.models import get_model  # noqa: E402
from stepgame.switching.pipeline import StepGamePipeline  # noqa: E402

SAMPLE_SEED = 1337
DEFAULT_SEED = 42


# ============================================================
# Batch runner
# ============================================================
def run_batch(pipe: StepGamePipeline, records: List[Dict[str, Any]], out_jsonl: str,
              label: str, tau_t: float, tau_c: float, short_circuit: bool,
              n_workers: int, resume: bool = True) -> List[Dict[str, Any]]:
    done: set = set()
    if resume and os.path.exists(out_jsonl):
        for rec in read_jsonl(out_jsonl):
            m = rec.get("meta", {})
            if m.get("dataset_id") is not None:
                done.add((str(m.get("dataset_id")), int(m.get("k_hop") if m.get("k_hop") is not None else -1)))
        print(f"[resume] {label}: {len(done)} records already done in {out_jsonl}")

    todo = []
    for r in records:
        m = r.get("meta", {}) or {}
        key = (str(m.get("dataset_id", "")), int(m.get("k_hop", -1)))
        if key not in done:
            todo.append(r)
    print(f"[{label}] processing {len(todo)} of {len(records)} "
          f"(short_circuit={short_circuit}, tau_t={tau_t}, tau_c={tau_c})")

    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=n_workers)
    futs = {pool.submit(pipe.run_instance, inst, tau_t, tau_c, short_circuit): inst for inst in todo}
    t0 = time.perf_counter()
    n_done = 0
    for fut in as_completed(futs):
        try:
            rec = fut.result()
        except Exception as e:  # noqa: BLE001
            inst = futs[fut]
            print(f"[{label}] ERROR on {inst.get('meta', {}).get('dataset_id')}: {e}", file=sys.stderr)
            continue
        with lock:
            append_jsonl(out_jsonl, rec)
        n_done += 1
        sc = rec.get("scores", {}) or {}
        el = time.perf_counter() - t0
        eta = (el / max(1, n_done)) * (len(todo) - n_done)
        print(f"[{label}] {n_done}/{len(todo)} k={rec.get('meta', {}).get('k_hop')} "
              f"trust={sc.get('trust', 0):.2f} cmplx={sc.get('complexity')} "
              f"switch={sc.get('would_switch')} final={sc.get('switch_correct')} "
              f"[{el/60:.1f}min ETA {eta/60:.1f}min]", flush=True)
    pool.shutdown(wait=True)
    return read_jsonl(out_jsonl)


def summarize_decided(records: List[Dict[str, Any]], tau_t: float, tau_c: float) -> Dict[str, Any]:
    """Aggregate the routes DECIDED during the run (the test path may have
    short-circuited, so we trust the per-record decision rather than recomputing
    from possibly-partial signals)."""
    n = len(records)
    n_text_ok = n_grid_ok = n_grid_known = n_switch = n_final_ok = 0
    n_helped = n_bad = n_missed = n_kept_ok = n_kept_bad = 0
    for r in records:
        s = r.get("scores", {}) or {}
        switch = bool(s.get("would_switch"))
        text_ok = r.get("text_correct"); grid_ok = r.get("grid_correct")
        if grid_ok is not None:
            n_grid_known += 1
            n_grid_ok += 1 if grid_ok is True else 0
        n_text_ok += 1 if text_ok is True else 0
        if switch:
            n_switch += 1
            if grid_ok is True:
                n_final_ok += 1
            n_bad += 1 if (text_ok is True and grid_ok is False) else 0
            n_helped += 1 if (text_ok is False and grid_ok is True) else 0
        else:
            if text_ok is True:
                n_final_ok += 1; n_kept_ok += 1
            else:
                n_kept_bad += 1
            n_missed += 1 if (text_ok is False and grid_ok is True) else 0
    return {
        "n": n, "tau_t": tau_t, "tau_c": tau_c,
        "text_acc": n_text_ok / n if n else 0.0,
        "grid_acc": (n_grid_ok / n_grid_known) if n_grid_known else 0.0,
        "n_grid_known": n_grid_known,
        "final_acc": n_final_ok / n if n else 0.0,
        "switch_count": n_switch, "switch_rate": n_switch / n if n else 0.0,
        "switch_helped": n_helped, "bad_switch": n_bad, "missed_rescue": n_missed,
        "kept_text_ok": n_kept_ok, "kept_text_bad": n_kept_bad,
        "both_right_when_switched": 0, "both_wrong_when_switched": 0,
        "switch_trust_only": 0, "switch_complexity_only": 0, "switch_both": 0,
    }


def token_time_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum((r.get("tokens", {}) or {}).get("total_prompt", 0) for r in records)
    tc = sum((r.get("tokens", {}) or {}).get("total_completion", 0) for r in records)
    times = [(r.get("timing", {}) or {}).get("instance_total_sec", 0.0) for r in records]
    return {
        "n_records": len(records),
        "total_prompt_tokens": tp, "total_completion_tokens": tc,
        "total_tokens": tp + tc,
        "avg_tokens_per_record": (tp + tc) / max(1, len(records)),
        "avg_instance_sec": sum(times) / max(1, len(times)),
    }


# ============================================================
# Main
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="qwen8b|qwen14b|qwen32b|llama8b|llama70b|gpt51")
    ap.add_argument("--split", default="all", choices=["val", "test", "all", "smoke"])
    ap.add_argument("--data", nargs="*", default=None, help="report file(s); or set STEPGAME_REPORTS")
    ap.add_argument("--samples", nargs="*", default=None, help="raw sample file(s); or set STEPGAME_SAMPLES")
    ap.add_argument("--out-dir", default=None, help="output dir (default runs/<model>)")
    ap.add_argument("--per-hop", type=int, default=125)
    ap.add_argument("--n-val", type=int, default=250)
    ap.add_argument("--smoke-n", type=int, default=5)
    ap.add_argument("--tau-t", type=float, default=None, help="override trust threshold")
    ap.add_argument("--tau-c", type=float, default=None, help="override complexity threshold")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--self-signal", action="store_true",
                    help="compute the trust/complexity signals with the reasoning model "
                         "itself instead of GPT-5-mini (also enabled by SWITCH_GPT_AS_LLAMA=1)")
    ap.add_argument("--skip-pipeline", action="store_true", help="re-evaluate existing results only")
    args = ap.parse_args()

    model_cfg = get_model(args.model)
    out_dir = args.out_dir or os.path.join("runs", args.model)
    os.makedirs(out_dir, exist_ok=True)

    # For a test-only run, enforce the validation-threshold gate up front (before
    # loading any data) so we fail fast if thresholds were never selected.
    if args.split == "test":
        require_thresholds(out_dir, args.tau_t, args.tau_c)

    reports = sgdata.resolve_reports(args.data)
    samples = sgdata.resolve_samples(args.samples)
    pool = sgdata.load_pool(reports, samples)
    print(f"Loaded pool: {len(pool)} unique records ({model_cfg.display_name}).")
    sampled = sgdata.sample_balanced(pool, per_hop=args.per_hop, seed=SAMPLE_SEED)
    val_recs, test_recs = sgdata.split_val_test(sampled, n_val=args.n_val, seed=SAMPLE_SEED)
    print(f"Split: validation={len(val_recs)}, test={len(test_recs)}")

    dump_json(os.path.join(out_dir, "sample_manifest.json"), {
        "model": args.model, "per_hop": args.per_hop, "n_val": args.n_val,
        "sample_seed": SAMPLE_SEED,
        "validation_keys": [(r["meta"]["dataset_id"], r["meta"]["k_hop"]) for r in val_recs],
        "test_keys": [(r["meta"]["dataset_id"], r["meta"]["k_hop"]) for r in test_recs],
    })

    pipe = None
    if not args.skip_pipeline:
        pipe = StepGamePipeline(model_cfg, n_instance_workers=args.workers, seed=DEFAULT_SEED,
                                self_signal=args.self_signal)
        if pipe.self_signal:
            print("[self-signal] trust/complexity signals run on the reasoning model (no GPT-5-mini).")

    val_out = os.path.join(out_dir, "validation_results.jsonl")
    test_out = os.path.join(out_dir, "test_results.jsonl")

    # ---- SMOKE ----
    if args.split == "smoke":
        if pipe is None:
            sys.exit("smoke needs the pipeline (drop --skip-pipeline)")
        tt = args.tau_t if args.tau_t is not None else (model_cfg.default_thresholds or (0.85, 0.50))[0]
        tc = args.tau_c if args.tau_c is not None else (model_cfg.default_thresholds or (0.85, 0.50))[1]
        smoke_out = os.path.join(out_dir, f"smoke_{args.smoke_n}.jsonl")
        if os.path.exists(smoke_out):
            os.remove(smoke_out)
        res = run_batch(pipe, val_recs[:args.smoke_n], smoke_out, "smoke", tt, tc,
                        short_circuit=False, n_workers=args.workers, resume=False)
        print(summary_string(evaluate_policy(res, tt, tc), "smoke"))
        print(token_time_summary(res))
        return

    # ---- VALIDATION (tune thresholds) ----
    if args.split in ("val", "all"):
        if pipe is not None:
            # validation always runs the full pipeline (short-circuit OFF) so the
            # grid-search sees every signal.
            run_batch(pipe, val_recs, val_out, "val", 0.85, 0.50,
                      short_circuit=False, n_workers=args.workers)
        val_results = read_jsonl(val_out)
        if not val_results:
            sys.exit("No validation results to select thresholds from.")
        sel = select_on_validation(val_results)
        path = save_thresholds(out_dir, sel)
        print("\n" + "=" * 70 + "\nVALIDATION THRESHOLD SELECTION (paper 4-criteria)\n" + "=" * 70)
        print(f"grid-only val acc: {sel['grid_only_acc_pct']:.1f}%  "
              f"balanced={sel['selection_balanced']}")
        print(f"SELECTED: tau_t={sel['tau_t']:.2f}, tau_c={sel['tau_c']:.2f}  (saved -> {path})")
        print(summary_string(evaluate_policy(val_results, sel["tau_t"], sel["tau_c"]), "validation/BEST"))
        dump_json(os.path.join(out_dir, "validation_sweep.json"), sel)

    # ---- TEST (gated on validation thresholds) ----
    if args.split in ("test", "all"):
        tau_t, tau_c = require_thresholds(out_dir, args.tau_t, args.tau_c)
        if pipe is not None:
            # test runs WITH the short-circuit, using the validation thresholds.
            run_batch(pipe, test_recs, test_out, "test", tau_t, tau_c,
                      short_circuit=True, n_workers=args.workers)
        test_results = read_jsonl(test_out)
        if not test_results:
            sys.exit("No test results to evaluate.")
        print("\n" + "=" * 70 + "\nTEST EVALUATION (validation-selected thresholds)\n" + "=" * 70)
        final = summarize_decided(test_results, tau_t, tau_c)
        print(summary_string(final, "test/FINAL"))
        print("Test token+time:", token_time_summary(test_results))
        dump_json(os.path.join(out_dir, "test_summary.json"),
                  {"thresholds": {"tau_t": tau_t, "tau_c": tau_c}, "test": final,
                   "tokens_time": token_time_summary(test_results)})


if __name__ == "__main__":
    main()
