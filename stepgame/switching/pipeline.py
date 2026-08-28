"""
Runs the switching pipeline for one StepGame instance. StepGamePipeline.run_instance()
computes faithfulness, complexity and plausibility in the short-circuit order and routes the
instance to text or grid. compute_complexity_stepgame() builds C from the per-component
scores, and the module also holds the support-matching, story-ablation and record-field
helpers.
"""

from __future__ import annotations

import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.llm import GPTChatModel, OpenAIResponsesClient, VLLMClient
from common.relations import (
    DIAGONAL_SET, INVERSE_REL, REL_OPTIONS_NO_DK, compute_correct, extract_answer,
    extract_json_object, find_entities, normalize_relation, split_sentences,
    stability_maxfreq,
)
from common.switching.complexity import clip01, sat, weighted_complexity
from common.switching.config import COMPLEXITY_CONFIGS, ComplexityConfig
from common.switching.shortcircuit import GRID, TEXT, after_complexity, after_faithfulness, final_route
from common.switching.trust import trustworthiness
from stepgame.switching import prompts


# ============================================================
# Support matching + ablation + record field extraction
# ============================================================
def _norm_for_match(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s\.\!\?]", "", s)
    return s.strip()


def match_support_to_story(story: str, support_sentences: List[str],
                           story_sentences: Optional[List[str]] = None) -> List[str]:
    story_sents = story_sentences if (isinstance(story_sentences, list) and story_sentences) else split_sentences(story)
    story_norm = [_norm_for_match(x) for x in story_sents]
    matched = []
    for ss in support_sentences or []:
        ssn = _norm_for_match(ss)
        if not ssn:
            continue
        if ssn in story_norm:
            matched.append(story_sents[story_norm.index(ssn)])
            continue
        best_i = None
        for i, sn in enumerate(story_norm):
            if ssn in sn or sn in ssn:
                best_i = i
                break
        if best_i is not None:
            matched.append(story_sents[best_i])
    out, seen = [], set()
    for s in matched:
        if s not in seen:
            out.append(s); seen.add(s)
    return out


def build_ablated_story(story: str, support_sentences: List[str]) -> Tuple[str, Dict[str, Any]]:
    sents = split_sentences(story)

    def norm(s):
        s = (s or "").strip().lower()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"[^\w\s]", "", s)
        return s.strip()

    support_set = set(norm(ss) for ss in (support_sentences or []) if isinstance(ss, str) and ss.strip())
    if not support_set:
        return story, {"removed_any": False, "removed_indices": [], "removed_sentences": []}
    removed_idx, removed_s, keep = [], [], []
    for i, s in enumerate(sents):
        if norm(s) in support_set:
            removed_idx.append(i); removed_s.append(s)
        else:
            keep.append(s)
    return " ".join(keep).strip(), {
        "removed_any": bool(removed_idx),
        "removed_indices": removed_idx,
        "removed_sentences": removed_s,
    }


def get_story_text_and_sentences(inst: Dict[str, Any]) -> Tuple[str, List[str]]:
    ss = inst.get("story_sentences", None)
    if isinstance(ss, list) and any(isinstance(x, str) and x.strip() for x in ss):
        sents = [str(x).strip() for x in ss if isinstance(x, str) and x.strip()]
        fixed = [s if s and s[-1] in ".!?" else s + "." for s in sents]
        return " ".join(fixed).strip(), sents
    text = str(inst.get("story", "") or "").strip()
    return text, split_sentences(text)


def get_ground_truth(inst: Dict[str, Any]) -> str:
    for k in ("ground_truth", "label", "gold", "answer", "target", "gt"):
        v = inst.get(k, None)
        if isinstance(v, str) and v.strip():
            return normalize_relation(v)
    solver = inst.get("solver", None)
    if isinstance(solver, dict):
        fvg = solver.get("final_prediction_vs_gold", None)
        if isinstance(fvg, dict):
            gold = fvg.get("gold", None)
            if isinstance(gold, str) and gold.strip():
                return normalize_relation(gold)
    return ""


def get_grid_correct(inst: Dict[str, Any]) -> Optional[bool]:
    """Prefer ``reasoning_modes.grid_unified.correct`` (the unified one-shot grid
    solver); fall back to ``solver.final_prediction_vs_gold.correct``."""
    rm = inst.get("reasoning_modes", None)
    if isinstance(rm, dict):
        gu = rm.get("grid_unified", None)
        if isinstance(gu, dict) and "correct" in gu and gu["correct"] is not None:
            return bool(gu["correct"])
    gc = inst.get("grid_correct", None)
    if isinstance(gc, bool):
        return gc
    if isinstance(gc, str) and gc.strip().lower() in {"true", "false"}:
        return gc.strip().lower() == "true"
    solver = inst.get("solver", None)
    if isinstance(solver, dict):
        fvg = solver.get("final_prediction_vs_gold", None)
        if isinstance(fvg, dict) and "correct" in fvg:
            return bool(fvg["correct"])
    return None


# ============================================================
# Complexity C (StepGame), aggregated through the shared core
# ============================================================
def compute_complexity_stepgame(
    story: str, question: str, support_sentences: List[str], k_hop: Optional[int],
    structured_relations_used: List[Dict[str, Any]],
    precomputed_hl_items: Optional[List[Dict[str, Any]]],
    cfg: ComplexityConfig,
) -> Dict[str, Any]:
    caps = cfg.caps
    story_sents = split_sentences(story) if story else []
    n_story = len(story_sents)
    support_sents = [s.strip() for s in (support_sentences or []) if isinstance(s, str) and s.strip()]
    k_support = len(support_sents)

    support_burden = sat(k_support, caps["SB"])
    selection_difficulty = float((n_story - k_support) / max(1, n_story)) if n_story > 0 else 0.0
    k_hop_val = int(k_hop) if k_hop is not None else k_support
    chain_length = sat(k_hop_val, caps["CL"])
    num_entities = len(sorted(set(find_entities(f"{story or ''} {question or ''}"))))
    entity_load = sat(num_entities, caps["EL"])
    rels = structured_relations_used or []
    num_rel = len(rels)
    diag_ct = sum(1 for r in rels if normalize_relation(str(r.get("relation", ""))) in DIAGONAL_SET) if rels else 0
    diagonal_burden = float(diag_ct / max(1, num_rel))

    ds = []
    for it in (precomputed_hl_items or []):
        try:
            ds.append(clip01(float(it.get("difficulty", 0.0))))
        except Exception:
            pass
    hard_language = clip01(0.6 * max(ds) + 0.4 * (sum(ds) / len(ds))) if ds else 0.0

    agg = weighted_complexity(
        {"SB": support_burden, "SD": selection_difficulty, "CL": chain_length,
         "HL": hard_language, "DB": diagonal_burden, "EL": entity_load, "CF": 0.0},
        cfg,
    )
    return {
        "complexity_score_0_1": agg["complexity_score_0_1"],
        "weights": agg["weights"],
        "components": {
            "support_burden_SB": support_burden,
            "selection_difficulty_SD": selection_difficulty,
            "chain_length_CL": chain_length,
            "hard_language_HL": hard_language,
            "diagonal_burden_DB": diagonal_burden,
            "entity_load_EL": entity_load,
        },
        "k_support": k_support, "k_hop_used": k_hop_val, "n_story_sentences": n_story,
        "num_relations_used": num_rel, "diagonal_relations": diag_ct, "num_entities": num_entities,
    }


# ============================================================
# Pipeline
# ============================================================
class StepGamePipeline:
    """Holds the LLM clients + thread pool and runs one instance at a time."""

    def __init__(self, model_cfg, n_instance_workers: int = 10, n_intra_workers: int = 6,
                 seed: int = 42, self_signal: bool = False):
        self.model_cfg = model_cfg
        self.seed = seed
        # self_signal=True routes the auxiliary signal calls (hard-language +
        # unified relations/paraphrases) through the reasoning model itself
        # instead of GPT-5-mini — i.e. the model judges its own trust/complexity.
        self.self_signal = self_signal or (
            os.environ.get("SWITCH_GPT_AS_LLAMA", "").strip() not in ("", "0", "false", "False"))
        self.cfg = COMPLEXITY_CONFIGS["stepgame"]
        signal_model = os.environ.get("SWITCH_SIGNAL_MODEL", model_cfg.gpt_model)
        self._gpt = OpenAIResponsesClient(signal_model)
        if model_cfg.uses_gpt_reasoner:
            self._gpt_reasoner = GPTChatModel(model=model_cfg.vllm_model)
            self._vllm = None
        else:
            self._gpt_reasoner = None
            self._vllm = VLLMClient(model_cfg.vllm_config())
        self._pool = ThreadPoolExecutor(max_workers=n_intra_workers * n_instance_workers + 4)

    # ---- backend-agnostic reasoning call ----
    def _reason(self, prompt: str, think: bool) -> Tuple[str, Dict[str, Any]]:
        if self._vllm is not None:
            return self._vllm.call(prompt, think=think)
        # GPT-5.1 self-reasoning variant: thinking flag is a no-op
        t0 = time.perf_counter()
        text = self._gpt_reasoner.invoke(prompt)
        last = (self._gpt_reasoner.log_slice(self._gpt_reasoner.log_size() - 1) or [{}])[-1]
        return text, {
            "prompt_tokens": last.get("prompt", 0), "completion_tokens": last.get("completion", 0),
            "reasoning_tokens": 0, "total_tokens": last.get("total", 0),
            "elapsed_s": round(time.perf_counter() - t0, 4), "ok": True,
        }

    def _gpt_call(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        """Auxiliary signal generation. In self-signal mode this runs on the
        reasoning model itself (no GPT-5-mini); otherwise it uses GPT-5-mini."""
        if self.self_signal:
            return self._reason(prompt, think=False)
        return self._gpt.call(prompt)

    def _submit(self, fn, *a, **kw) -> Future:
        return self._pool.submit(fn, *a, **kw)

    def run_instance(self, inst: Dict[str, Any], tau_t: float, tau_c: float,
                     short_circuit: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()
        meta = inst.get("meta", {}) or {}
        dataset_id = str(meta.get("dataset_id", inst.get("dataset_id", "")))
        index = int(meta.get("index", inst.get("index", -1)))
        k_hop = meta.get("k_hop", inst.get("k_hop", None))

        story, story_sents = get_story_text_and_sentences(inst)
        question = str(inst.get("question", "")).strip()
        gt = get_ground_truth(inst)
        grid_correct = get_grid_correct(inst)

        per_call_log: List[Dict[str, Any]] = []
        tot = {"p": 0, "c": 0, "r": 0}

        def _log(label: str, tok: Dict[str, Any]) -> None:
            tot["p"] += int(tok.get("prompt_tokens", 0) or 0)
            tot["c"] += int(tok.get("completion_tokens", 0) or 0)
            tot["r"] += int(tok.get("reasoning_tokens", 0) or 0)
            per_call_log.append({"label": label, **tok})

        # ---- ROUND 1: Q1A (think ON) + symbolic baseline (think ON) ----
        _q1a_think = os.environ.get("STEPGAME_Q1A_THINK", "1").strip() not in ("0", "false", "False", "")
        fut_q1a = self._submit(self._reason, prompts.prompt_q1_baseline_and_support(story, question), _q1a_think)
        fut_sym = self._submit(self._reason, prompts.prompt_symbolic_qa(story, question), True)

        q1a_raw, q1a_tok = fut_q1a.result()
        _log("Q1A_baseline_support", q1a_tok)
        q1a_obj = extract_json_object(q1a_raw)
        q1_answer = normalize_relation(q1a_obj.get("answer", ""))
        raw_support = q1a_obj.get("support_sentences", [])
        if not isinstance(raw_support, list):
            raw_support = []
        support_sentences = match_support_to_story(story, raw_support, story_sents)
        if not support_sentences:
            q_ents = set(find_entities(question))
            story_sents2 = split_sentences(story)
            cand = [s for s in story_sents2 if any(e in s for e in q_ents)]
            support_sentences = cand[:2] if cand else story_sents2[:2]
        support_text = " ".join([s.strip() for s in support_sentences if isinstance(s, str)]).strip()

        # A record may carry a pre-computed complexity to reuse (experiment mode:
        # re-run trust only, hold complexity fixed). When present the hard-language
        # GPT call is skipped and the cached complexity is used for the decision.
        reuse_cx = inst.get("_reuse_complexity")

        # ---- For validation (no short-circuit) fire the GPT complexity calls now
        #      so they overlap the Q1S/Q1C calls. ----
        fut_hl = fut_unified = None
        if not short_circuit:
            if reuse_cx is None:
                fut_hl = self._submit(self._gpt_call, prompts.prompt_hard_language(support_text))
            fut_unified = self._submit(self._gpt_call, prompts.prompt_unified_relations_variants(support_sentences, question))

        # ---- ROUND 2: Q1S (support-only) + Q1C (ablated), both think OFF ----
        ablated_story, ablation_info = build_ablated_story(story, support_sentences)
        fut_q1s = self._submit(self._reason, prompts.prompt_answer_only_allow_dk(support_text, question), False)
        fut_q1c = self._submit(self._reason, prompts.prompt_answer_only_allow_dk(ablated_story, question), False)

        sym_raw, sym_tok = fut_sym.result()
        _log("baseline_symbolic_text_only", sym_tok)
        sym_selected = extract_answer(extract_json_object(sym_raw))
        text_correct = compute_correct(sym_selected, gt)

        q1s_raw, q1s_tok = fut_q1s.result()
        _log("Q1S_support_only", q1s_tok)
        q1s_answer = normalize_relation(extract_json_object(q1s_raw).get("answer", ""))
        q1_support_only_score = 1.0 if (q1s_answer and q1_answer and q1s_answer == q1_answer) else 0.0

        q1c_raw, q1c_tok = fut_q1c.result()
        _log("Q1C_story_minus_support", q1c_tok)
        ablated_answer = normalize_relation(extract_json_object(q1c_raw).get("answer", ""))
        q1_minus_support_score = 1.0 if (ablated_answer == "dont know") else 0.0
        q1_score = float(np.mean([q1_support_only_score, q1_minus_support_score]))   # F

        # ===== CASCADE STEP 1: faithfulness bound =====
        route: Optional[str] = None
        reason = ""
        complexity: Optional[Dict[str, Any]] = None
        q3: Optional[float] = None
        if short_circuit:
            st = after_faithfulness(q1_score, tau_t, tau_c, plausibility_available=True)
            if st.route is not None:
                route, reason = st.route, st.reason  # switch, skip C and P

        # ===== compute C (unless already decided) =====
        direct_rels: List[Dict[str, Any]] = []
        hl_items: List[Dict[str, Any]] = []
        variants = None
        flipped_q = question
        flip_applied = False
        if route is None:
            if short_circuit:  # GPT calls were deferred — fire them now
                if reuse_cx is None:
                    fut_hl = self._submit(self._gpt_call, prompts.prompt_hard_language(support_text))
                fut_unified = self._submit(self._gpt_call, prompts.prompt_unified_relations_variants(support_sentences, question))

            if fut_hl is not None:
                hl_raw, hl_tok = fut_hl.result()
                _log("GPT_hard_language", hl_tok)
                hl_parsed = extract_json_object(hl_raw)
                for it in (hl_parsed.get("items", []) if isinstance(hl_parsed, dict) else []):
                    if not isinstance(it, dict):
                        continue
                    sp = str(it.get("span", "")).strip()
                    if not sp:
                        continue
                    try:
                        d = float(it.get("difficulty", 0.0))
                    except Exception:
                        d = 0.0
                    hl_items.append({"span": sp, "type": str(it.get("type", "direction")).strip().lower(),
                                     "difficulty": clip01(d)})

            uni_raw, uni_tok = fut_unified.result()
            _log("GPT_unified", uni_tok)
            uni_parsed = extract_json_object(uni_raw)
            for r in (uni_parsed.get("relations_direct", []) if isinstance(uni_parsed, dict) else []):
                if not isinstance(r, dict):
                    continue
                h = str(r.get("head", "")).strip(); t = str(r.get("tail", "")).strip()
                rel = normalize_relation(str(r.get("relation", "")).strip())
                src = str(r.get("source_sentence", "")).strip()
                if re.fullmatch(r"[A-Z]", h) and re.fullmatch(r"[A-Z]", t) and rel in REL_OPTIONS_NO_DK and src:
                    direct_rels.append({"head": h, "relation": rel, "tail": t, "source_sentence": src})

            variants_raw = uni_parsed.get("variants", {}) if isinstance(uni_parsed, dict) else {}
            if not isinstance(variants_raw, dict):
                variants_raw = {}
            canon_lines = "\n".join(f"{r['head']} is {r['relation']} of {r['tail']}" for r in direct_rels) if direct_rels else support_text

            def _v(level, field, fallback):
                obj = variants_raw.get(level, {})
                if isinstance(obj, dict):
                    v = obj.get(field, "")
                    if isinstance(v, str) and v.strip():
                        return v.strip()
                return fallback
            variants = {
                "simple": {"support_text": _v("simple", "support_text", support_text), "question": _v("simple", "question", question)},
                "hinted": {"support_text": _v("hinted", "support_text", support_text), "question": _v("hinted", "question", question)},
                "canonical": {"support_text": _v("canonical", "support_text", canon_lines), "question": _v("canonical", "question", question)},
            }
            flip_cons = uni_parsed.get("flip_consistency", {}) if isinstance(uni_parsed, dict) else {}
            if not isinstance(flip_cons, dict):
                flip_cons = {}
            flipped_q = str(flip_cons.get("flipped_question", question) or question).strip()
            flip_applied = bool(flip_cons.get("flip_applied", False))

            if reuse_cx is not None:
                q3 = float(reuse_cx)
                complexity = {"complexity_score_0_1": q3,
                              "components": inst.get("_reuse_complexity_components")}
            else:
                complexity = compute_complexity_stepgame(
                    story, question, support_sentences, k_hop, direct_rels, hl_items, self.cfg)
                q3 = float(complexity["complexity_score_0_1"])

            # ===== CASCADE STEP 2: complexity bound =====
            if short_circuit:
                p_avail = bool(direct_rels)
                st = after_complexity(q1_score, q3, tau_t, tau_c, plausibility_available=p_avail)
                if st.route is not None:
                    route, reason = st.route, st.reason  # decided, skip P

        # ===== compute P (Q2) unless already decided / unavailable =====
        q2_score: Optional[float] = None
        q2_runs: List[Dict[str, Any]] = []
        flip_record: Dict[str, Any] = {}
        q2_available = bool(direct_rels)
        need_p = (route is None) or (not short_circuit and q2_available)
        if route is None and not q2_available:
            # P impossible: trust collapses to F (matches original short-circuit
            # "no_direct_relations" path).
            need_p = False
        if need_p and q2_available:
            flip_text = variants["canonical"]["support_text"]
            fut_simple = self._submit(self._reason, prompts.prompt_q2_answer_from_text(variants["simple"]["support_text"], variants["simple"]["question"]), False)
            fut_hinted = self._submit(self._reason, prompts.prompt_q2_answer_from_text(variants["hinted"]["support_text"], variants["hinted"]["question"]), False)
            fut_canon = self._submit(self._reason, prompts.prompt_q2_answer_from_text(variants["canonical"]["support_text"], variants["canonical"]["question"]), False)
            fut_flip = self._submit(self._reason, prompts.prompt_q2_answer_from_text(flip_text, flipped_q), False)
            q2_answers = []
            for label, fut in (("Q2_simple", fut_simple), ("Q2_hinted", fut_hinted), ("Q2_canonical", fut_canon)):
                raw, tok = fut.result()
                _log(label, tok)
                ans = normalize_relation(extract_json_object(raw).get("answer", ""))
                q2_runs.append({"label": label, "answer": ans})
                q2_answers.append(ans)
            paraphrase_stability = stability_maxfreq(q2_answers)
            flip_raw, flip_tok = fut_flip.result()
            _log("Q2_flip", flip_tok)
            flip_ans = normalize_relation(extract_json_object(flip_raw).get("answer", ""))
            expected_flip = q1_answer if (not flip_applied) else INVERSE_REL.get(q1_answer, None)
            flip_score = 1.0 if (expected_flip is not None and flip_ans == expected_flip) else 0.0
            q2_score = float(np.mean([paraphrase_stability, flip_score]))
            flip_record = {"flipped_question": flipped_q, "flip_applied": flip_applied,
                           "flip_answer": flip_ans, "expected_flip": expected_flip,
                           "flip_score": flip_score, "paraphrase_stability": paraphrase_stability}

        trust = trustworthiness(q1_score, q2_score)

        # ===== finalize route =====
        if route is None:
            # all signals present (validation path, or test path that needed P)
            route = final_route(trust, q3 if q3 is not None else 0.0, tau_t, tau_c)
            reason = reason or "full_signal_decision"
        would_switch = route == GRID
        switch_correct = grid_correct if would_switch else text_correct

        return {
            "meta": {"dataset_id": dataset_id, "index": index, "k_hop": k_hop, "seed": self.seed},
            "ground_truth": gt, "grid_correct": grid_correct, "text_correct": text_correct,
            "story": story, "question": question,
            "scores": {
                "q1_score": q1_score, "q1_support_only_score": q1_support_only_score,
                "q1_minus_support_score": q1_minus_support_score, "q2_score": q2_score,
                "trust": trust, "complexity": q3,
                "complexity_components": complexity["components"] if complexity else None,
                "would_switch": would_switch, "switch_correct": switch_correct,
                "policy": {"tau_t": tau_t, "tau_c": tau_c, "route": route,
                           "short_circuit": short_circuit, "decision_reason": reason},
            },
            "q1": {"q1a_answer": q1_answer, "q1a_support_matched": support_sentences,
                   "q1s_answer": q1s_answer, "q1c_ablated_answer": ablated_answer,
                   "ablation_info": ablation_info},
            "q2": {"available": q2_available, "direct_relations": direct_rels,
                   "runs": q2_runs, "flip": flip_record},
            "hard_language_items": hl_items,
            "symbolic_baseline": {"answer": sym_selected},
            "tokens": {"total_prompt": tot["p"], "total_completion": tot["c"],
                       "total_reasoning": tot["r"], "total_tokens": tot["p"] + tot["c"],
                       "per_call": per_call_log},
            "timing": {"instance_total_sec": round(time.perf_counter() - t0, 4)},
        }
