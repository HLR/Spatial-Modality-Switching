"""
The StepGame switching prompts. They cover the Q1 baseline-and-support prompt, the
support-only and ablated answer prompts, the Q2 paraphrase prompt, the few-shot symbolic
text-only QA prompt, the unified relations-and-variants prompt, and the hard-language
scoring prompt.
"""

from __future__ import annotations

import os
from typing import List

from common.relations import REL_OPTIONS_NO_DK, REL_OPTIONS_WITH_DK

# When set, the support-only / ablated / paraphrase sub-answers are elicited with
# the same careful, reason-first style as the full-story baseline prompt, instead
# of the terse answer-only phrasing. With thinking disabled the terse version emits
# no reasoning and guesses the composed relation, which collapses on multi-hop
# questions; asking it to reason the way the baseline does recovers that reasoning
# within the same call and token class, without few-shot examples.
_SUBANSWER_COT = os.environ.get("STEPGAME_SUBANSWER_COT", "").strip() not in ("", "0", "false", "False")

_COT_JUSTIFICATION = (
    "<Think carefully and reason step by step from the given sentences, exactly as "
    "you would when solving from the full story, to work out the spatial relation "
    "asked.>"
)


def _justification(default: str) -> str:
    return _COT_JUSTIFICATION if _SUBANSWER_COT else default


_COT_RULE = (
    "- Reason through the relation carefully before answering, the same way you "
    "would for the full story.\n"
    "- Only answer 'dont know' if the given sentences express no spatial relation "
    "at all between the entities; do not abstain merely because it needs interpretation."
)


def _cot_rule() -> str:
    return f"\n{_COT_RULE}" if _SUBANSWER_COT else ""

SEMANTICS_BLOCK = """
Frame pin:
- "relation of X to Y" means X relative to Y (stand at Y and locate X).

Semantics of Relation(X,Y) (use X and Y as variables):
upper-left:  X is above and to the left of Y.
upper-right: X is above and to the right of Y.
lower-left:  X is below and to the left of Y.
lower-right: X is below and to the right of Y.
above:       X is directly above Y.
below:       X is directly below Y.
left:        X is directly left of Y.
right:       X is directly right of Y.
overlap:     X and Y occupy the same position.
"""


def prompt_q1_baseline_and_support(story: str, question: str) -> str:
    options_list = ", ".join(REL_OPTIONS_NO_DK)
    return f"""
Return EXACTLY this JSON:
{{
  "justification": "<think carefully and give your reasoning based on the sentences you think are important to answer the question in story (support_sentences)>",
  "answer": "<one of: {options_list}>",
  "support_sentences": ["<verbatim STORY sentence>", "..."]
}}

Rules:
- USE ONLY the STORY below.
- support_sentences MUST be copied verbatim as full sentences from STORY.
- Choose the MINIMAL set of sentences sufficient to answer.

{SEMANTICS_BLOCK}

STORY:
<<<STORY>>>
{story}
<<<END STORY>>>

QUESTION:
{question}
""".strip()


def prompt_answer_only_allow_dk(text_block: str, question: str) -> str:
    options_list = ", ".join(REL_OPTIONS_WITH_DK)
    return f"""
Return EXACTLY this JSON:
{{
  "justification": "{_justification('<think carefully and give your reasoning based on the Support sentences given>')}",
  "answer": "<one of: {options_list}>"
}}

Rules:
- USE ONLY the given text.
- Don't need to have very specific answers, sometimes vague words like over there, at the center could be used ignore them. Focus on the main relation.
- If insufficient to determine a unique answer, return "dont know".
- Do NOT guess.{_cot_rule()}

{SEMANTICS_BLOCK}

SUPPORT SENTENCES:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()


def prompt_q2_answer_from_text(text_block: str, question: str) -> str:
    opts = ", ".join(REL_OPTIONS_WITH_DK)
    return f"""
Return EXACTLY this JSON:
{{
  "justification": "{_justification('<reasoning using ONLY the text>')}",
  "answer": "<one of: {opts}>"
}}

Rules:
- USE ONLY the TEXT.
- Don't need to have very specific answers, sometimes vague words like over there, at the center could be used ignore them. Focus on the main relation.
- If insufficient, return "dont know".
- Do NOT guess.{_cot_rule()}

{SEMANTICS_BLOCK}

TEXT:
<<<TEXT>>>
{text_block}
<<<END TEXT>>>

QUESTION:
{question}
""".strip()


def prompt_symbolic_qa(story_text: str, question_text: str) -> str:
    """Few-shot text-only baseline prompt: solve the StepGame question directly
    from the story, with no extracted relations or grid."""
    return f"""You answer multi-hop spatial reasoning questions from the StepGame benchmark.
Output exactly one label from this set: left, right, above, below, upper-left, upper-right, lower-left, lower-right, overlap.
After thinking, respond with a single JSON object on its own line: {{"answer": "<one label>"}}. No extra prose.

Examples:
Story: A is to the right of B.
Question: What is the relation of the agent A to the agent B?
Answer: {{"answer": "right"}}

Story: A is to the right of B. B is above C.
Question: What is the relation of the agent A to the agent C?
Answer: {{"answer": "upper-right"}}

Now solve:
Story: {story_text}
Question: {question_text}
Answer:""".strip()


def prompt_unified_relations_variants(support_sentences: List[str], question: str) -> str:
    support_block = "\n".join(f"- {s}" for s in support_sentences)
    return f"""
You are given SUPPORT SENTENCES and a QUESTION.

Your task:
A) Convert each support sentence into atomic relations, but ONLY if explicitly stated.
B) Create 3 paraphrase levels (simple, hinted, canonical).
   - Simple: simple paraphrase, similar difficulty as original.
   - Hinted: add a small hint sentence to interpret the question better.
   - Canonical: rewrite support as normalized relations (left/right/above/below/diagonals/overlap),
                and ask the question explicitly.
C) Create a flip-consistency test question whose PURPOSE is to force using the INVERSE of a stated support relation.

Allowed normalized relations:
left, right, above, below, upper-left, upper-right, lower-left, lower-right, overlap

Compass: north/up/upper/top->above, south/down/lower/bottom->below, west/left->left, east/right->right,
NW->upper-left, NE->upper-right, SW->lower-left, SE->lower-right.
Clock: 12->above, 1/2->upper-right, 3->right, 4/5->lower-right, 6->below, 7/8->lower-left, 9->left, 10/11->upper-left.

Return ONLY JSON in this schema:

{{
  "used_order_fallback": false,
  "relations_direct": [
    {{"head":"G","relation":"right","tail":"D","source_sentence":"<verbatim support sentence>"}}
  ],
  "variants": {{
    "simple":   {{"support_text":"...", "question":"..."}},
    "hinted":   {{"support_text":"...", "question":"..."}},
    "canonical":{{
      "support_text":"<ONLY normalized direct relations, one per line: X is <relation> of Y>",
      "question":"<explicit relation query>"
    }}
  }},
  "flip_consistency": {{
    "flipped_question": "<question asking inverse direction or original if not possible>",
    "flip_applied": true,
    "reference_relation": {{"head":"E","relation":"left","tail":"G"}},
    "reason": "<short explanation>"
  }}
}}

PRIMARY RULE (DIRECT-ONLY): Add a relation ONLY if explicitly stated in a support sentence. Do NOT add inverse or transitive relations. head/tail must be single capital letters A-Z. relation must be exactly one of the allowed labels. source_sentence MUST be copied verbatim.

SECONDARY (ORDER-HEURISTIC FALLBACK; only if PRIMARY produces zero relations):
- Scan SUPPORT SENTENCES top-to-bottom; in the first sentence with two single-letter entities, take FIRST as E1, SECOND as E2, output exactly ONE relation (E1, right, E2).
- Set source_sentence to that sentence verbatim. Set used_order_fallback=true.

VARIANT RULES: do not add facts; canonical.support_text contains ONLY normalized direct relations.

FLIP CONSISTENCY: Pick a reference relation (H, r, T); construct flipped_question asking for the relation of T to H so the solver must output INVERSE(r). If the QUESTION already asks for that direction, set flip_applied=false and reuse original question.

{SEMANTICS_BLOCK}

SUPPORT SENTENCES:
<<<SUPPORT>>>
{support_block}
<<<END SUPPORT>>>

QUESTION:
<<<QUESTION>>>
{question}
<<<END QUESTION>>>
""".strip()


def prompt_hard_language(text: str) -> str:
    return f"""
Analyze the TEXT below and extract ONLY phrases that make spatial reasoning genuinely difficult for a small model (Qwen-3-32B). Be VERY strict.

Hard categories (with difficulty ranges):
1) CLOCK POSITIONS ("4 o'clock", "between 4 and 5 o'clock", "9 position of a clock face"): 0.70-0.95
2) COMPOSITIONAL/DIAGONAL ("lower left", "northwest", "diagonally to the upper left"): 0.50-0.80
3) GENUINELY AMBIGUOUS multi-clause sentences: 0.50-0.80
4) SPATIALLY VAGUE relational words ("parallel", "on the same plane", "side by side", "in a horizontal line with X on the right"): 0.40-0.65
5) FILLER/DISTRACTOR phrases ("with a small gap between them", "over there", "both there"): 0.20-0.40
6) UNUSUAL VERB FORMS ("presents right to Y", "sitting in the left direction of D"): 0.35-0.55

Easy (DO NOT flag): simple cardinal directions (above, below, left of, right of), "X is above Y", "to the left of it", 45-degree angle descriptions when unambiguous.

Return ONLY JSON:
{{
  "items": [
    {{"span":"<exact phrase from text>", "type":"clock|direction|ambiguity", "difficulty": 0.0}}
  ]
}}

Rules:
- difficulty MUST be a float in [0,1].
- MOST texts should return 0-2 items.
- Do NOT flag simple directions.
- Do NOT invent phrases not in the text.

TEXT:
<<<TEXT>>>
{text}
<<<END TEXT>>>
""".strip()
