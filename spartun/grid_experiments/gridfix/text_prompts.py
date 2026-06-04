"""
Text-only and text-with-triples prompts — lifted verbatim from
textonly.ipynb (build_*_text_only_prompt and build_*_text_relations_prompt),
plus the few-shot examples it uses, so the comparison is apples-to-apples
with your existing text baseline.
"""

from __future__ import annotations

from typing import Any, Dict, List


_YN_FEWSHOT = """\
── EXAMPLE A ──
Story: "A medium red star is covered by a block called HHH. We have a block named LLL. \
South of and to the west of another block named KKK there is block HHH. Disconnected from and \
farther from this block is block KKK with a little grey pentagon and a large grey pentagon. \
To the north of the large grey pentagon there is a large purple pentagon. It is covered by block KKK. \
North of a large grey hexagon is the large grey pentagon. The large grey hexagon is inside and \
touching block KKK. Block KKK covers a little purple hexagon."
Question: "Are all medium red stars south of the little grey pentagon?"
Candidates: Yes, No
Step-by-step reasoning:
  1. The medium red star is inside block HHH.
  2. Block HHH is south of and to the west of block KKK (stated explicitly).
  3. The little grey pentagon is inside block KKK.
  4. Because block KKK is north of block HHH, everything inside KKK (including the little grey
     pentagon) is north of everything inside HHH (including the red star).
  5. Therefore the red star IS south of the little grey pentagon.
Answer: {"justification": "Block HHH is south of block KKK, so the red star inside HHH is south of the little grey pentagon inside KKK.", "selected_option": "Yes"}

── EXAMPLE B ──
Story: "We have two blocks, named AAA and BBB. Block AAA contains a medium yellow square and \
covers a blue square. Another medium yellow square is over medium yellow square number one. \
This thing is inside block AAA. Medium yellow square number one is over the blue object. \
Above, disconnected from and in front of block BBB is block AAA. Block BBB covers a medium black \
square and contains another medium black square."
Question: "Are all blue squares above all medium black things?"
Candidates: Yes, No
Step-by-step reasoning:
  1. The blue square is inside block AAA.
  2. Both medium black squares are inside block BBB.
  3. Block AAA is explicitly stated to be above block BBB.
  4. By containment inheritance, objects inside AAA are positioned above objects inside BBB.
  5. Therefore the blue square is above both medium black squares.
Answer: {"justification": "Block AAA is above block BBB, so the blue square inside AAA is above the medium black squares inside BBB.", "selected_option": "Yes"}
"""

_FR_FEWSHOT = """\
── EXAMPLE A ──
Story: "There exist three boxes, named one, two and three. A medium yellow apple is inside box one. \
Box one covers another medium yellow apple. Below box three there is it. Disconnected from and to \
the right of this box there is box three with a medium orange apple. Another medium orange apple \
and another medium orange apple are in this box. Medium orange apple number two is above medium \
orange apple number one. Over medium orange apple number three there is medium orange apple number one."
Question: "Where is box three relative to medium yellow apple number one?"
Candidates: above, below, left, right, front, behind, near, far, dc, ec, po, tpp, ntpp, tppi, ntppi
Step-by-step reasoning:
  1. Medium yellow apple number one is inside box one (containment: tpp or ntpp with box one).
  2. Box three is ABOVE and to the RIGHT of box one (from "below box three there is [box one]"
     and "to the right of this box there is box three").
  3. Box three is DISCONNECTED from (dc) box one.
  4. Since box three does not contain the yellow apple (it contains orange apples) and does not
     overlap box one, box three is DC with respect to the apple.
  5. Because box three is above and to the right of box one, and the apple is inside box one,
     box three is also ABOVE and to the RIGHT of the apple.
  6. No near/far, ec, po, or containment between box three and the yellow apple.
Answer: {"justification": "Box three is above and right of box one and is DC from it; the yellow apple inside box one inherits these relations.", "selected_option": ["RIGHT", "ABOVE", "DC"]}

── EXAMPLE B ──
Story: "A block named HHH contain a medium grey thing and a red hexagon. The grey thing is below \
the red object. This thing is above and touches a medium purple hexagon. The medium purple hexagon \
is covered by block HHH."
Question: "Where is block HHH regarding the purple object?"
Candidates: above, below, left, right, front, behind, near, far, dc, ec, po, tpp, ntpp, tppi, ntppi
Step-by-step reasoning:
  1. The medium purple hexagon is covered by block HHH → tpp (touching the boundary, #touch-edge).
  2. Block HHH is the container; the purple hexagon is inside on the edge.
  3. A container that has an object touching its inner edge has relation TPPI with that object.
  4. No directional relation should be stated when a containment relation holds.
Answer: {"justification": "The purple hexagon touches the inner edge of block HHH, so HHH is TPPI with respect to the purple hexagon.", "selected_option": ["TPPI"]}
"""


def _cand_str(candidates: List[str]) -> str:
    return ", ".join(candidates) if candidates else "(none)"


_REL_TO_LONG = {
    "above": "above", "below": "below",
    "left": "left", "right": "right",
    "north": "above", "south": "below",
    "east": "right",  "west": "left",
    "front": "front", "behind": "behind",
    "near": "near",   "far": "far",
    "dc": "disconnected",
    "ec": "externally-connected",
    "po": "partially-overlapping",
    "tpp":  "tangential-proper-part",
    "ntpp": "non-tangential-proper-part",
    "tppi": "tangential-proper-part-inverse",
    "ntppi":"non-tangential-proper-part-inverse",
    "touching":"externally-connected",
    "touches": "externally-connected",
}


def _relations_to_lines(relations: Any) -> List[str]:
    """Format triples as `{head: X, relation: Y, tail: Z}` for the
    triples-based reasoning pipelines."""
    out = []
    if not relations:
        return out
    if isinstance(relations, str):
        return [relations]
    for r in relations:
        if isinstance(r, str):
            out.append(r)
        elif isinstance(r, dict):
            h = r.get("head") or r.get("head_id") or ""
            rel = (r.get("relation") or r.get("relation_type") or "").lower()
            t = r.get("tail") or r.get("tail_id") or ""
            if h and rel and t:
                pred = _REL_TO_LONG.get(rel, rel)
                out.append(f"{{head: {h}, relation: {pred}, tail: {t}}}")
    return out


# ---------------------------------------------------------------------------
# YN
# ---------------------------------------------------------------------------

def build_yn_text_only_prompt(story: List[str], question: str,
                              candidates: List[str]) -> str:
    story_text = " ".join(s.strip() for s in story
                          if isinstance(s, str) and s.strip())
    return f"""\
You are a spatial reasoning expert. Answer YES/NO questions about a scene described in a story.

RULES:
- Read the story carefully and reason step by step.
- Think about what each sentence tells you about spatial relationships (above/below, inside/outside,
  connected/disconnected, directions).
- Your final answer must be one of the provided candidates.
- Output ONLY valid JSON – no preamble, no explanation outside the JSON.
- JSON schema (strict):
  {{"chain_of_thought": "...", "selected_option": "Yes or No", "justification": "one sentence"}}

WORKED EXAMPLES:
{_YN_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Story: {story_text}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""


def build_yn_text_relations_prompt(story: List[str], relations: Any,
                                   question: str,
                                   candidates: List[str]) -> str:
    story_text = " ".join(s.strip() for s in story
                          if isinstance(s, str) and s.strip())
    rels = _relations_to_lines(relations)
    rel_block = "\n".join(f"  - {r}" for r in rels) if rels else "  (none extracted)"
    return f"""\
You are a spatial reasoning expert. Answer YES/NO questions using a story AND a list of extracted
spatial relations.

RULES:
- The relation list gives you symbolic triples: <entity> <relation> <entity>.
  Relations: above, below, left, right, front, behind, near, far, dc, ec, po, tpp, ntpp, tppi, ntppi.
- If the story and the relation list conflict, prefer the relation list.
- Think step by step.
- Your final answer must be exactly one candidate.
- Output ONLY valid JSON – no text outside the JSON block.
- JSON schema (strict):
  {{"chain_of_thought": "...", "selected_option": "Yes or No", "justification": "one sentence"}}

WORKED EXAMPLES:
{_YN_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Story: {story_text}

Extracted spatial relations:
{rel_block}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""


# ---------------------------------------------------------------------------
# FR
# ---------------------------------------------------------------------------

def build_fr_text_only_prompt(story: List[str], question: str,
                              candidates: List[str]) -> str:
    story_text = " ".join(s.strip() for s in story
                          if isinstance(s, str) and s.strip())
    return f"""\
You are a spatial reasoning expert. Answer spatial fill-in questions.
The answer may require MULTIPLE labels from the candidates (e.g. a box can be ABOVE + RIGHT + DC
relative to another object simultaneously).

RULES – READ CAREFULLY:
1. Directional relations (above/below/left/right/front/behind) describe the position of the
   QUERY ENTITY relative to the REFERENCE ENTITY.
2. Topological relations:
   - dc  = completely disconnected
   - ec  = externally connected (touching borders, no shared interior)
   - po  = partial overlap
   - tpp = tangential proper part – query IS INSIDE reference, touching boundary
   - ntpp= fully inside, not touching boundary
   - tppi= tpp inverse (reference is inside query)
   - ntppi= ntpp inverse
3. CONTAINMENT RULE: if a containment relation holds, do NOT also output directional labels.
4. Inheritance rule: if A is inside X and X is above Y, then A is above Y.
5. Select ALL relations from the candidates that are simultaneously true.
- Output ONLY valid JSON. Schema (strict):
  {{"chain_of_thought": "...", "selected_option": ["LABEL", ...], "justification": "one sentence"}}

WORKED EXAMPLES:
{_FR_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Story: {story_text}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""


def build_yn_triples_only_prompt(relations: Any, question: str,
                                 candidates: List[str]) -> str:
    """YN — extracted relation triples are the ONLY input. No story."""
    rels = _relations_to_lines(relations)
    rel_block = "\n".join(f"  - {r}" for r in rels) if rels else "  (none extracted)"
    return f"""\
You are a spatial reasoning expert. Answer a YES/NO question using ONLY the
list of extracted spatial relations below. There is NO story — work from the
triples and the inference rules.

RULES:
- Each triple has the form: <entity> <relation> <entity>.
- Allowed relations: above, below, left, right, front, behind, near, far,
  dc, ec, po, tpp, ntpp, tppi, ntppi.
- Inverses:  above↔below, left↔right, front↔behind, tpp↔tppi, ntpp↔ntppi.
- Symmetric: near, far, dc, ec, po, touching.
- Containment inheritance: if X is inside container A (tpp/ntpp), and A has
  some directional/topology/proximity relation R to entity Y, then X has R to Y.
- Transitive nesting: if X is in A and A is in B, then X is in B (ntpp).
- Reason step by step.
- Output ONLY valid JSON. Schema:
  {{"chain_of_thought": "...", "selected_option": "Yes or No",
    "justification": "one sentence"}}

WORKED EXAMPLES:
{_YN_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Extracted spatial relations:
{rel_block}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""


def build_fr_triples_only_prompt(relations: Any, question: str,
                                 candidates: List[str]) -> str:
    """FR — extracted relation triples are the ONLY input. No story."""
    rels = _relations_to_lines(relations)
    rel_block = "\n".join(f"  - {r}" for r in rels) if rels else "  (none extracted)"
    return f"""\
You are a spatial reasoning expert. Answer a spatial fill-in question using
ONLY the list of extracted relations below. There is NO story.

RULES:
1. Allowed labels (multi-select):
   above, below, left, right, front, behind, near, far,
   dc, ec, po, tpp, ntpp, tppi, ntppi.
2. Inverses:  above↔below, left↔right, front↔behind, tpp↔tppi, ntpp↔ntppi.
3. Symmetric: near, far, dc, ec, po.
4. CONTAINMENT RULE: if a containment relation holds between the two entities,
   do NOT also output directional labels.
5. Containment inheritance + transitive nesting apply.
6. Select ALL labels true simultaneously between the SUBJECT and the REFERENCE.
- Output ONLY valid JSON:
  {{"chain_of_thought": "...", "selected_option": ["LABEL", ...],
    "justification": "one sentence"}}

WORKED EXAMPLES:
{_FR_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Extracted spatial relations:
{rel_block}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""


def build_fr_text_relations_prompt(story: List[str], relations: Any,
                                   question: str,
                                   candidates: List[str]) -> str:
    story_text = " ".join(s.strip() for s in story
                          if isinstance(s, str) and s.strip())
    rels = _relations_to_lines(relations)
    rel_block = "\n".join(f"  - {r}" for r in rels) if rels else "  (none extracted)"
    return f"""\
You are a spatial reasoning expert. Answer spatial fill-in questions using a story AND a list of
extracted spatial relations.

RULES – READ CAREFULLY:
1. The relation list gives symbolic triples: <entity> <relation> <entity>.
2. Directional relations describe the FIRST entity relative to the SECOND.
3. Topology: dc, ec, po, tpp, ntpp, tppi, ntppi (containment + overlap).
4. CONTAINMENT RULE: if a containment relation holds, do NOT also output directional labels.
5. Inheritance: an entity inside a container inherits the container's external relations.
6. If story and relations conflict, PREFER the relations list.
7. Select ALL candidates that are simultaneously true.
- Output ONLY valid JSON. Schema (strict):
  {{"chain_of_thought": "...", "selected_option": ["LABEL", ...], "justification": "one sentence"}}

WORKED EXAMPLES:
{_FR_FEWSHOT}
────────────────────────────────────────────────────────────
NOW ANSWER THE FOLLOWING:

Story: {story_text}

Extracted spatial relations:
{rel_block}

Question: {question}
Candidates: {_cand_str(candidates)}

Think step by step, then output JSON.
"""
