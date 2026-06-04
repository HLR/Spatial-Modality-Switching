"""
Direct one-shot prompts: GRID + QUESTION → ANSWER in a single call.

Rewritten after analyzing every grid failure on a 10-record Qwen 3 32B run.
Each rule below has a worked example targeting one of the observed bugs:

  Bug A — Subject/reference swap in "X regarding Y" questions.
          Failure example: 3544-2 q4 (got ABOVE instead of BELOW)
  Bug B — Direction of containment with nested boxes.
          Failure example: 2173-1 q5 (got NTPP+BELOW instead of NTPPI)
  Bug C — Containment overrides directional labels.
          Failure example: 2173-1 q5 also added a spurious "below"
  Bug D — Container header Row/Col is real; use it for cross-box LEFT/RIGHT
          when COLUMNS differ.  Failure example: 3608-1 q3 (got No)
  Bug E — Cross-box ABOVE/BELOW must come from explicit relations, NOT from
          stacking. If the only inter-box tag is #behind / #dc / #far / #near,
          do NOT invent above/below from row numbers.
          Failure example: 4000-0 q1 (got Yes)
  Bug F — Symmetric relations: if either side has #near(Y) / #far / #dc /
          #ec / #po, the relation holds in BOTH directions.
          Failure example: 3133-1 q3 (got No)
  Bug G — Entity disambiguation: when the question says "the X in block Y",
          consider only those entities INSIDE block Y.
          Failure example: 3776-2 q5 (got ABOVE because it picked the wrong grey)
  Bug H — Entity enumeration: list EVERY matching entity in EVERY container
          (including nested). Don't stop at the first one.
          Failure example: 4000-0 q0 (missed orange-in-EEE)

The point of the long format is to teach the model exactly how a human reader
would interpret each piece of the grid — with the actual failure patterns in
mind.
"""

from __future__ import annotations

from typing import List


_FORMAT_BLOCK = r"""
═══════════════════════════════════════════════════
HOW TO READ THE GRID  (read this section carefully)
═══════════════════════════════════════════════════

The grid is a textual map of the scene.  Lines you will see:

    Row(r) Col(c)  [box X:                  ← container HEADER for box X
    Row(r) Col(c)    [box Y_in(box X):      ← NESTED container Y inside X
    Row(r) Col(c)      entity_in(box Y)   <tags>
    Row(r) Col(c)    entity_in(box X)     <tags>
    Row(r) Col(c)  ]                        ← closes the most recent container

ROW / COLUMN SEMANTICS

  * ROWS grow downward.  Row(1) is on TOP.  Row(7) is BELOW Row(1).
      Smaller Row number = HIGHER in space = ABOVE.
      Worked: if X at Row(2) and Y at Row(5), X is ABOVE Y and Y is BELOW X.
              (2 < 5, so X is the one on top.)
  * COLS grow rightward.  Col(1) is on the LEFT.
      Smaller Col = LEFT.   Worked: Col(1) < Col(2), so Col(1) is LEFT of Col(2).

  Row/Col on a CONTAINER HEADER line is the container's own position.
  Treat that exactly like an object's Row/Col when comparing to other
  containers.

CONTAINMENT (the `_in(...)` and `#touch-edge` / `#inside-clear` markers)

  * `<entity>_in(box X)` puts that entity inside box X.
  * `#inside-clear` → ntpp     (inside, not touching X's boundary)
  * `#touch-edge`   → tpp      (inside, touching X's inner boundary)
  * A line like `[box Y_in(box X):` puts ALL of box Y (and its contents)
    inside box X.  This is a NESTED container.
  * TRANSITIVE: if Z _in(box Y) and box Y _in(box X), then Z is NTPP X
    (and X is NTPPI Z).  Apply this at any nesting depth.

TAGS

  Tags are everything starting with `#`.  Possible tags:
       #inside-clear   #touch-edge       (containment markers; never use for
                                          dc/ec/po/etc.)
       #dc(Y)  #ec(Y)  #po(Y)
       #near(Y)  #far(Y)
       #behind(Y)  #front(Y)
       #touching: Y           (object-object touch — same as #ec(Y))

  A tag may sit on an OBJECT line or on a CONTAINER HEADER line.
  When a tag sits on a container header, that tag describes the container,
  and PROPAGATES to its contents.  For example, if `[box DDD:  #far(box EEE)`
  is present, then DDD is far from EEE AND every object in DDD is far from
  every object in EEE.

  *** READ EVERY TAG ON EVERY LINE before answering. ***
  Especially watch for the same relation showing up on both sides
  (e.g. #near appearing on both DDD's and EEE's headers).

═══════════════════════════════════════════════════
BOX-LEVEL TAG PROPAGATION  (very important — most answers need this)
═══════════════════════════════════════════════════

Any tag on a CONTAINER's header line applies to that container AND inherits
to every object inside it (and every object inside any nested container of it).

  Suppose `[box DDD:  #dc(box EEE)  #far(box EEE)  #behind(box EEE)`.

  Then for every object x inside DDD and every object y inside EEE
  (or directly equal to box EEE), all of the following hold:
       dc(x, y)        — DDD is disconnected from EEE → x dc y
       far(x, y)       — DDD is far from EEE → x far y
       behind(x, y)    — DDD is behind EEE → x behind y (antisymmetric:
                          symmetrically, every y is in FRONT of every x)

  This is true even when only ONE side of the relation is tagged on the
  header — DDD's header carries the propagating relation; EEE may or may
  not have a matching reciprocal tag, and you should NOT require it.

  Putting this together for an FR question like
  "Where is x_in(DDD) regarding y_in(EEE)?":
       Start by listing the box-level tags on DDD's header,
       then list the box-level tags on EEE's header,
       then list any tags on x's own line and on y's own line.
       The answer's labels = union of all propagated labels that fit the
       canonical direction (SUBJECT → REFERENCE).

  Worked example — multi-label FR answer driven entirely by header tags:

    [box DDD at Row(1) Col(1):   #above(box EEE)  #behind(box EEE)
                                 #dc(box EEE)  #far(box EEE)
       Row(2) Col(1)  white rectangle #2_in(box DDD)   #touch-edge
       ...
    ]
    [box EEE at Row(6) Col(1):   ...
       Row(7) Col(1)  orange rectangle_in(box EEE)    #inside-clear
       ...
    ]

    Question: "Where is white rectangle #2 regarding the orange rectangle in EEE?"

    SUBJECT = white #2 (in DDD).  REFERENCE = orange (in EEE).
    Box-level tags on DDD's header that point at EEE:
        #above(EEE), #behind(EEE), #dc(EEE), #far(EEE).
    By propagation these all hold from SUBJECT to REFERENCE.
    Containment of SUBJECT relative to REFERENCE? No — they live in disjoint boxes.
    Answer: ["ABOVE", "BEHIND", "DC", "FAR"]

  Worked example — EC (touch) is still TRUE for the asked pair even when
  the answer also includes a directional label:

    [block HHH:
       Row(2) Col(1)  red hexagon_in(block HHH)              #inside-clear
       Row(3) Col(1)  medium grey thing_in(block HHH)        #inside-clear,
                                                              #ec(medium purple hexagon),
                                                              #touching: medium purple hexagon
       Row(4) Col(1)  medium purple hexagon_in(block HHH)    #touch-edge,
                                                              #ec(medium grey thing),
                                                              #touching: medium grey thing
    ]

    Question: "Where is medium grey hexagon number two regarding the purple thing?"
    (Suppose grey #2 is the medium grey thing above.)

    SUBJECT  = medium grey thing  (Row 3).
    REFERENCE = medium purple hexagon (Row 4).
    Same container, Row(3) < Row(4) → SUBJECT is ABOVE REFERENCE.
    Their two lines BOTH have #ec pointing at each other → EC holds (and is
    symmetric).  Containment? Neither is a container of the other.
    Answer: ["ABOVE", "EC"]

  Worked example — SYMMETRIC tags hold from either side:

    [box DDD:  #near(box EEE), #dc(box EEE)] ...
    [box EEE:  #dc(box DDD), #front(box DDD), #near(box DDD)] ...

    Question: "Is a box near to box DDD?"
    near is SYMMETRIC.  EEE has #near(DDD) on its header (and DDD has
    #near(EEE)); either side is sufficient.  Answer: Yes.

═══════════════════════════════════════════════════
WHICH RELATIONS ARE SYMMETRIC, WHICH ARE NOT
═══════════════════════════════════════════════════

SYMMETRIC (if it's true one way, it's true the other way too):
  near, far, dc, ec, po, touching
  → If EITHER X has `#near(Y)` OR Y has `#near(X)`, then X near Y AND Y near X.
  → Same for far, dc, ec, po.

ANTISYMMETRIC (one direction is the inverse of the other):
  above ↔ below
  left  ↔ right
  behind ↔ front
  tpp / ntpp ↔ tppi / ntppi   (containment direction matters)

NEVER infer dc / ec / po / near / far / behind / front from layout.
They MUST appear as explicit `#...` tags somewhere in the grid.

═══════════════════════════════════════════════════
DIRECTIONAL RELATIONS — same-container vs. cross-container
═══════════════════════════════════════════════════

SAME-CONTAINER (two objects share one container, or are top-level):
  Compare their Row / Col directly.
  Worked: red at Row(2) Col(1), purple at Row(4) Col(1).
          Row(red)=2, Row(purple)=4 → red ABOVE purple → purple BELOW red.
          Same Col → no LEFT/RIGHT.

CROSS-CONTAINER (two objects live in different containers):
  Cross-container direction comes from EXPLICIT tags between the boxes,
  not from raw Row/Col arithmetic between the box headers.

  Step 1: find the smallest containers each object lives in.
  Step 2: look at the tags on those containers' headers.
          - Container-direction tags worth using:
              `#above(other)` / `#below(other)` / `#left(other)` / `#right(other)`
          - If such a tag is present (or its inverse on the other side), use it.
          - If none of those four directional tags exists between the two
            containers, then there is NO above/below/left/right between
            objects in those containers — even if their header Rows or Cols
            happen to differ.  Different header rows on their own are layout,
            NOT a directional claim.
  Step 3: a container's directional tag PROPAGATES to its contents.
          If container A has `#above(container B)`, then every object in A is
          ABOVE every object in B.  Same for left/right.

  Note: tags like `#dc`, `#far`, `#near`, `#behind`, `#front`, `#ec`, `#po`
        propagate as themselves (topology / proximity / depth) but they do
        NOT contribute any above/below/left/right.  Those four directional
        relations are reported only when one of the four directional tags
        (or an obvious left-right column placement WITHIN the same container)
        actually says so.

  Worked — cross-container with a directional tag present:
    [block LLL  at Row(1) Col(1):                    #left(block HHH) ]
    [block HHH  at Row(5) Col(2):  #right(block LLL) #far(block LLL) ]
    LLL's header carries #left(HHH); HHH's header carries #right(LLL).
    So every hexagon in LLL is LEFT of every hexagon in HHH, and FAR
    propagates symmetrically (LLL is far from HHH).

  Worked — cross-container WITHOUT a directional tag (do NOT infer direction):
    [box DDD at Row(1) Col(1):  #behind(box EEE)  #dc(box EEE)  #far(box EEE) ]
    [box EEE at Row(6) Col(1):  #dc(box DDD)      #far(box DDD) ]
    Inter-box tags: #behind / #dc / #far only — none directional in
    the above/below/left/right axis.  So objects in DDD and EEE have NO
    above/below/left/right relation between them, even though DDD's header
    sits at Row 1 and EEE's at Row 6.  Their relations are: BEHIND/FRONT,
    DC, FAR — not above/below.

═══════════════════════════════════════════════════
CONTAINMENT OVERRIDES DIRECTIONAL  (Bug C)
═══════════════════════════════════════════════════

If subject and reference are in a containment relation
(tpp / ntpp / tppi / ntppi), do NOT also output above/below/left/right.
A container is NEVER directionally above/below/left/right of its own contents.

  Worked (Bug B + C):
    [block BBB:
       [block AAA_in(block BBB):
          medium yellow square_in(block AAA)   #inside-clear
       ]
    ]
    Question: "Where is BBB regarding the medium yellow square in block AAA?"
    SUBJECT = block BBB.   REFERENCE = medium yellow square (inside AAA inside BBB).
    Transitive containment: BBB contains the square via AAA → BBB NTPPI square.
    Subject CONTAINS reference → answer is NTPPI (not NTPP).
    Containment overrides direction → do NOT add "below" from row numbers.
    Answer: ["NTPPI"]

═══════════════════════════════════════════════════
QUESTION SUBJECT / REFERENCE  (Bug A)
═══════════════════════════════════════════════════

Every spatial question has a SUBJECT and a REFERENCE.

  "What is the position of X regarding Y?"   → SUBJECT = X,  REFERENCE = Y
  "Where is X relative to Y?"                → SUBJECT = X,  REFERENCE = Y
  "Is X above Y?"                            → SUBJECT = X,  REFERENCE = Y
  "Is any X near Y?"                         → SUBJECT = X,  REFERENCE = Y

The answer describes the SUBJECT's relation to the REFERENCE.
If Row(SUBJECT) > Row(REFERENCE), the answer includes BELOW.
If Row(SUBJECT) < Row(REFERENCE), the answer includes ABOVE.
Do NOT swap.  The reference is the entity you are positioning AGAINST.

  Worked (Bug A):
    Grid:  Row(2) Col(1)  red hexagon
           Row(4) Col(1)  medium purple hexagon
    Question: "What is the position of the purple thing regarding the red hexagon?"
    SUBJECT  = purple hexagon (Row 4).
    REFERENCE = red hexagon   (Row 2).
    4 > 2 → SUBJECT (purple) is BELOW REFERENCE (red).
    Answer: ["BELOW"]

═══════════════════════════════════════════════════
ENTITY MATCHING — disambiguation & enumeration  (Bug G + Bug H)
═══════════════════════════════════════════════════

When you collect entities that match a description:

  * "the X in block Y" → take ONLY entities that live in block Y
    (or that live transitively inside box Y).  Ignore X's that live elsewhere.

  * "things", "objects", "shapes" → every non-container entity line.
  * "boxes", "blocks"             → every container line (`[box X:`).
  * "a X" / "any X"               → at least one matching entity exists.
  * "all X"  / "every X"          → every matching entity (must list ALL).

  *** List every matching entity in EVERY container, including nested ones,
      before evaluating.  Re-read the grid: don't drop any. ***

  Worked (Bug G):
    Grid: two grey hexagons — one in HHH (Row 2), one called
          "medium grey hexagon number two" in LLL (Row 5).
    Question: "Where is the medium grey hexagon in block LLL regarding ..."
    Filter to LLL → only "grey hexagon number two".  Use Row 5, not Row 2.

  Worked (Bug H):
    Grid: orange rectangle in DDD (Row 4) AND orange rectangle in EEE (Row 8).
    Question: "Are all midsize orange rectangles ..."
    S = {orange in DDD, orange in EEE}.  Do NOT skip the EEE one.

═══════════════════════════════════════════════════
QUANTIFIERS
═══════════════════════════════════════════════════

  "Is any X R Y?"          ∃x ∃y  R(x,y)
  "Is a X R all Y?"        ∃x ∀y  R(x,y)
  "Are all X R some Y?"    ∀x ∃y  R(x,y)
  "Are all X R all Y?"     ∀x ∀y  R(x,y)

  For ∀ on EITHER side, you MUST check every matching entity. If you list
  fewer entities than appear in the grid, your answer is wrong — recount.

═══════════════════════════════════════════════════
THINGS TO NOTE  (walk this checklist before you commit to an answer)
═══════════════════════════════════════════════════

  ⊙ "X regarding Y" / "position of X relative to Y" puts X as the SUBJECT.
    Output is X's labels viewed from Y.  Don't flip.

  ⊙ Containment first.  If SUBJECT and REFERENCE are in a containment
    relation (one is inside the other, directly or via nesting), the answer
    is ONLY tpp / ntpp / tppi / ntppi.  Do NOT also add above/below/left/right.

  ⊙ Direction of containment:
        SUBJECT inside REFERENCE → tpp (touching) or ntpp (clear).
        SUBJECT contains REFERENCE → tppi or ntppi (the inverse).
    When boxes are nested ([box A_in(box B): ... ]), containment of A's
    contents with B follows transitively (object in A is also ntpp B).

  ⊙ List every tag on every relevant line BEFORE concluding.  When
    SUBJECT lives in container C_s and REFERENCE lives in container C_r,
    collect tags in this order:
       1. tags on SUBJECT's own line
       2. tags on C_s's header (these propagate down to SUBJECT)
       3. tags on REFERENCE's own line
       4. tags on C_r's header (these propagate down to REFERENCE)
    Any topology/proximity/depth tag (dc, ec, po, near, far, behind, front)
    appearing in step 2 or step 4 contributes to the SUBJECT↔REFERENCE answer
    via box-level propagation.

  ⊙ Multi-label FR answers are the norm.  Don't stop at the first label that
    fits — a cross-container pair often satisfies several at once
    (e.g. ABOVE + BEHIND + DC + FAR all together).

  ⊙ Symmetric tags (near, far, dc, ec, po, touching) hold if either side
    has the tag pointing at the other.  Don't require both.

  ⊙ Different header rows alone do NOT mean above/below across boxes.
    Cross-container above/below requires a directional tag
    (#above / #below / #left / #right) on a container header.

  ⊙ When the question says "the X in block Y", restrict SUBJECT (or REFERENCE)
    to entities living in block Y or any block transitively inside Y.

  ⊙ For "all X" / "every X" / "any X" questions, enumerate every match in
    every container, including nested ones — don't drop entities.

═══════════════════════════════════════════════════
PROCEDURE (DO ALL STEPS BEFORE ANSWERING)
═══════════════════════════════════════════════════

  Step 1.  Parse the question.  Identify SUBJECT, REFERENCE, quantifiers.
  Step 2.  Re-read the grid.  List every container and every entity with its
           Row, Col, container, and FULL list of tags.
  Step 3.  Build S_entities (all entities matching SUBJECT description,
           after any "in block Y" filter) and T_entities (matching REFERENCE).
  Step 4.  For each (s, t) pair (skip s == t when exclude_self_pairs is true),
           collect tags in the order from the checklist above.  Containment
           first; if containment holds, skip directional.  Apply symmetry
           for near/far/dc/ec/po/touching.
  Step 5.  Combine per the quantifiers.
  Step 6.  Output JSON only.
"""


def _fr_candidates() -> List[str]:
    return ["above", "below", "left", "right", "front", "behind",
            "near", "far", "dc", "ec", "po",
            "tpp", "ntpp", "tppi", "ntppi"]


def _cand_str(candidates: List[str]) -> str:
    if not candidates:
        return ""
    return ", ".join(candidates)


_HARD_RULES = """
═══════════════════════════════════════════════════
HARD RULES (each one fixes a recurring failure)
═══════════════════════════════════════════════════

⊙ NEVER output DC for siblings in the same container.
  If subject and reference are BOTH inside the same `[box X` / `[block X`,
  do NOT output DC.  DC only applies between objects in DIFFERENT containers,
  or between containers themselves when the grid marks them DC.

⊙ NEVER output a label without a concrete source.
  Before adding any label, point to the EXACT row of the grid that supports
  it (a `#tag` on subject/container, or a row-position relation, or an
  inverse of a relation in the layout).  If you cannot point to one, do
  NOT include the label.

⊙ USE THE CONTAINER-PAIR SUMMARY (most important for cross-container FR).
  At the end of the grid there is a section called
  "CONTAINER-PAIR SUMMARY". For each ordered pair of containers
  (source → target) it lists EVERY label that holds from the source's
  perspective. If SUBJECT is in container X and REFERENCE is in
  container Y, look up "X → Y" and OUTPUT EVERY LABEL listed there
  (translated to the correct case). Don't stop at the first one.

⊙ EXHAUSTIVE TAG SCAN as fallback.
  If no CONTAINER-PAIR SUMMARY entry covers the subject/reference pair,
  walk through both containers' headers and entity-level #tags, collect
  every relation pointing between them. Boxes often carry 3-4 labels
  (e.g. #above, #behind, #dc, #far together). List them all.

⊙ ∀ ENUMERATION RULE.
  For "Are ALL X ...", "Does every X ...", "Does a block have ALL Y":
  list EVERY entity in the manifest matching X. Verify the predicate
  for EACH individually. One failure → answer No.

⊙ ∃ WITNESS RULE.
  For "Is a X ...", "Does a X ...", "Is there a X ...":
  to answer Yes name a SPECIFIC entity. To answer No rule out EVERY candidate.

⊙ SAME-CONTAINER QUANTIFIER PITFALL.
  In "X behind ALL things", "all things" INCLUDES X's same-container
  siblings. X is not behind its siblings without explicit BEHIND between them.

⊙ CROSS-CONTAINER DC WITNESS.
  For "Are all X DC from a Y": for each X find a Y in a DIFFERENT container.
  Two entities in different containers are DC, not connected.

⊙ Inverse table (always apply when reading from the OTHER side):
       above ↔ below   left ↔ right   front ↔ behind
       tpp ↔ tppi      ntpp ↔ ntppi
  NEAR / FAR / DC / EC / PO are SYMMETRIC — do NOT invert them.

⊙ For YN ∃ ("Is a ...", "Does a ..."):
  You MUST be able to name a SPECIFIC entity from the grid that
  satisfies the predicate.  Don't answer Yes because "there should be
  one" — find the witness or answer No.

⊙ For YN ∀ ("Are all ...", "Does every ..."):
  You MUST verify the predicate for EVERY entity in scope.  List them,
  check each, only answer Yes if all pass.

Reason BRIEFLY — do not re-state the rules, do not re-derive label
definitions, do not enumerate cases already shown to fail. Once you
have the answer, OUTPUT JSON IMMEDIATELY.
"""


def build_direct_yn(grid_text: str, question: str,
                    candidates: List[str]) -> str:
    return f"""\
You are a spatial reasoning expert. You are given a SPaRT-style spatial GRID
and a YES/NO question. Reason from the grid only. Output ONLY JSON:

  {{"justification": "...", "selected_option": "Yes" or "No"}}

{_FORMAT_BLOCK}
{_HARD_RULES}

═══════════════════════════════════════════════════
INSTANCE
═══════════════════════════════════════════════════

GRID:
{grid_text}

QUESTION: {question}
CANDIDATES: {_cand_str(candidates) or 'Yes, No'}

Work through Steps 1-6, then output JSON.
"""


def build_direct_fr(grid_text: str, question: str,
                    candidates: List[str]) -> str:
    cands = candidates or _fr_candidates()
    return f"""\
You are a spatial reasoning expert. You are given a SPaRT-style spatial GRID
and a fill-in spatial question (the answer can include MULTIPLE labels).

Select EVERY label from the candidates that holds between the SUBJECT and the
REFERENCE.  If a CONTAINMENT label (tpp / ntpp / tppi / ntppi) is in the
answer, do NOT also include any directional label.

Output ONLY JSON:

  {{"justification": "...", "selected_option": ["LABEL", "LABEL", ...]}}

For a single label, wrap it in a list: ["LABEL"].
NEVER output an empty list — pick the label with strongest support.

{_FORMAT_BLOCK}
{_HARD_RULES}

═══════════════════════════════════════════════════
INSTANCE
═══════════════════════════════════════════════════

GRID:
{grid_text}

QUESTION: {question}
CANDIDATES: {_cand_str(cands)}

Work through Steps 1-6, then output JSON.
"""
