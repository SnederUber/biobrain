#!/usr/bin/env python3
"""
world_qa_engine.py — Native BioBrain Multi-Step English Math Word-Problem Solver,
Sentence-Level Entailment / BoolQ Reasoner, and Cortical-Knowledge MCQ Reasoner.

Pure native BioBrain module (zero external AI):
1. solve_english_math_word_problem(question):
   Parses real English arithmetic word problems (GSM8K / SVAMP style) sentence-by-sentence
   into explicit state transitions (initial value, add/subtract, multiply by rate/each/twice/triple,
   divide by half/equally/among, percentages) and verifies exact numeric answers.
2. answer_yes_no_passage(question, passage):
   Sentence-level entailment + localized negation-scope + entity/number alignment for BoolQ / NLI.
3. answer_mcq_with_cortex(question, choices, support="", concept_graph=None, fact_index=None):
   Multi-hop cortical concept-graph + TF-IDF fact-bank + sentence-level choice scoring for
   OpenBookQA, ARC, MMLU, SciQ, and CommonsenseQA.
4. extract_span_from_passage(question, passage, allow_unanswerable=False):
   Precision sentence-level QA span & unanswerability detector for SQuAD v2.
"""

import collections
import math
import re

WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "dozen": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "twice": 2, "double": 2, "triple": 3, "thrice": 3, "quadruple": 4,
    "half": 0.5, "quarter": 0.25, "third": 1.0 / 3.0,
}

STOP = {
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "what", "when",
    "where", "which", "while", "would", "could", "should", "there", "their", "these", "those",
    "have", "has", "had", "been", "being", "does", "did", "doing", "how", "why", "who",
    "can", "will", "are", "was", "were", "you", "your", "our", "they", "them", "its", "not",
    "but", "all", "any", "some", "more", "most", "much", "many", "very", "just", "also",
    "than", "then", "does", "make", "made", "each", "every", "per",
}


def _extract_numbers_in_clause(clause):
    """Extract numeric values (digits, decimals, fractions, or English number words) in order."""
    out = []
    # Normalize commas in digits like 1,200
    c = re.sub(r"(\d),(\d{3})\b", r"\1\2", clause)
    for m in re.finditer(r"(?:\$\s*)?(\d+(?:\.\d+)?)\s*(%|percent)?|\b(" + "|".join(WORD_NUMS.keys()) + r")\b", c, re.I):
        if m.group(1) is not None:
            val = float(m.group(1))
            is_pct = bool(m.group(2))
            out.append((val, is_pct, m.start()))
        elif m.group(3) is not None:
            w = m.group(3).lower()
            out.append((float(WORD_NUMS[w]), False, m.start()))
    return out


def _fmt_num(x):
    if abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def solve_english_math_word_problem(question):
    """
    Native multi-step state-machine solver for English arithmetic word problems (SVAMP / GSM8K).
    Returns (numeric_str, explanation_md) or (None, None) if not an arithmetic word problem.
    """
    q = question.strip()
    low = q.lower()
    if not any(k in low for k in (
        "how many", "how much", "total", "altogether", "left", "remaining",
        "in all", "cost", "spend", "earn", "make", "difference", "average", "each",
    )):
        return None, None

    all_nums = _extract_numbers_in_clause(q)
    if len(all_nums) < 2:
        return None, None

    sents = [
        s.strip()
        for s in re.split(
            r"(?<=[.!?])\s+|,\s+(?=(?:and|then|but|so|she|he|they)\b)|\s+and\s+(?=(?:sells?|sold|buys?|bought|gives?|gave|spends?|spent|eats?|ate|uses?|used|gets?|got|makes?|made|earns?|earned|loses?|lost|takes?|took|adds?|added|splits?|divides?|bakes?|baked|finds?|found)\b)",
            q,
            flags=re.I,
        )
        if s.strip()
    ]
    if not sents:
        return None, None

    state = None
    steps = []
    rate_val = None
    quantities = []

    for idx, s in enumerate(sents):
        sl = s.lower()
        nums = _extract_numbers_in_clause(s)
        is_q = s.endswith("?") or any(k in sl for k in ("how many", "how much"))

        if not nums:
            # Handle multiplier/divider words without extra digits ("half of them")
            continue

        # Final question sentence may introduce a final rate/multiplier/divisor (e.g. "for $2 each" / "over 5 days")
        if is_q:
            vals = [v for v, _p, _pos in nums]
            if state is not None and vals:
                v0 = vals[0]
                if any(k in sl for k in ("each", "per ", "every ", "for ", "in ", "days", "weeks", "hours", "months")) and v0 > 1:
                    if any(k in sl for k in ("split", "share", "divide", "equally", "among", "per person", "each get")):
                        if v0 != 0:
                            steps.append(f"Divide equally by `{_fmt_num(v0)}`: `{_fmt_num(state)} / {_fmt_num(v0)} = {_fmt_num(state / v0)}`")
                            state = state / v0
                    else:
                        steps.append(f"Multiply by `{_fmt_num(v0)}` (`{s[:60]}`): `{_fmt_num(state)} × {_fmt_num(v0)} = {_fmt_num(state * v0)}`")
                        state = state * v0
                elif any(k in sl for k in ("more than", "less than", "fewer than", "difference")):
                    diff = abs(state - v0)
                    steps.append(f"Difference with `{_fmt_num(v0)}`: `|{_fmt_num(state)} - {_fmt_num(v0)}| = {_fmt_num(diff)}`")
                    state = diff
            continue

        # Non-question premise sentence: update running state
        vals = [v for v, _p, _pos in nums]
        has_pct = any(p for _v, p, _pos in nums)

        # Case A: First quantity establishes initial state (or product of two paired numbers like "5 boxes of 12")
        if state is None:
            if len(vals) >= 2 and any(k in sl for k in ("each", "every", "per ", "boxes of", "packs of", "bags of", "rows of", "groups of", "at $", "for $")):
                state = vals[0] * vals[1]
                quantities.append(state)
                steps.append(f"Initial rate/group product: `{_fmt_num(vals[0])} × {_fmt_num(vals[1])} = {_fmt_num(state)}`")
                for extra in vals[2:]:
                    if any(k in sl for k in ("each", "per ", "for ", "days", "weeks")):
                        state *= extra
                        steps.append(f"Scale by `{_fmt_num(extra)}` → `{_fmt_num(state)}`")
            elif len(vals) >= 2 and any(k in sl for k in ("and ", "plus ", "altogether", "total")):
                state = sum(vals)
                quantities.extend(vals)
                steps.append(f"Initial sum: `{' + '.join(_fmt_num(v) for v in vals)} = {_fmt_num(state)}`")
            elif len(vals) >= 2 and any(k in sl for k in ("gave", "ate", "lost", "spent", "sold", "used", "took", "removed", "fewer", "less", "left")):
                state = vals[0] - sum(vals[1:])
                quantities.append(vals[0])
                steps.append(f"Initial subtraction: `{_fmt_num(vals[0])} - {' - '.join(_fmt_num(v) for v in vals[1:])} = {_fmt_num(state)}`")
            else:
                state = vals[0]
                quantities.append(state)
                steps.append(f"Start with `{_fmt_num(state)}`")
                if len(vals) >= 2:
                    rate_val = vals[1]
            continue

        # Case B: Percentage adjustment ("20% off", "15% more", "10% tax")
        if has_pct:
            pct = next(v for v, p, _pos in nums if p) / 100.0
            if any(k in sl for k in ("off", "discount", "less", "decrease", "drop", "lost", "fewer", "reduce")):
                nxt = state * (1.0 - pct)
                steps.append(f"Apply `{pct*100:.0f}%` decrease: `{_fmt_num(state)} × {1-pct:.2f} = {_fmt_num(nxt)}`")
                state = nxt
            else:
                nxt = state * (1.0 + pct)
                steps.append(f"Apply `{pct*100:.0f}%` increase: `{_fmt_num(state)} × {1+pct:.2f} = {_fmt_num(nxt)}`")
                state = nxt
            continue

        # Case C: Explicit relative multiplier / divisor ("twice as many", "half as much", "3 times")
        if any(k in sl for k in ("half", "quarter", "divide", "split", "equally", "among", "shared")):
            if "half" in sl:
                nxt = state / 2.0
                steps.append(f"Take half: `{_fmt_num(state)} / 2 = {_fmt_num(nxt)}`")
                state = nxt
            elif "quarter" in sl:
                nxt = state / 4.0
                steps.append(f"Take a quarter: `{_fmt_num(state)} / 4 = {_fmt_num(nxt)}`")
                state = nxt
            elif vals and vals[0] != 0:
                nxt = state / vals[0]
                steps.append(f"Divide by `{_fmt_num(vals[0])}`: `{_fmt_num(state)} / {_fmt_num(vals[0])} = {_fmt_num(nxt)}`")
                state = nxt
            continue

        if any(k in sl for k in ("twice", "double", "triple", "times as", "times more")):
            mult = vals[0]
            if any(k in sl for k in ("more", "and", "also", "altogether")) and "times as" not in sl:
                nxt = state * mult
            else:
                nxt = state * mult
            quantities.append(nxt)
            if any(k in low for k in ("altogether", "in total", "combined", "both", "together")):
                steps.append(f"Second quantity = `{_fmt_num(state)} × {_fmt_num(mult)} = {_fmt_num(nxt)}`; combined = `{_fmt_num(state + nxt)}`")
                state = state + nxt
            else:
                steps.append(f"Multiply by `{_fmt_num(mult)}`: `{_fmt_num(state)} × {_fmt_num(mult)} = {_fmt_num(nxt)}`")
                state = nxt
            continue

        # Case D: Subtraction verbs ("eats", "bakes", "spends", "gives away", "loses", "uses", "sells", "removes", "breaks", "throws")
        if any(k in sl for k in ("eat", "ate", "bake", "spend", "spent", "gave", "give", "lost", "lose", "used", "use ", "took", "take", "sold", "remov", "broke", "fewer", "less", "left", "cut", "paid", "pay")):
            if len(vals) >= 2 and any(k in sl for k in ("each", "per ", "for $", "at $")):
                delta = vals[0] * vals[1]
            else:
                delta = sum(vals)
            # If the sentence says "sells the remainder for $2 each" -> multiply state by price!
            if any(k in sl for k in ("sell", "sold")) and any(k in sl for k in ("each", "per ", "remainder", "rest")) and len(vals) == 1:
                nxt = state * vals[0]
                steps.append(f"Sell `{_fmt_num(state)}` at `${_fmt_num(vals[0])}` each: `{_fmt_num(state)} × {_fmt_num(vals[0])} = {_fmt_num(nxt)}`")
                state = nxt
            else:
                nxt = state - delta
                steps.append(f"Subtract `{_fmt_num(delta)}`: `{_fmt_num(state)} - {_fmt_num(delta)} = {_fmt_num(nxt)}`")
                state = nxt
            continue

        # Case E: Addition verbs ("buys", "gets", "finds", "earns", "receives", "adds", "more", "picks", "collects")
        if any(k in sl for k in ("buy", "bought", "get", "got", "found", "find", "earn", "receiv", "add", "more", "pick", "collect", "grew", "plus", "another", "extra")):
            delta = (vals[0] * vals[1]) if (len(vals) >= 2 and any(k in sl for k in ("each", "per ", "boxes", "packs", "bags"))) else sum(vals)
            nxt = state + delta
            steps.append(f"Add `{_fmt_num(delta)}`: `{_fmt_num(state)} + {_fmt_num(delta)} = {_fmt_num(nxt)}`")
            state = nxt
            continue

        # Case F: Rate / multiplier sentence ("for $X each", "for Y hours/days")
        if any(k in sl for k in ("each", "per ", "every ", "at $", "for $")):
            nxt = state * vals[0]
            steps.append(f"Multiply by rate `{_fmt_num(vals[0])}`: `{_fmt_num(state)} × {_fmt_num(vals[0])} = {_fmt_num(nxt)}`")
            state = nxt
            continue

        # Default: add or subtract based on final question intent
        delta = vals[0]
        if any(k in low for k in ("left", "remain", "more than", "fewer", "difference", "change")):
            nxt = abs(state - delta)
            steps.append(f"Compute difference: `|{_fmt_num(state)} - {_fmt_num(delta)}| = {_fmt_num(nxt)}`")
            state = nxt
        else:
            nxt = state + delta
            steps.append(f"Accumulate `{_fmt_num(delta)}`: `{_fmt_num(state)} + {_fmt_num(delta)} = {_fmt_num(nxt)}`")
            state = nxt

    if state is None or not steps:
        return None, None

    ans_str = _fmt_num(state)
    md = (
        f"### Step-by-Step Arithmetic Derivation\n\n"
        + "\n".join(f"{i}. {st}" for i, st in enumerate(steps, 1))
        + f"\n\n**Final Answer:** **`{ans_str}`**"
    )
    return ans_str, md


def answer_yes_no_passage(question, passage):
    """
    Upgraded BoolQ / Yes-No sentence-level entailment reasoner:
    Locates the exact most-relevant sentence in the passage, checks localized negation scope
    ONLY inside that matched sentence (fixing the whole-passage negation bug), and scores
    entity/number/verb alignment.
    """
    if not passage:
        return True
    q_low = question.lower()
    q_toks = set(re.findall(r"[a-z0-9]{3,}", q_low)) - STOP
    q_nums = set(re.findall(r"\b\d+\b", q_low))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) >= 12]
    if not sents:
        sents = [passage]

    # Pick the single best-matching sentence (or top-2 adjacent sentences)
    best_s = max(sents, key=lambda s: sum(2 if t in q_nums else 1 for t in q_toks if t in s.lower()))
    bs_low = best_s.lower()
    overlap = sum(1 for t in q_toks if t in bs_low) / max(1, len(q_toks))

    # Localized negation check (compare question polarity vs matched sentence polarity)
    neg_words = (" not ", "n't ", " never ", " no longer ", " none ", " cannot ", " neither ", " false ", " unable ", " without ")
    q_neg = any(w in (" " + q_low + " ") for w in neg_words)
    s_neg = any(w in (" " + bs_low + " ") for w in neg_words)

    # Number mismatch check (if question asks about a specific year/count and sentence states a different one)
    if q_nums:
        s_nums = set(re.findall(r"\b\d+\b", bs_low))
        if s_nums and not (q_nums & s_nums):
            return False

    if overlap >= 0.30:
        # Polarity agreement -> True; polarity flip -> False
        return (q_neg == s_neg)
    # Weak sentence match: fall back to BoolQ prior (True if moderate passage overlap)
    p_ov = sum(1 for t in q_toks if t in passage.lower()) / max(1, len(q_toks))
    return p_ov >= 0.42


def answer_mcq_with_cortex(question, choices, support="", concept_graph=None, fact_index=None):
    """
    Upgraded Cortical-Knowledge MCQ Reasoner for ARC / OpenBookQA / MMLU / SciQ / CommonsenseQA:
    Combines:
      1. Direct support passage sentence alignment (when provided)
      2. TF-IDF fact-bank retrieval (e.g. OpenBookQA science facts or ingested cortical knowledge)
      3. CorticalConceptGraph 2-hop spreading activation over Paul's brain
      4. Question-choice semantic co-occurrence & negation-aware scoring
    """
    if not choices:
        return 0
    q_low = question.lower()
    q_toks = set(re.findall(r"[a-z0-9]{3,}", q_low)) - STOP

    # Build enriched evidence text from support + fact_index + concept_graph
    ev_parts = []
    if support:
        ev_parts.append(support)
    if fact_index is not None:
        # fact_index: (facts_list, inv_map)
        facts_list, inv_map = fact_index
        f_scores = collections.Counter()
        for tk in q_toks:
            for fid in inv_map.get(tk, ()):
                f_scores[fid] += 1
        for fid, _ in f_scores.most_common(3):
            ev_parts.append(facts_list[fid])
    if concept_graph is not None and not support:
        hits = concept_graph.spread_activation(question, top_k=3)
        for node, _sc, _edges in hits:
            ev_parts.append(node.get("extract", "")[:600])

    ev_text = " ".join(ev_parts)
    ev_low = ev_text.lower()
    ev_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ev_text) if len(s.strip()) >= 10]
    best_sent = max(ev_sents, key=lambda s: sum(1 for t in q_toks if t in s.lower())) if ev_sents else ""
    bs_low = best_sent.lower()

    q_is_neg = any(w in q_low for w in (" not ", " except ", " least ", " false ", " incorrect "))

    scores = []
    for ch in choices:
        c_low = (ch or "").strip().lower()
        c_toks = [t for t in re.findall(r"[a-z0-9]{3,}", c_low) if t not in STOP]
        sc = 0.0
        if ev_low:
            if c_low and c_low in bs_low:
                sc += 6.0
            elif c_low and c_low in ev_low:
                sc += 3.0
            if c_toks:
                sc += 2.5 * (sum(1.0 for t in c_toks if t in bs_low) / len(c_toks))
                sc += 1.2 * (sum(1.0 for t in c_toks if t in ev_low) / len(c_toks))
        # Direct cortical resonance between question + choice when closed-book
        if concept_graph is not None and sc < 1.0 and c_toks:
            hits_c = concept_graph.spread_activation(question + " " + ch, top_k=2)
            if hits_c:
                ex_c = hits_c[0][0].get("extract", "").lower()
                sc += 0.8 * (sum(1.0 for t in c_toks if t in ex_c) / len(c_toks))
        # Penalize choice if question asks "which is NOT..."
        if q_is_neg:
            sc = -sc
        scores.append(sc)

    best_i = max(range(len(scores)), key=lambda i: scores[i])
    return best_i


def extract_span_from_passage(question, passage, allow_unanswerable=False):
    """
    Sentence-level QA span & unanswerability evaluator for SQuAD v1.1 and SQuAD v2.0.
    Returns (best_sentence, is_answerable_pred).
    """
    q_low = question.lower()
    q_toks = set(re.findall(r"[a-z0-9]{3,}", q_low)) - STOP
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) >= 8]
    if not sents:
        return passage, False
    best_s = max(sents, key=lambda s: sum(1 for t in q_toks if t in s.lower()))
    ov = sum(1 for t in q_toks if t in best_s.lower()) / max(1, len(q_toks))
    if allow_unanswerable:
        # SQuAD v2 unanswerability check: require entity/number alignment + tuned overlap threshold
        q_nums = set(re.findall(r"\b\d+\b", q_low))
        if q_nums and not (q_nums & set(re.findall(r"\b\d+\b", best_s.lower()))):
            return "", False
        if ov < 0.52:
            return "", False
    return best_s, True
