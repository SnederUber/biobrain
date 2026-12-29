#!/usr/bin/env python3
"""
intent_cortex.py — Native BioBrain Prefrontal Intent Recognition Cortex (Zero External AI).

Replaces rigid prefix-only routing with a fast (<0.5ms) semantic prototype classifier using
multi-scale word + character-trigram embeddings over 8 cognitive pathways:
  - art_generation      (images, portraits, anime, photos, scenes, illustrations)
  - code_automation     (scripts, bots, automations, APIs, scrapers, monitors, pipelines, C++/Python)
  - code_repair         (debugging, fixing, patching pasted code or stack traces)
  - math_proof          (equations, proofs, calculus, number theory, combinatorics, logic)
  - business_marketing  (CAC, LTV, ROAS, runway, pricing, sales, ad copy, funnels, pitch)
  - writing_essay       (essays, articles, emails, blog posts, reports, summaries)
  - knowledge_reasoning (explanations, comparisons, science, history, how/why/what questions)
  - social_memory       (greetings, feelings, personal questions about Paul or past chat turns)
"""

import hashlib
import math
import re


_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "just", "please",
    "could", "would", "should", "can", "you", "your", "me", "my", "to", "of", "in", "on",
    "at", "is", "are", "be", "it", "an", "a", "some", "really", "very", "like", "etc",
}

INTENT_PROTOTYPES = {
    "art_generation": [
        "draw me a picture of an anime girl character portrait illustration",
        "generate an image photo realistic landscape mountain sunset cyberpunk city",
        "create artwork sketch paint watercolor oil painting digital art scene",
        "imagine a futuristic samurai robot dog cat dragon portrait in 4k 1080p",
        "make me a visual picture illustration of a person face background",
        "render a beautiful hyper realistic photo of a woman man forest beach",
    ],
    "code_automation": [
        "write a python script program to automate tasks workflow pipeline",
        "build an autonomous bot monitor watcher scraper api checker webhook discord",
        "create a cron scheduler periodic job file organizer csv json automation",
        "implement a c++20 memory allocator algorithm data structure lru cache",
        "build a windows overlay hud cli tool web server database rate limiter",
        "automate sending emails checking uptime parsing logs backing up files",
    ],
    "code_repair": [
        "fix this broken python code bug error traceback exception",
        "debug and repair my function script that crashes or fails tests",
        "patch this c++ compile error segfault syntax issue and run tests",
    ],
    "math_proof": [
        "prove or disprove theorem lemma counterexample divisibility prime integer",
        "solve equation polynomial derivative differentiate integrate calculus limit",
        "find all positive integer solutions diophantine modular arithmetic gcd",
        "combinatorics graph theory induction inequality minimize maximize",
        "truth table tautology logical syllogism probability bayes theorem",
    ],
    "business_marketing": [
        "calculate cac ltv roas churn mrr arr runway burn rate unit economics",
        "marketing campaign strategy ad copy landing page conversion funnel seo",
        "sales pitch cold email objection handling pricing tier enterprise firm",
        "startup revenue profit margin growth plan b2b go to market strategy",
    ],
    "writing_essay": [
        "write an essay article report blog post about a topic with citations",
        "draft a professional email letter proposal memo executive summary",
        "compose a detailed well structured essay explaining history or science",
    ],
    "knowledge_reasoning": [
        "what is how does why do explain difference between compare contrast",
        "what happens if pros and cons of science physics biology history economics",
        "who is define concept mechanism theory cause and effect analysis",
    ],
    "social_memory": [
        "hi hello hey yo good morning how are you doing today paul",
        "what is your name age job feeling who are you what do you remember",
        "thanks thank you cool nice awesome good night going to sleep",
        "what did we talk about earlier remember my last message",
    ],
}


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9_+.#]{2,}", (text or "").lower()) if t not in _STOP]


def _embed(text, dim=384):
    vec = [0.0] * dim
    toks = _tokens(text)
    if not toks:
        return vec
    for idx, w in enumerate(toks[:80]):
        h = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
        i1 = ((h[0] << 8) | h[1]) % dim
        i2 = ((h[2] << 8) | h[3]) % dim
        sgn = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[i1] += sgn * 1.4
        vec[i2] -= sgn * 0.7
        if idx + 1 < min(len(toks), 80):
            bg = f"{w}_{toks[idx + 1]}".encode("utf-8")
            hb = hashlib.blake2b(bg, digest_size=4).digest()
            ib = ((hb[0] << 8) | hb[1]) % dim
            vec[ib] += (0.85 if (hb[2] & 1) == 0 else -0.85)
        if len(w) >= 4:
            for k in range(min(len(w) - 2, 6)):
                ht = hashlib.blake2b(w[k : k + 3].encode("utf-8"), digest_size=4).digest()
                it = ((ht[0] << 8) | ht[1]) % dim
                vec[it] += (0.45 if (ht[2] & 1) == 0 else -0.45)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-6:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


# Precompute prototype embeddings once at import (<1ms)
_PROTO_EMB = {
    intent: [_embed(s) for s in examples]
    for intent, examples in INTENT_PROTOTYPES.items()
}


def classify_intent(text):
    """
    Classify user intent directly from natural phrasing via prototype cosine resonance.
    Returns dict: {"intent": str, "score": float, "margin": float, "scores": dict}
    """
    raw = (text or "").strip()
    low = raw.lower()
    qv = _embed(raw)
    scores = {}
    for intent, pvecs in _PROTO_EMB.items():
        # Combine max prototype match + mean top-2 match for smooth generalization
        sims = sorted((_dot(qv, pv) for pv in pvecs), reverse=True)
        sc = 0.65 * sims[0] + 0.35 * (sims[1] if len(sims) > 1 else sims[0])
        scores[intent] = sc

    # Lightweight structural priors (code fences, math symbols, visual cues, automation cues)
    if "```" in raw or "traceback (most recent" in low:
        scores["code_repair"] += 0.35
    if any(ch in raw for ch in ("²", "³", "√", "∫", "∑")) or "\\frac" in low or "\\mid" in low:
        scores["math_proof"] += 0.30
    if any(w in low for w in ("automate", "automation", "cron", "webhook", "discord bot", "scraper", "pipeline", "script", "python", "c++", "api checker", "overlay")):
        scores["code_automation"] += 0.22
    if any(w in low for w in ("picture", "image", "photo", "portrait", "anime", "artwork", "wallpaper", "illustration", "draw", "paint", "sketch", "render")):
        if not any(w in low for w in ("python", "script", "code", "essay", "report", "algorithm")):
            scores["art_generation"] += 0.24
    if any(w in low for w in ("cac", "ltv", "roas", "runway", "burn rate", "mrr", "arr", "ad copy", "sales pitch", "marketing", "funnel")):
        scores["business_marketing"] += 0.22
    if any(w in low for w in ("essay", "blog post", "article", "cover letter", "cold email", "proposal")):
        scores["writing_essay"] += 0.20
    if len(low) <= 40 and any(w in low for w in ("hi", "hey", "hello", "how are you", "thanks", "good night", "your name", "your age")):
        scores["social_memory"] += 0.35

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_intent, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return {
        "intent": best_intent,
        "score": round(best_score, 3),
        "margin": round(best_score - second_score, 3),
        "scores": {k: round(v, 3) for k, v in ranked[:4]},
    }
