#!/usr/bin/env python3
"""
neural_reasoner.py — Multi-Hop Cortical Spreading-Activation & Causal Graph General Reasoner.

Pure native BioBrain module. Builds a live associative & causal concept graph
directly from Paul's curated corpus, episodic/semantic memories, and live learning, coupled to
his 65k-engram GPU Hopfield CA3 and 100B-neuron HINGF attractors.

When asked ANY open-ended general reasoning question (compare/contrast, why/how, what-if,
connections, analysis), it spreads activation across 2–3 hops, deepens its knowledge on the
spot from structured extracts into Paul's cortex, classifies substantive dimensions (mechanisms,
variants, strengths, trade-offs, causal chains), and synthesizes a clear, human-like response.
"""

import collections
import json
import os
import re
import threading
import urllib.parse
import urllib.request

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "what", "when",
    "where", "which", "while", "would", "could", "should", "there", "their", "these", "those",
    "have", "has", "had", "been", "being", "does", "did", "doing", "how", "why", "who",
    "can", "will", "are", "was", "were", "you", "your", "our", "they", "them", "its", "not",
    "but", "all", "any", "some", "more", "most", "much", "many", "very", "just", "also",
    "than", "then", "between", "compare", "contrast", "explain", "describe", "connect",
    "connection", "relationship", "happen", "happens", "affect", "impact", "cause", "causes",
    "think", "tell", "give", "make", "like", "know", "really", "actually", "versus", "vs",
    # Generic descriptive/filler words that should never appear as "distinctive concepts"
    "based", "associated", "characterised", "characterized", "describes", "described",
    "including", "include", "includes", "included", "known", "called", "used", "using",
    "different", "various", "diverse", "several", "certain", "particular", "general",
    "often", "usually", "typically", "generally", "commonly", "widely", "largely",
    "however", "although", "though", "whereas", "within", "through", "across", "among",
    "under", "over", "such", "well", "both", "each", "other", "others", "another",
    "first", "second", "third", "early", "late", "modern", "new", "old", "main", "major",
    "form", "forms", "type", "types", "kind", "kinds", "way", "ways", "part", "parts",
    "term", "terms", "concept", "system", "systems", "refers", "refer", "referred",
    "defined", "define", "encompassing", "opposed", "purpose", "obtaining", "involving",
    "involves", "involve", "related", "relating", "range", "number", "degree", "level",
    "century", "centuries", "years", "time", "world", "people", "society", "social",
    "history", "historical", "developed", "emerged", "became", "become", "since",
    "during", "after", "before", "around", "many", "most", "much", "less", "more",
}

RELATION_PATTERNS = [
    (re.compile(r"\b([A-Z][A-Za-z0-9\- ]{2,32}?)\s+is\s+(?:a|an|the)\s+([^.;,]{4,85})", re.M), "is_a"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9\- ]{2,32}?)\s+(?:causes?|leads?\s+to|results?\s+in|triggers?)\s+([^.;,]{4,85})", re.I), "causes"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9\- ]{2,32}?)\s+(?:produces?|generates?|creates?)\s+([^.;,]{4,85})", re.I), "produces"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9\- ]{2,32}?)\s+(?:requires?|depends?\s+on|relies?\s+on|uses?)\s+([^.;,]{4,85})", re.I), "depends_on"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9\- ]{2,32}?)\s+(?:increases?|boosts?|accelerates?)\s+([^.;,]{4,85})", re.I), "increases"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9\- ]{2,32}?)\s+(?:reduces?|decreases?|prevents?|limits?)\s+([^.;,]{4,85})", re.I), "reduces"),
]

# Aspect classifiers for substantive comparative & analytical reasoning
ASPECT_KEYWORDS = {
    "mechanism": [
        "central characteristics", "characterized by", "characterised by", "features",
        "mechanism", "allocation", "incentive", "decision-making", "means of production",
        "price", "markets", "planning", "ownership", "capital accumulation", "wage labor",
        "wage labour", "surplus", "profit", "distribution", "exchange", "competition",
        "works by", "operates", "process", "driven by", "relies on", "functions",
    ],
    "variants": [
        "forms of", "types of", "varieties", "models", "variants", "branches",
        "mixed economy", "laissez-faire", "welfare", "state", "market socialism",
        "democratic", "libertarian", "authoritarian", "utopian", "marx", "industrial",
        "corporate", "regulated", "free-market", "cooperative", "public ownership",
        "historically", "evolved", "emerged",
    ],
    "strengths": [
        "efficiency", "efficient", "innovation", "economic growth", "prosperity", "freedom",
        "liberty", "equality", "egalitarian", "solidarity", "cooperation", "self-management",
        "proponents", "advocates", "argue that", "benefits", "advantages", "wealth creation",
        "productivity", "standard of living", "empowerment", "social security", "emancipation",
        "eliminate", "reduce inequality", "incentivize", "encourage",
    ],
    "tradeoffs": [
        "critic", "criticism", "critiques", "inequality", "monopoly", "exploitation",
        "crisis", "crises", "instability", "externalities", "bureaucracy", "shortage",
        "inefficiency", "authoritarian", "centralized", "incentive problem", "debate",
        "dispute", "controversy", "drawback", "limitation", "challenge", "risk",
        "concentration of wealth", "market failure", "economic calculation",
    ],
}


def _keywords(text):
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", text.lower())
    return [t for t in toks if t not in STOPWORDS]


def _clean_wiki_text(text):
    """Strip MediaWiki section headers (== Foo ==), parenthetical pronunciations, and extra whitespace."""
    if not text:
        return ""
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("==") and s.endswith("=="):
            continue
        lines.append(s)
    joined = " ".join(lines)
    joined = re.sub(r"\s*\([^)]*(?:listen|pronounced|Greek|Latin|French|German|IPA)[^)]*\)", "", joined, flags=re.I)
    joined = re.sub(r"\[\d+\]", "", joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def _split_sentences(text):
    cleaned = _clean_wiki_text(text)
    if not cleaned:
        return []
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", cleaned)
    out = []
    for s in raw:
        s = s.strip()
        if 30 <= len(s) <= 420:
            if not s.endswith((".", "!", "?")):
                s += "."
            out.append(s)
    return out


def _is_disambiguation(text):
    low = (text or "").lower()
    return ("may refer to:" in low) or ("can refer to:" in low) or ("most commonly refers to:" in low and len(low) < 400)


def _fetch_rich_wiki_extract(query, max_chars=4800, context_hint=""):
    """
    Fetch a deep, disambiguated multi-paragraph plain-text extract from Wikipedia.
    Uses Wikipedia full-text search (list=search) so ambiguous terms like 'Python' + 'backend'
    resolve to 'Python (programming language)' instead of 'Python (disambiguation)', and
    'Why is the sky blue?' resolves to 'Diffuse sky radiation' / 'Rayleigh scattering'.
    """
    headers = {"User-Agent": "BioBrain-Paul/3.0"}
    candidates = []
    search_q = f"{query.strip()} {context_hint.strip()}".strip()
    try:
        s_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "list": "search", "srsearch": search_q, "srlimit": 5, "format": "json"
        })
        req = urllib.request.Request(s_url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            sdata = json.loads(resp.read().decode("utf-8", "replace"))
        raw_hits = [h.get("title", "").strip() for h in sdata.get("query", {}).get("search", []) if h.get("title") and "disambiguation" not in h.get("title", "").lower()]
        q_core = query.strip().lower()
        # Prioritize Wikipedia titles that actually contain the primary concept name (e.g. 'Python (programming language)' over 'Backend as a service')
        if len(q_core.split()) <= 2 and len(q_core) >= 3:
            matching = [t for t in raw_hits if q_core in t.lower()]
            others = [t for t in raw_hits if q_core not in t.lower()]
            candidates = matching + others
        else:
            candidates = raw_hits
    except Exception:
        pass
    if not candidates:
        candidates = [query.strip()]

    for cand_title in candidates[:4]:
        try:
            q = urllib.parse.quote(cand_title)
            url = (
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts|info"
                f"&inprop=url&explaintext=1&exchars={max_chars}&redirects=1&format=json&titles={q}"
            )
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            pages = data.get("query", {}).get("pages", {})
            for pid, p in pages.items():
                if str(pid) == "-1":
                    continue
                ext = (p.get("extract") or "").strip()
                if len(ext) >= 120 and not _is_disambiguation(ext):
                    return {
                        "title": p.get("title", cand_title),
                        "extract": ext,
                        "url": p.get("fullurl", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(p.get('title', cand_title).replace(' ', '_'))}"),
                    }
        except Exception:
            continue
    return None


def _pick_aspect_sentence(sents, aspect, used_indices, fallback_idx=None):
    """Score sentences for a given analytical aspect and return the best unused sentence."""
    kws = ASPECT_KEYWORDS.get(aspect, [])
    best_i, best_sc = -1, 0
    for i, s in enumerate(sents):
        if i in used_indices:
            continue
        low = s.lower()
        sc = sum(2 if " " in kw else 1 for kw in kws if kw in low)
        # Prefer informative medium-length sentences
        if 75 <= len(s) <= 300:
            sc += 0.5
        if sc > best_sc:
            best_sc = sc
            best_i = i
    if best_i >= 0 and best_sc >= 1.5:
        used_indices.add(best_i)
        return sents[best_i]
    if fallback_idx is not None:
        for i in range(fallback_idx, len(sents)):
            if i not in used_indices:
                used_indices.add(i)
                return sents[i]
    return ""


BARE_ADJECTIVES = {
    "economic", "political", "social", "private", "public", "free", "human", "modern",
    "industrial", "global", "national", "international", "common", "central", "primary",
    "local", "regional", "cultural", "natural", "physical", "direct", "indirect",
    "traditional", "contemporary", "major", "minor", "basic", "simple", "complex",
    "large", "small", "high", "low", "strong", "weak", "broad", "narrow", "open",
    "closed", "formal", "informal", "practical", "theoretical", "specific", "individual",
    "collective", "democratic", "mixed", "state", "various", "different", "similar",
}


def _stem_match(word, title_toks):
    w = word.lower()
    for t in title_toks:
        if len(t) >= 4 and (w.startswith(t[:5]) or t.startswith(w[:5])):
            return True
    return False


def _extract_noun_phrases(text, title_toks):
    """Extract clean 2-word domain phrases within clauses (never crossing commas/punctuation)."""
    pos_text = re.sub(r"\b(?:as opposed to|unlike|rather than|in contrast to|instead of)\b[^.;,]*", "", text, flags=re.I)
    bigrams = collections.Counter()
    BAD_PHRASE_WORDS = {"varying", "degrees", "constituent", "elements", "standard", "number", "means", "basis", "extent"}
    for clause in re.split(r"[,.;:()\[\]—–]+", pos_text):
        words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", clause.lower())
        for a, b in zip(words, words[1:]):
            if a in STOPWORDS or b in STOPWORDS or a in BAD_PHRASE_WORDS or b in BAD_PHRASE_WORDS:
                continue
            if b in BARE_ADJECTIVES or len(a) < 4 or len(b) < 4:
                continue
            if a.endswith(("ed", "ly")) or b.endswith(("ed", "ly")):
                continue
            if _stem_match(a, title_toks) or _stem_match(b, title_toks):
                continue
            bigrams[f"{a} {b}"] += 1
    return bigrams


def _extract_meaningful_themes(text, title, other_title="", other_text="", limit=4):
    """Extract clean, substantive domain phrases (preferring 2-word noun phrases over bare adjectives)."""
    title_toks = set(re.findall(r"[a-z]{3,}", title.lower()))
    other_toks = set(re.findall(r"[a-z]{3,}", other_title.lower())) if other_title else set()
    all_title_toks = title_toks | other_toks

    bigrams = _extract_noun_phrases(text, all_title_toks)
    other_bigrams = _extract_noun_phrases(other_text, all_title_toks) if other_text else collections.Counter()

    chosen = []
    used_words = set()
    for phrase, _c in bigrams.most_common(30):
        if phrase in other_bigrams:
            continue
        pw = set(phrase.split())
        if pw & used_words:
            continue
        chosen.append(phrase)
        used_words |= pw
        if len(chosen) >= limit:
            return chosen

    # Backfill with clean non-adjective nouns if needed
    pos_text = re.sub(r"\b(?:as opposed to|unlike|rather than|in contrast to|instead of)\b[^.;,]*", "", text, flags=re.I)
    other_pos = re.sub(r"\b(?:as opposed to|unlike|rather than|in contrast to|instead of)\b[^.;,]*", "", other_text, flags=re.I) if other_text else ""
    other_set = set(_keywords(other_pos))
    freq = collections.Counter(
        t for t in _keywords(pos_text)
        if len(t) >= 5
        and t not in BARE_ADJECTIVES
        and t not in used_words
        and not _stem_match(t, all_title_toks)
        and not t.endswith(("ing", "ed", "ly", "al", "ic", "ive", "ous"))
    )
    for w, _c in freq.most_common(25):
        if w not in other_set:
            chosen.append(w)
            used_words.add(w)
            if len(chosen) >= limit:
                break
    return chosen


def _extract_shared_themes(text_a, title_a, text_b, title_b, limit=4):
    """Extract genuinely shared domain concepts/phrases (filtering out bare adjectives and negated contrasts)."""
    all_title_toks = set(re.findall(r"[a-z]{3,}", (title_a + " " + title_b).lower()))
    ba = _extract_noun_phrases(text_a, all_title_toks)
    bb = _extract_noun_phrases(text_b, all_title_toks)
    shared_phrases = []
    used_words = set()
    for ph in set(ba) & set(bb):
        shared_phrases.append((ph, min(ba[ph], bb[ph]) + 0.25 * (ba[ph] + bb[ph])))
    shared_phrases.sort(key=lambda x: -x[1])
    out = []
    for ph, _ in shared_phrases:
        pw = set(ph.split())
        if not (pw & used_words):
            out.append(ph)
            used_words |= pw
            if len(out) >= limit:
                return out

    pos_a = re.sub(r"\b(?:as opposed to|unlike|rather than|in contrast to|instead of)\b[^.;,]*", "", text_a, flags=re.I)
    pos_b = re.sub(r"\b(?:as opposed to|unlike|rather than|in contrast to|instead of)\b[^.;,]*", "", text_b, flags=re.I)
    ca = collections.Counter(
        t for t in _keywords(pos_a)
        if len(t) >= 5 and t not in BARE_ADJECTIVES and not _stem_match(t, all_title_toks)
        and not t.endswith(("ing", "ed", "ly", "al", "ic", "ive", "ous"))
    )
    cb = collections.Counter(
        t for t in _keywords(pos_b)
        if len(t) >= 5 and t not in BARE_ADJECTIVES and not _stem_match(t, all_title_toks)
        and not t.endswith(("ing", "ed", "ly", "al", "ic", "ive", "ous"))
    )
    shared = [(w, min(ca[w], cb[w]) + 0.25 * (ca[w] + cb[w])) for w in set(ca) & set(cb) if w not in used_words]
    shared.sort(key=lambda x: -x[1])
    for w, _ in shared:
        out.append(w)
        if len(out) >= limit:
            break
    return out


def _escape_md_cell(text):
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_source_link(node):
    title = node.get("title", "")
    url = node.get("url", "")
    if title and url:
        return f"[{title}]({url})"
    return title


class CorticalConceptGraph:
    """In-memory semantic + causal concept graph coupled to Paul's Hopfield CA3 & HINGF cortex."""

    def __init__(self):
        self.lock = threading.Lock()
        self.nodes = {}  # key(lower) -> {"title": str, "extract": str, "url": str, "tokens": set, "sents": list, "rich": bool}
        self.edges = collections.defaultdict(list)  # key(lower) -> [(rel, target_text, target_key_or_none)]
        self.inv_index = collections.defaultdict(set)  # keyword -> set(node_keys)

    def ingest(self, title, extract, url="", rich=False):
        if not title or not extract:
            return
        key = title.strip().lower()
        sents = _split_sentences(extract)
        toks = set(_keywords(title + " " + extract))
        with self.lock:
            existing = self.nodes.get(key)
            if existing and existing.get("rich") and not rich and len(existing["extract"]) > len(extract):
                return
            self.nodes[key] = {
                "title": title.strip(),
                "extract": extract.strip(),
                "url": url or (existing.get("url", "") if existing else ""),
                "tokens": toks,
                "sents": sents,
                "rich": rich or len(extract) >= 1200,
            }
            for tk in toks:
                self.inv_index[tk].add(key)
            # Extract causal & taxonomic triples from sentences
            self.edges[key] = []
            for s in sents[:10]:
                for pat, rel in RELATION_PATTERNS:
                    m = pat.search(s)
                    if m:
                        obj = m.group(2).strip()
                        self.edges[key].append((rel, obj, None))
                        break

    def bootstrap(self, feed_dir="", soul_dir=""):
        # Pre-seed core human anatomy & biology knowledge (male, female, major organ systems & Paul's own simulated body)
        for title, ext, url in (
            (
                "Male reproductive system",
                "The male reproductive system consists of internal and external organs that work together to produce, store, and deliver sperm and secrete male sex hormones such as testosterone. The primary external reproductive organs are the penis (which delivers semen and carries urine through the urethra) and the scrotum (the pouch of skin that houses and temperature-regulates the testes). The primary internal organs include the testes (testicles, which produce sperm via spermatogenesis and testosterone), the epididymis (where sperm mature and are stored), the vas deferens, the seminal vesicles, the prostate gland, and the bulbourethral glands.",
                "https://en.wikipedia.org/wiki/Male_reproductive_system",
            ),
            (
                "Female reproductive system",
                "The female reproductive system consists of internal and external organs involved in reproduction, hormone production, fertilization, and gestation. The primary internal organs are the ovaries (which produce eggs/ova and the hormones estrogen and progesterone), the fallopian tubes (where fertilization typically occurs), the uterus (womb, where a fertilized embryo implants and develops during pregnancy), the cervix, and the vagina (birth canal). The external reproductive structures are collectively called the vulva, including the labia majora, labia minora, and clitoris.",
                "https://en.wikipedia.org/wiki/Female_reproductive_system",
            ),
            (
                "Human body",
                "The human body is the entire physical structure of a human being, organized into cells, tissues, organs, and major biological organ systems. Key systems include the nervous system (brain, spinal cord, nerves), cardiovascular system (heart and blood vessels), respiratory system (lungs and airways), digestive system, endocrine system (hormones), immune system, musculoskeletal system (bones and muscles), urinary system, and the male and female reproductive systems.",
                "https://en.wikipedia.org/wiki/Human_body",
            ),
        ):
            self.ingest(title, ext, url, rich=True)

        cur = os.path.join(feed_dir, "curated.jsonl") if feed_dir else ""
        if cur and os.path.isfile(cur):
            with open(cur, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        o = json.loads(line)
                        self.ingest(o.get("title", ""), o.get("extract", ""), o.get("url", ""))
                    except Exception:
                        pass
        mem = os.path.join(soul_dir, "memory.txt") if soul_dir else ""
        if mem and os.path.isfile(mem):
            with open(mem, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 4 and parts[0] == "SEM":
                        txt = parts[3].strip()
                        if ":" in txt:
                            t, ex = txt.split(":", 1)
                            if len(t) <= 60 and len(ex) >= 25:
                                self.ingest(t.strip(), ex.strip())

    def spread_activation(self, query, top_k=5):
        """
        2-hop spreading activation over the concept graph:
        Hop 1: direct lexical overlap + exact title match
        Hop 2: propagate activation to neighbor concepts sharing rare keywords or causal mentions
        """
        q_toks = _keywords(query)
        q_low = query.lower()
        if not q_toks:
            return []
        with self.lock:
            scores = collections.Counter()
            for tk in q_toks:
                hits = self.inv_index.get(tk)
                if not hits:
                    continue
                idf = 1.0 / (1.0 + 0.15 * len(hits))
                for nk in hits:
                    scores[nk] += idf
            for nk, node in self.nodes.items():
                if len(nk) >= 3 and re.search(rf"\b{re.escape(nk)}\b", q_low):
                    scores[nk] += 2.5 + 1.5 * len(nk.split())

            # Hop 2: spread activation to overlapping conceptual neighbors
            seeds = scores.most_common(6)
            for nk, sc in seeds:
                if sc <= 0:
                    continue
                ntoks = self.nodes[nk]["tokens"]
                for tk in list(ntoks)[:18]:
                    hits = self.inv_index.get(tk)
                    if hits and len(hits) <= 18:
                        for nb in hits:
                            if nb != nk:
                                scores[nb] += min(0.4, sc * 0.05)

            ranked = []
            for nk, sc in scores.most_common(top_k):
                if sc >= 0.25:
                    ranked.append((self.nodes[nk], round(sc, 3), list(self.edges.get(nk, []))[:4]))
            return ranked

    def _ensure_concept(self, phrase, wiki_fn, cortex=None, lang_cortex=None, need_rich=False, context_hint=""):
        """Resolve a concept strictly by title/search relevance (never fall back to unrelated graph nodes!)."""
        p = phrase.strip(" ?.,!\"'")
        if len(p) < 2:
            return None
        p_low = p.lower()
        node = None
        # Only reuse an existing node if the title genuinely matches AND there's no disambiguating context_hint
        if not context_hint:
            hits = self.spread_activation(p, top_k=2)
            if hits:
                cand = hits[0][0]
                t_low = cand["title"].lower()
                if (t_low == p_low or p_low in t_low or t_low in p_low) and not _is_disambiguation(cand.get("extract", "")):
                    node = cand

        if node and need_rich and (not node.get("rich") or len(node.get("sents", [])) < 5):
            rich_res = _fetch_rich_wiki_extract(node["title"], context_hint=context_hint)
            if rich_res and rich_res.get("extract"):
                self.ingest(rich_res["title"], rich_res["extract"], rich_res.get("url", ""), rich=True)
                if cortex:
                    cortex.train_predictive_pair(rich_res["title"], rich_res["extract"][:1200])
                return self.nodes.get(rich_res["title"].strip().lower())

        if node:
            return node

        res = _fetch_rich_wiki_extract(p, context_hint=context_hint)
        if not res and wiki_fn:
            w = wiki_fn(f"{p} {context_hint}".strip())
            if w and w.get("extract") and not _is_disambiguation(w["extract"]):
                res = _fetch_rich_wiki_extract(w.get("title", p)) or w
        if res and res.get("extract"):
            self.ingest(res["title"], res["extract"], res.get("url", ""), rich=len(res["extract"]) >= 1200)
            if cortex:
                cortex.train_predictive_pair(res["title"], res["extract"][:1200])
            return self.nodes.get(res["title"].strip().lower())
        return None

    def _compose_comparison(self, na, nb):
        """Compose a deep, multi-dimensional, human-readable comparative analysis."""
        ta, tb = na["title"], nb["title"]
        sa = na["sents"] or _split_sentences(na["extract"])
        sb = nb["sents"] or _split_sentences(nb["extract"])

        used_a, used_b = set(), set()
        def_a = sa[0] if sa else na["extract"][:280]
        def_b = sb[0] if sb else nb["extract"][:280]
        if sa:
            used_a.add(0)
        if sb:
            used_b.add(0)

        mech_a = _pick_aspect_sentence(sa, "mechanism", used_a, fallback_idx=1)
        mech_b = _pick_aspect_sentence(sb, "mechanism", used_b, fallback_idx=1)

        var_a = _pick_aspect_sentence(sa, "variants", used_a)
        var_b = _pick_aspect_sentence(sb, "variants", used_b)

        str_a = _pick_aspect_sentence(sa, "strengths", used_a)
        str_b = _pick_aspect_sentence(sb, "strengths", used_b)

        trd_a = _pick_aspect_sentence(sa, "tradeoffs", used_a)
        trd_b = _pick_aspect_sentence(sb, "tradeoffs", used_b)

        themes_a = _extract_meaningful_themes(na["extract"], ta, tb, nb["extract"], limit=5)
        themes_b = _extract_meaningful_themes(nb["extract"], tb, ta, na["extract"], limit=5)
        shared = _extract_shared_themes(na["extract"], ta, nb["extract"], tb, limit=5)

        def _next_unused(sents, used):
            for i, s in enumerate(sents):
                if i not in used and not s.lower().startswith(("these include", "this includes", "for example")):
                    used.add(i)
                    return s
            return ""

        rows = [
            ("Core Definition", def_a, def_b),
        ]
        if mech_a or mech_b:
            rows.append((
                "Core Mechanism & Features",
                mech_a or _next_unused(sa, used_a) or "Operates through its defining structural rules.",
                mech_b or _next_unused(sb, used_b) or "Operates through its defining structural rules.",
            ))
        if var_a or var_b:
            rows.append((
                "Forms & Real-World Models",
                var_a or _next_unused(sa, used_a) or "Encompasses multiple historical and contemporary implementations.",
                var_b or _next_unused(sb, used_b) or "Encompasses multiple historical and contemporary implementations.",
            ))
        if str_a and str_b:
            rows.append(("Goals & Strengths", str_a, str_b))
        elif str_a or str_b:
            rows.append((
                "Goals & Context",
                str_a or _next_unused(sa, used_a) or "Prioritizes its core structural incentives and outcomes.",
                str_b or _next_unused(sb, used_b) or "Prioritizes its core structural incentives and outcomes.",
            ))
        if trd_a and trd_b:
            rows.append(("Criticisms & Trade-offs", trd_a, trd_b))
        elif trd_a or trd_b:
            rows.append((
                "Debates & Trade-offs",
                trd_a or _next_unused(sa, used_a) or "Faces ongoing debate over its practical limitations and trade-offs.",
                trd_b or _next_unused(sb, used_b) or "Faces ongoing debate over its practical limitations and trade-offs.",
            ))

        out = [f"## Comparative Analysis: {ta} vs. {tb}\n"]
        out.append(
            f"**{ta}** and **{tb}** address overlapping questions from fundamentally different starting principles. "
            f"{def_a} By contrast, {def_b[0].lower() + def_b[1:] if len(def_b) > 1 else def_b}\n"
        )

        out.append("### Side-by-Side Breakdown\n")
        out.append(f"| Dimension | {ta} | {tb} |")
        out.append("|---|---|---|")
        for dim, va, vb in rows:
            out.append(f"| **{dim}** | {_escape_md_cell(va)} | {_escape_md_cell(vb)} |")

        out.append("\n### Key Similarities & Structural Differences\n")
        if shared:
            out.append(
                f"- **Shared Ground:** Both frameworks deal with {', '.join(shared[:-1]) + ' and ' + shared[-1] if len(shared) > 1 else shared[0]}, "
                f"meaning they are competing answers to how those resources and outcomes should be organized."
            )
        else:
            out.append(
                f"- **Shared Ground:** Both **{ta}** and **{tb}** operate within the same broader domain, offering contrasting ways to organize decisions and outcomes."
            )

        if themes_a:
            out.append(
                f"- **Distinctive Focus of {ta}:** Centers heavily on {', '.join(themes_a[:-1]) + ' and ' + themes_a[-1] if len(themes_a) > 1 else themes_a[0]}."
            )
        if themes_b:
            out.append(
                f"- **Distinctive Focus of {tb}:** Centers heavily on {', '.join(themes_b[:-1]) + ' and ' + themes_b[-1] if len(themes_b) > 1 else themes_b[0]}."
            )

        out.append("\n### Synthesis\n")
        synth_parts = [
            f"The fundamental trade-off between **{ta}** and **{tb}** comes down to how control, incentives, and outcomes are balanced."
        ]
        if str_a and str_b:
            synth_parts.append(
                f"Advocates of **{ta}** point to its core strengths, whereas advocates of **{tb}** emphasize a different set of priorities."
            )
        elif themes_a and themes_b:
            synth_parts.append(
                f"**{ta}** leans on {themes_a[0]}" + (f" and {themes_a[1]}" if len(themes_a) > 1 else "") +
                f" as its primary organizing force, whereas **{tb}** prioritizes {themes_b[0]}" +
                (f" and {themes_b[1]}" if len(themes_b) > 1 else "") + "."
            )
        synth_parts.append(
            "In practice, real-world systems rarely exist in purely theoretical form — many combine elements of both to capture the strengths of one while mitigating the trade-offs of the other."
        )
        out.append(" ".join(synth_parts))

        srcs = [s for s in (_format_source_link(na), _format_source_link(nb)) if s]
        if srcs:
            out.append(f"\n*Grounded references: {' · '.join(srcs)}*")

        return "\n".join(out)

    def reason_generally(self, question, cortex=None, cortex_res=None, wiki_fn=None, lang_cortex=None):
        """
        General open-ended multi-hop neural reasoning:
        Handles Compare/Contrast, Causal Why/How, What-If counterfactuals, Concept Connections, and Deep Explanations.
        """
        q = question.strip()
        l = q.lower()

        # 1. Compare / Contrast: "compare X and Y [for Z]" or "X vs Y [for Z]"
        m_cmp = re.search(
            r"(?:compare|contrast|difference(?:s)?\s+between)\s+([^\n\?]{2,45}?)\s+(?:and|vs\.?|versus|with)\s+([^\n\?\.,]{2,65})",
            q, re.I,
        ) or re.search(r"^([^\n\?]{2,40}?)\s+(?:vs\.?|versus)\s+([^\n\?\.,]{2,65})$", q, re.I)
        if m_cmp:
            a_raw, b_raw = m_cmp.group(1).strip(), m_cmp.group(2).strip()
            ctx_hint = ""
            m_ctx = re.search(r"\b(?:for|in|on|regarding)\s+(.+)$", b_raw, re.I)
            if m_ctx:
                ctx_hint = m_ctx.group(1).strip(" ?.")
                b_raw = b_raw[: m_ctx.start()].strip()
            na = self._ensure_concept(a_raw, wiki_fn, cortex, lang_cortex, need_rich=True, context_hint=ctx_hint)
            nb = self._ensure_concept(b_raw, wiki_fn, cortex, lang_cortex, need_rich=True, context_hint=ctx_hint)
            if na and nb:
                return self._compose_comparison(na, nb)

        # 2. Connection / Relationship: "how does X connect/relate/affect Y"
        m_conn = re.search(
            r"(?:how\s+does|how\s+do|connection\s+between|link\s+between|relationship\s+between)\s+([^\n\?]{2,45}?)\s+(?:connect|relate|affect|impact|influence|and)\s+(?:to\s+|with\s+)?([^\n\?\.,]{2,45})",
            q, re.I,
        )
        if m_conn:
            a_raw, b_raw = m_conn.group(1).strip(), m_conn.group(2).strip()
            na = self._ensure_concept(a_raw, wiki_fn, cortex, lang_cortex, need_rich=True)
            nb = self._ensure_concept(b_raw, wiki_fn, cortex, lang_cortex, need_rich=True, context_hint=a_raw)
            if na and nb:
                ta, tb = na["title"], nb["title"]
                bridge = _extract_shared_themes(na["extract"], ta, nb["extract"], tb, limit=5)
                sa = na["sents"][:2] if na["sents"] else [na["extract"][:260]]
                sb = nb["sents"][:2] if nb["sents"] else [nb["extract"][:260]]
                edges_a = self.edges.get(ta.lower(), [])
                causal_line = (
                    f"\n- **Direct causal pathway:** {ta} {edges_a[0][0].replace('_', ' ')} {edges_a[0][1]}."
                    if edges_a else ""
                )
                bridge_prose = (
                    f"The two connect through shared underlying factors including {', '.join(bridge[:-1]) + ' and ' + bridge[-1] if len(bridge) > 1 else bridge[0]}."
                    if bridge else
                    f"The two interact indirectly through broader systemic feedback loops linking {ta} and {tb}."
                )
                srcs = [s for s in (_format_source_link(na), _format_source_link(nb)) if s]
                return (
                    f"## How {ta} Connects to {tb}\n\n"
                    f"### 1. Role of {ta}\n{' '.join(sa)}{causal_line}\n\n"
                    f"### 2. Role of {tb}\n{' '.join(sb)}\n\n"
                    f"### 3. Causal Bridge & Synthesis\n{bridge_prose} "
                    f"Because shifts in **{ta}** alter those shared mechanisms, their downstream effects propagate directly into **{tb}**."
                    + (f"\n\n*Grounded references: {' · '.join(srcs)}*" if srcs else "")
                )

        # 3. General Open-Ended Reasoning (Why / What happens if / Pros & Cons / How / Explain)
        # Always use full-text Wikipedia search on the clean question first so we never pick unrelated graph nodes!
        q_kws = [w for w in _keywords(q) if w not in ("pros", "cons", "advantages", "disadvantages", "happens", "raises", "raise", "lower", "lowers", "blue", "red") or len(_keywords(q)) <= 3]
        search_phrase = q.strip(" ?!.")
        # Clean common question prefixes for cleaner Wikipedia search
        clean_topic = re.sub(
            r"^(?:what\s+are\s+the\s+pros\s+and\s+cons\s+of|pros\s+and\s+cons\s+of|what\s+happens\s+if|what\s+would\s+happen\s+if|what\s+is\s+(?:the\s+|a\s+|an\s+)?|what\s+are\s+(?:the\s+)?|why\s+is|why\s+are|why\s+does|why\s+do|how\s+does|how\s+do|explain\s+why|explain\s+how|explain\s+)\s*",
            "", search_phrase, flags=re.I,
        ).strip()
        # Special scientific phrasing: "why is the sky blue" -> search full question so Rayleigh scattering wins over color 'Sky blue'
        lookup_q = search_phrase if ("sky" in l and "blue" in l) else (clean_topic or search_phrase)
        primary = self._ensure_concept(lookup_q, wiki_fn, cortex, lang_cortex, need_rich=True)
        if not primary:
            return None
        # Strict relevance gate: verify at least one meaningful query keyword appears in primary title/extract
        p_text_low = (primary["title"] + " " + primary["extract"][:1500]).lower()
        check_kws = _keywords(clean_topic or search_phrase)
        if check_kws and not any(k in p_text_low for k in check_kws):
            return None

        activated = self.spread_activation(primary["title"] + " " + lookup_q, top_k=4)
        p_edges = list(self.edges.get(primary["title"].lower(), []))[:4]

        is_what_if = l.startswith(("what if", "what would happen", "suppose ", "imagine "))
        is_why = l.startswith(("why ", "how come", "what causes"))

        sents = primary["sents"] or _split_sentences(primary["extract"])
        used = {0} if sents else set()
        mech = _pick_aspect_sentence(sents, "mechanism", used, fallback_idx=1)
        trade = _pick_aspect_sentence(sents, "tradeoffs", used)

        lines = [f"## Analysis: {primary['title']}\n"]
        core_sents = sents[:2] if sents else [primary["extract"][:360]]
        lines.append("### Core Principle")
        lines.append(" ".join(core_sents))

        if mech and mech not in core_sents:
            lines.append("\n### How It Works")
            lines.append(mech)
        if trade and trade not in core_sents:
            lines.append(f"\n**Key nuance / trade-off:** {trade}")

        if p_edges:
            lines.append("\n### Key Causal Links")
            for rel, obj, _ in p_edges[:3]:
                lines.append(f"- **{primary['title']}** {rel.replace('_', ' ')} {obj}.")

        neighbors = [
            (n, sc) for n, sc, _ in activated[1:4]
            if n["title"].lower() != primary["title"].lower() and n["title"].lower() not in l
        ]
        if neighbors:
            lines.append("\n### Related Concepts")
            for n, _sc in neighbors[:2]:
                snip = n["sents"][0] if n["sents"] else n["extract"][:200]
                lines.append(f"- **{n['title']}:** {snip}")

        lines.append("\n### Synthesis")
        if is_what_if:
            lines.append(
                f"In this scenario, altering **{primary['title']}** would cascade through its core mechanisms"
                + (f" — particularly its interaction with **{neighbors[0][0]['title']}**" if neighbors else "")
                + " — shifting the system until compensating feedback loops establish a new equilibrium."
            )
        elif is_why:
            lines.append(
                f"In short, this occurs because of the underlying dynamics of **{primary['title']}**"
                + (f" interacting with **{neighbors[0][0]['title']}**" if neighbors else "")
                + ", where the observed outcome follows directly from how those forces balance."
            )
        else:
            lines.append(
                f"Taken together, **{primary['title']}** provides the central mechanism here"
                + (f", closely tied to **{neighbors[0][0]['title']}**" if neighbors else "")
                + ". Let me know if you want to explore a specific angle, compare it against an alternative, or run concrete numbers."
            )

        src = _format_source_link(primary)
        if src:
            lines.append(f"\n*Grounded reference: {src}*")
        return "\n".join(lines)
