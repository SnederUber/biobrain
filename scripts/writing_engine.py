#!/usr/bin/env python3
"""
writing_engine.py — Frontier Long-Form Writing, Executive Memo, Thread & Readability Editing Studio.

Pure native BioBrain module (zero external AI). Composes structured essays, executive memos,
LinkedIn/X threads, case studies, press releases, and performs deterministic text editing
(condense, bulletize, readability & Flesch-Kincaid grade scoring).
"""

import json
import math
import os
import re
import urllib.parse
import urllib.request


def readability_stats(text):
    words = re.findall(r"[A-Za-z0-9']+", text)
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_words = max(1, len(words))
    n_sents = max(1, len(sents))
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in words)
    fk_grade = 0.39 * (n_words / n_sents) + 11.8 * (syllables / n_words) - 15.59
    read_sec = int(round((n_words / 220.0) * 60))
    return {
        "words": len(words),
        "sentences": len(sents),
        "avg_sentence_len": round(n_words / n_sents, 1),
        "fk_grade": round(max(1.0, fk_grade), 1),
        "read_time": f"{read_sec // 60}m {read_sec % 60}s" if read_sec >= 60 else f"{read_sec}s",
    }


def _extract_subject(prompt):
    m = re.search(r"(?:about|on|for|regarding)\s+([^\.\?\n]{2,90})", prompt, re.I)
    if m:
        return m.group(1).strip()
    return re.sub(r"^(?:please\s+)?(?:write|draft|create|compose)\s+(?:me\s+)?(?:a|an)?\s*", "", prompt, flags=re.I).strip()[:70]


def _ensure_period(s):
    s = re.sub(r"\s+", " ", s.strip())
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _fetch_rich_article(topic):
    """Fetch a rich multi-paragraph Wikipedia extract (up to 4,500 chars) + canonical URL for deep essays."""
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch="
            + urllib.parse.quote(topic)
            + "&srlimit=1&format=json"
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "BioBrain-Paul/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            sdata = json.loads(r.read().decode("utf-8", "replace"))
        hits = (sdata.get("query") or {}).get("search") or []
        if not hits:
            return None
        title = hits[0]["title"]
        ext_url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts|info&inprop=url"
            "&explaintext=1&exchars=4200&titles="
            + urllib.parse.quote(title)
            + "&format=json"
        )
        req2 = urllib.request.Request(ext_url, headers={"User-Agent": "BioBrain-Paul/1.0"})
        with urllib.request.urlopen(req2, timeout=8) as r2:
            edata = json.loads(r2.read().decode("utf-8", "replace"))
        pages = (edata.get("query") or {}).get("pages") or {}
        for _, pg in pages.items():
            txt = (pg.get("extract") or "").strip()
            if txt:
                return {
                    "title": pg.get("title", title),
                    "url": pg.get("fullurl", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"),
                    "extract": txt,
                }
    except Exception:
        pass
    return None


def _split_clean_paragraphs(raw_text):
    """Split Wikipedia plain text into clean prose paragraphs, dropping raw == headings == and stubs."""
    paras = []
    for blk in re.split(r"\n{2,}", raw_text):
        b = blk.strip()
        if not b or b.startswith("=="):
            continue
        # Strip inline == Heading == prefixes if glued
        b = re.sub(r"^=+[^=]+=+\s*", "", b).strip()
        if len(b) >= 90:
            paras.append(_ensure_period(b))
    return paras


def compose_polished_essay(prompt, soul_dir="", concept_graph=None, wiki_fn=None):
    """
    Compose a cohesive, detailed, multi-section essay with strict Markdown hierarchy,
    consistent [Title](url) citations, smooth narrative transitions, readability stats,
    and a saved downloadable Markdown file (zero pasted debug disclaimers).
    """
    topic = _extract_subject(prompt)
    art = _fetch_rich_article(topic)
    if not art and wiki_fn:
        art = wiki_fn(topic)
    title = art["title"] if art else topic.title()
    url = art.get("url", "") if art else ""
    paras = _split_clean_paragraphs(art["extract"]) if (art and art.get("extract")) else []

    # Pull 2-3 genuinely related concepts from Paul's CorticalConceptGraph for thematic synthesis
    related = []
    if concept_graph is not None:
        for node, sc, _ in concept_graph.spread_activation(title + " " + topic, top_k=6):
            nt = node["title"]
            if nt.lower() == title.lower() or nt.lower() in prompt.lower() or len(nt) > 50:
                continue
            if node.get("sents"):
                related.append((nt, _ensure_period(node["sents"][0]), node.get("url", "")))
            if len(related) >= 3:
                break

    cite_main = f"([{title}]({url}))" if url else ""
    intro = paras[0] if len(paras) >= 1 else _ensure_period(
        f"{title} plays a foundational role across both natural systems and human understanding, shaping how complex processes interact at every scale"
    )
    body1 = paras[1] if len(paras) >= 2 else _ensure_period(
        f"Examining {title} closely reveals an interplay of physical structure, dynamics, and environmental feedback that makes it indispensable to the systems that depend on it"
    )
    body2 = paras[2] if len(paras) >= 3 else (
        _ensure_period(f"Beyond its immediate properties, {title} connects directly to wider ecological, technological, and societal processes")
    )

    sections = [
        f"# {title}\n",
        "## 1. Introduction",
        f"{intro} {cite_main}".strip() + "\n",
        "## 2. Core Structure and Mechanisms",
        body1 + "\n",
    ]
    if len(paras) >= 3:
        sections.append(body2 + "\n")

    if related:
        sections.append("## 3. Broader Systems and Interconnections")
        lead_names = ", ".join(r[0] for r in related)
        sections.append(
            f"Understanding {title} in isolation misses how deeply it interacts with neighboring domains—most notably {lead_names}. "
            + " ".join(
                f"{r[1]} ([{r[0]}]({r[2]}))" if r[2] else r[1]
                for r in related
            )
            + "\n"
        )

    sections.append("## 4. Significance and Outlook")
    sections.append(
        _ensure_period(
            f"Taken as a whole, {title} illustrates why foundational concepts rarely operate in a vacuum: "
            f"their physical or theoretical properties ripple outward into the larger systems around them. "
            f"Continued scientific and analytical study of {title} remains essential for making resilient, evidence-based decisions"
        )
        + "\n"
    )

    # Consistent References section
    refs = []
    if url:
        refs.append(f"- [{title}]({url})")
    for nt, _, rurl in related:
        if rurl:
            refs.append(f"- [{nt}]({rurl})")
    if refs:
        sections.append("## References")
        sections.extend(refs)
        sections.append("")

    full_md = "\n".join(sections).strip() + "\n"
    st = readability_stats(full_md)
    full_md += f"\n*{st['words']} words · ~{st['read_time']} read · Flesch-Kincaid Grade {st['fk_grade']}*\n"

    # Save clean downloadable Markdown file
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "essay"
    rel = f"writing/essay_{slug}.md"
    if soul_dir:
        try:
            out_fp = os.path.join(soul_dir, "workspace", rel)
            os.makedirs(os.path.dirname(out_fp), exist_ok=True)
            with open(out_fp, "w", encoding="utf-8") as f:
                f.write(full_md)
            full_md += f"\n**Download essay:** [⬇ Download `{rel}`](/api/download/{rel})"
        except Exception:
            pass
    return full_md, title, (art["extract"][:1500] if art else "")


def handle_writing_request(prompt, wiki_fn=None, cortex_res=None):
    """Handle specialized writing formats (LinkedIn/X thread, exec memo, case study, press release, readability edit)."""
    l = prompt.lower()

    # 1. Readability & Edit audit on pasted text
    if any(k in l for k in ("readability", "flesch", "proofread", "edit this:", "tighten this:", "summarize this:")):
        body = prompt.split(":", 1)[1].strip() if ":" in prompt else prompt
        st = readability_stats(body)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        bullets = "\n".join(f"- {s}" for s in sents[:8])
        return (
            f"### Editorial & Readability Audit\n\n"
            f"| Metric | Value |\n|---|---:|\n"
            f"| Word Count | `{st['words']}` |\n"
            f"| Sentences | `{st['sentences']}` (avg `{st['avg_sentence_len']}` words/sentence) |\n"
            f"| Flesch-Kincaid Grade | `{st['fk_grade']}` |\n"
            f"| Estimated Reading Time | `{st['read_time']}` |\n\n"
            f"#### Executive Bullet Summary\n{bullets}",
            "writing:edit",
            0.91,
        )

    # 2. LinkedIn / X (Twitter) Thread
    if any(k in l for k in ("linkedin post", "twitter thread", "x thread", "social post", "social thread")):
        subj = _extract_subject(prompt)
        wiki = wiki_fn(subj) if wiki_fn else None
        fact = wiki["extract"][:260] if (wiki and wiki.get("extract")) else f"Most teams underestimate how much leverage **{subj}** creates when executed systematically."
        return (
            f"### Social Thread Blueprint: **{subj.title()}**\n\n"
            f"1. **Hook:** Most people get **{subj}** backwards. Here's the 60-second breakdown that actually moves the needle:\n"
            f"2. **Core Reality:** {fact}\n"
            f"3. **The Mistake:** Focusing on vanity metrics or surface tactics instead of repeatable systems.\n"
            f"4. **The Playbook:** Start with one measurable bottleneck, run a 14-day test, and double down strictly on what compounds.\n"
            f"5. **Takeaway / CTA:** Save this for your next planning sprint — what's the #1 challenge you've seen with **{subj}**?",
            "writing:social",
            0.90,
        )

    # 3. Executive Memo / Case Study / Whitepaper
    if any(k in l for k in ("executive memo", "exec memo", "case study", "whitepaper", "press release")):
        subj = _extract_subject(prompt)
        wiki = wiki_fn(subj) if wiki_fn else None
        bg = f"{wiki['extract']} ([{wiki['title']}]({wiki['url']}))" if (wiki and wiki.get("extract")) else f"Strategic overview and operational analysis of **{subj}**."
        return (
            f"# Executive Brief: {subj.title()}\n\n"
            f"## 1. Executive Summary\n{bg}\n\n"
            f"## 2. Strategic Context & Problem\n"
            f"- Current inefficiencies create compounding cost and slower decision velocity.\n"
            f"- Addressing **{subj}** directly unlocks measurable gains in throughput, quality, and margin.\n\n"
            f"## 3. Recommended Action Plan\n"
            f"| Phase | Timeline | Owner | Success Metric |\n"
            f"|---|---|---|---|\n"
            f"| Discovery & Baseline | Week 1–2 | Ops / Strategy | Baseline KPI audit complete |\n"
            f"| Pilot Execution | Week 3–6 | Delivery Team | ≥ 20% measurable lift vs baseline |\n"
            f"| Rollout & SOP Lock-In | Week 7–12 | Leadership | Full adoption & weekly scorecard |\n\n"
            f"## 4. Key Risks & Mitigations\n"
            f"- **Scope creep:** Lock pilot to 1–2 core KPIs before expanding.\n"
            f"- **Adoption friction:** Pair rollout with a 1-page SOP and clear executive sponsor.",
            "writing:executive",
            0.91,
        )

    return None
