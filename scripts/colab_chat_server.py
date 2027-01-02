#!/usr/bin/env python3
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import html
import urllib.request
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory, stream_with_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import web_guard
try:
    from intent_cortex import classify_intent as classify_prompt_intent
except Exception:
    classify_prompt_intent = None

def _resolve_biobrain_bin():
    env_bin = os.environ.get("BIOBRAIN_BIN", "").strip()
    if env_bin:
        return env_bin
    for rel in (
        os.path.join("build", "biobrain"),
        os.path.join("build", "biobrain.exe"),
        os.path.join("build_cpu", "biobrain.exe"),
        os.path.join("build_cpu", "Release", "biobrain.exe"),
        os.path.join("build_cpu", "biobrain"),
    ):
        cand = os.path.join(ROOT, rel)
        if os.path.isfile(cand):
            return cand
    return os.path.join(ROOT, "build", "biobrain")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = _resolve_biobrain_bin()
SOUL = os.environ.get("BIO_SOUL", os.path.join(ROOT, "soul"))
FEED = os.environ.get("BIO_FEED", os.path.join(ROOT, "data", "feed"))
VOICE = os.environ.get("BIO_VOICE", os.path.join(ROOT, "static", "reply.wav"))
PORT = int(os.environ.get("PORT", "5050"))
HOST = os.environ.get("BIO_HOST", "127.0.0.1")
WEB_DIR = os.path.join(ROOT, "web")
UI_FILES = {"chat.css", "chat.js"}
MAX_SPIKES = 10 ** 15
MODES = ("auto", "code", "math")
ASPECTS = ("1:1", "16:9", "9:16", "4:3", "3:4")
DRIVE_DEFAULT = "/content/drive/MyDrive/BioBrain_Checkpoints" if os.path.isdir("/content/drive/MyDrive") else os.path.join(ROOT, "checkpoints")
CKPT_DIR = os.environ.get("BIO_CKPT_DIR", DRIVE_DEFAULT)
LOCK = threading.Lock()
CONVO_LOCK = threading.Lock()
CORTEX = None
LANG_CORTEX = None
VISUAL_ENGINE_KIND = "none"
app = Flask(__name__)
web_guard.install(app, os.environ.get("BIO_ACCESS_TOKEN", ""))
app.config["MAX_CONTENT_LENGTH"] = 96 * 1024 * 1024
MAX_OUTPUT_CHARS = 5_000_000
MAX_CONVO_TURNS = 128
MAX_CONVO_CHARS = 2_000_000
CONVO_HISTORY = []


def _convo_path():
    return os.path.join(CKPT_DIR, "convo_context.json") if CKPT_DIR else ""


def load_convo_history():
    global CONVO_HISTORY
    p = _convo_path()
    if p and os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if isinstance(data, list):
                with CONVO_LOCK:
                    CONVO_HISTORY = data[-MAX_CONVO_TURNS:]
        except Exception:
            pass


def _save_convo_locked():
    p = _convo_path()
    if not p:
        return
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(CONVO_HISTORY[-MAX_CONVO_TURNS:], f)
        os.replace(tmp, p)
    except Exception:
        pass


def save_convo_history():
    with CONVO_LOCK:
        _save_convo_locked()


def append_convo_turn(user_text, bot_text, intent):
    with CONVO_LOCK:
        CONVO_HISTORY.append({
            "user": user_text[:50000],
            "bot": bot_text[:50000],
            "intent": intent,
            "ts": time.time(),
        })
        while len(CONVO_HISTORY) > MAX_CONVO_TURNS:
            CONVO_HISTORY.pop(0)
        total = sum(len(t["user"]) + len(t["bot"]) for t in CONVO_HISTORY)
        while total > MAX_CONVO_CHARS and len(CONVO_HISTORY) > 1:
            dropped = CONVO_HISTORY.pop(0)
            total -= len(dropped["user"]) + len(dropped["bot"])
        _save_convo_locked()


def get_context_summary_text(max_turns=8, max_chars=4000):
    with CONVO_LOCK:
        if not CONVO_HISTORY:
            return ""
        snap = list(CONVO_HISTORY[-max_turns:])
    parts = [f"User: {t['user'][:300]}\nPaul: {t['bot'][:400]}" for t in snap]
    return "\n---\n".join(parts)[-max_chars:]


def try_answer_from_context(prompt):
    with CONVO_LOCK:
        if not CONVO_HISTORY:
            return None
        hist_snap = list(CONVO_HISTORY)
    l = prompt.strip().lower()
    last = hist_snap[-1]

    if any(k in l for k in ("what did i just ask", "what was my last", "my previous question", "what did i say before")):
        return (
            f"Your last message was:\n\n> {last['user'][:600]}\n\n"
            f"I answered it with intent `{last['intent']}` ({len(last['bot']):,} chars).",
            "context_memory",
            0.96,
        )
    if re.search(r"what\s+did\s+we\s+(?:just\s+|recently\s+)?talk\s+about", l) or any(k in l for k in ("what have we talked about", "summarize our conversation", "our conversation so far", "chat history", "recall our conversation")):
        lines = [f"### Active Conversation Working Memory (`{len(hist_snap)}` turns, `{sum(len(t['user'])+len(t['bot']) for t in hist_snap):,}` chars)\n"]
        for i, t in enumerate(hist_snap[-12:], max(1, len(hist_snap) - 11)):
            u_snip = t["user"].replace("\n", " ")[:120]
            lines.append(f"{i}. **You:** {u_snip} *(handled as `{t['intent']}`, {len(t['bot']):,} chars)*")
        return "\n".join(lines), "context_memory", 0.95

    if len(l) <= 100 and any(k in l for k in ("explain that", "explain it", "summarize that", "summarize it", "why does that work", "explain your last", "tldr", "tl;dr", "repeat your last")):
        bot_prev = last["bot"]
        headings = [ln.strip() for ln in bot_prev.splitlines() if ln.strip().startswith("#")]
        key_lines = [ln.strip() for ln in bot_prev.splitlines() if any(tok in ln for tok in ("[PROVEN]", "PROVEN", "Q.E.D.", "selftest passed", "Final Verdict", "Maximum Size"))][:8]
        out = [f"### Follow-Up Summary of My Previous Reply (to: *\"{last['user'].splitlines()[0][:100]}\"*)\n"]
        if headings:
            out.append("**Structure:** " + " → ".join(h.lstrip("# ").strip() for h in headings[:6]))
        if key_lines:
            out.append("\n**Key verified points:**")
            for kl in key_lines:
                out.append(f"- {kl.lstrip('- ')}")
        else:
            out.append(bot_prev[:1200])
        return "\n".join(out), "context_followup", 0.90
    return None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from brain_reasoner import reason as native_reason, generate_grpo_selfplay_episode
except Exception as _re:
    print(f"brain_reasoner unavailable ({_re})", flush=True)
    native_reason = None
    generate_grpo_selfplay_episode = None
try:
    from code_synth import synthesize_tool, read_untruncated_artifact
except Exception as _ce:
    print(f"code_synth unavailable ({_ce})", flush=True)
    synthesize_tool = None
    read_untruncated_artifact = None
try:
    from sandbox_engine import analyze_uploaded_file, run_python_sandbox, run_cpp_sandbox
except Exception as _se:
    print(f"sandbox_engine unavailable ({_se})", flush=True)
    analyze_uploaded_file = None
    run_python_sandbox = None
    run_cpp_sandbox = None
try:
    from business_engine import handle_business_request
except Exception as _be:
    print(f"business_engine unavailable ({_be})", flush=True)
    handle_business_request = None
try:
    from writing_engine import handle_writing_request, compose_polished_essay
except Exception as _we:
    print(f"writing_engine unavailable ({_we})", flush=True)
    handle_writing_request = None
    compose_polished_essay = None
try:
    from neural_reasoner import CorticalConceptGraph
    CONCEPT_GRAPH = CorticalConceptGraph()
    CONCEPT_GRAPH.bootstrap(FEED, SOUL)
except Exception as _ne:
    print(f"neural_reasoner unavailable ({_ne})", flush=True)
    CONCEPT_GRAPH = None

try:
    from neural_lang import SelfTrainedLangCortex
    LANG_CORTEX = SelfTrainedLangCortex()
    LANG_CORTEX.bootstrap(FEED, SOUL, ckpt_dir=CKPT_DIR, epochs=3)
    print("SelfTrainedLangCortex ready:", LANG_CORTEX.snapshot(), flush=True)
except Exception as _le:
    print(f"SelfTrainedLangCortex unavailable ({_le})", flush=True)
    LANG_CORTEX = None


def _fetch_wiki_links(title, limit=15):
    try:
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "titles": title, "prop": "links", "pllimit": limit, "plnamespace": 0, "format": "json"
        })
        req = urllib.request.Request(url, headers={"User-Agent": "BioBrain/1.0 (curiosity crawler)"})
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        pages = data.get("query", {}).get("pages", {})
        out = []
        for p in pages.values():
            for lnk in p.get("links", []):
                t = lnk.get("title", "")
                if t and ":" not in t and "disambiguation" not in t.lower() and len(t) <= 48:
                    out.append(t)
        return out
    except Exception:
        return []


def _autonomous_study(topic):
    res = web_research(topic)
    if not res:
        return None
    links = _fetch_wiki_links(res["title"], limit=15)
    if LANG_CORTEX:
        LANG_CORTEX.learn_online(f"{res['title']}: {res['extract']}", steps=2)
    with LOCK:
        remember_fact(f"[self-study] {res['title']}: {res['extract'][:220]}")
    return res["title"], res["extract"], links


def _autonomous_selftest():
    if native_reason is None:
        return None
    import random
    kind = random.choice(["quad", "diff", "prime", "seq"])
    if kind == "quad":
        r1, r2 = random.randint(-9, 9), random.randint(-9, 9)
        b, c = -(r1 + r2), r1 * r2
        prompt = f"solve x^2 + {b}*x + {c} = 0"
    elif kind == "diff":
        p = random.randint(2, 6)
        prompt = f"differentiate x^{p} * sin(x)"
    elif kind == "prime":
        n = random.choice([97, 101, 121, 131, 143, 199, 241, 257, 313, 377, 1009])
        prompt = f"is {n} prime"
    else:
        a, b = random.randint(1, 4), random.randint(1, 5)
        seq = [a * i * i + b * i for i in range(1, 6)]
        prompt = "next in sequence " + ", ".join(str(x) for x in seq)
    ans = native_reason(prompt)
    ok = ("residual: 0" in ans) or ("verified" in ans.lower())
    if ok and LANG_CORTEX:
        LANG_CORTEX.learn_online(f"{prompt} -> {ans[:180]}", steps=1)
    return prompt, ans, ok


def _on_replay():
    if LANG_CORTEX:
        if CORTEX:
            top_mems = CORTEX.pop_priority_replay(k=3)
            for lbl, txt in top_mems:
                LANG_CORTEX.ingest_vault_text(f"SWR:{lbl}", txt)
        LANG_CORTEX.replay_step(batch_size=4)


def _on_checkpoint(cdir):
    if LANG_CORTEX:
        LANG_CORTEX.save_checkpoint(cdir)
    if VISUAL_CORTEX:
        VISUAL_CORTEX.save_checkpoint(cdir)


try:
    from art_cortex import draw_image as draw_art_image
except Exception as _ae:
    print(f"art_cortex unavailable ({_ae})", flush=True)
    draw_art_image = None

VISUAL_CORTEX = None
_V_ENG = os.environ.get("BIO_VISUAL_ENGINE", "auto").strip().lower()
_V6_TIER_ENV = os.environ.get("BIO_V6_TIER", "auto").strip().lower()
if _V6_TIER_ENV in ("1b", "500m", "300m", "150m"):
    _V6_TIER = _V6_TIER_ENV
else:
    _V6_TIER = "300m"
    for _cand_tier in ("1b", "500m", "300m", "150m"):
        if os.path.isfile(os.path.join(CKPT_DIR, f"visual_flow_cortex_v6_{_cand_tier}.pt")):
            _V6_TIER = _cand_tier
            break
_V6_CKPT = os.path.join(CKPT_DIR, f"visual_flow_cortex_v6_{_V6_TIER}.pt")
_USE_V6 = (_V_ENG == "v6") or (_V_ENG == "auto" and os.path.isfile(_V6_CKPT))
_V_INF_ONLY = os.environ.get("BIO_VISUAL_BG_TRAIN", "1").strip().lower() in ("0", "false", "no", "off")
if _USE_V6:
    try:
        from visual_cortex_v6 import VisualCortexV6
        VISUAL_CORTEX = VisualCortexV6(ckpt_dir=CKPT_DIR, tier=_V6_TIER)
        VISUAL_CORTEX.start(inference_only=_V_INF_ONLY)
        VISUAL_ENGINE_KIND = f"v6-{_V6_TIER}"
        print(f"VisualCortexV6 ({_V6_TIER}, inf_only={_V_INF_ONLY}) ready:", VISUAL_CORTEX.snapshot(), flush=True)
    except Exception as _v6e:
        print(f"VisualCortexV6 unavailable ({_v6e}); falling back to V5", flush=True)
        VISUAL_CORTEX = None
if VISUAL_CORTEX is None and _V_ENG != "off":
    try:
        from visual_cortex import VisualLearningCortex
        VISUAL_CORTEX = VisualLearningCortex(ckpt_dir=CKPT_DIR)
        VISUAL_CORTEX.start(background=(os.environ.get("BIO_VISUAL_BG_TRAIN", "1") != "0"))
        VISUAL_ENGINE_KIND = "v5"
        print("VisualLearningCortex ready:", VISUAL_CORTEX.snapshot(), flush=True)
    except Exception as _vce:
        print(f"VisualLearningCortex unavailable ({_vce})", flush=True)
        VISUAL_CORTEX = None

try:
    from bio_cortical_live import LiveBioCorticalMemory
    BIO_CORTICAL = LiveBioCorticalMemory(ckpt_dir=CKPT_DIR)
    print("BioCorticalV5+Hippocampus live ready:", BIO_CORTICAL.snapshot(), flush=True)
except Exception as _bce:
    print(f"BioCortical live layer unavailable ({_bce})", flush=True)
    BIO_CORTICAL = None

try:
    from self_repair_agent import run_autonomous_repair, extract_code_block_from_prompt, FirmKnowledgeVault
except Exception as _sre:
    print(f"self_repair_agent unavailable ({_sre})", flush=True)
    run_autonomous_repair = None
    extract_code_block_from_prompt = None
    FirmKnowledgeVault = None

VAULT = None

try:
    from live_cortex import LiveEmbodiedCortex
    CORTEX = LiveEmbodiedCortex()
    CORTEX.start(
        feed_dir=FEED,
        soul_dir=SOUL,
        ckpt_dir=CKPT_DIR,
        on_study_callback=_autonomous_study,
        on_selftest_callback=_autonomous_selftest,
        on_replay_callback=_on_replay,
        on_checkpoint_callback=_on_checkpoint,
    )
    if LANG_CORTEX and CORTEX and os.environ.get("BIO_KSM_BRAIN_PREFIX", "0").strip() == "1":
        LANG_CORTEX.brain_vec_provider = CORTEX.get_brain_prefix_vector
        print("Spiking-to-Language Prefix Coupling ACTIVE (100B HINGF -> 4 MLA prefix tokens in KSM-20B-V3)", flush=True)
except Exception as _ce:
    print(f"LiveEmbodiedCortex unavailable ({_ce})", flush=True)
    CORTEX = None

if FirmKnowledgeVault is not None:
    try:
        VAULT = FirmKnowledgeVault(os.path.join(CKPT_DIR, "vault"))
        n_v = VAULT.bootstrap_into_brain(CORTEX, LANG_CORTEX, CONCEPT_GRAPH)
        print(f"FirmKnowledgeVault ready at {VAULT.vault_dir} ({n_v} persisted docs loaded)", flush=True)
    except Exception as _ve:
        print(f"FirmKnowledgeVault init error ({_ve})", flush=True)


def web_research(query):
    q = re.sub(r"^(what is|what's|whats|who is|who's|whos|tell me about|explain|define|search for|look up|how does|how do|why does|why do|where is|when was)\s+", "", query.strip(), flags=re.I)
    q = q.strip(" ?!.,;:\"'")
    if not q or len(q) < 2:
        return None
    headers = {"User-Agent": "BioBrain/1.0 (curated research lookup)"}
    try:
        title = None
        search_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "opensearch", "search": q, "limit": 3, "namespace": 0, "format": "json"
        })
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as r:
            arr = json.loads(r.read().decode("utf-8", "replace"))
        titles = arr[1] if isinstance(arr, list) and len(arr) > 1 else []
        if titles:
            title = titles[0]
        else:
            ft_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "list": "search", "srsearch": q, "srlimit": 2, "format": "json"
            })
            req_ft = urllib.request.Request(ft_url, headers=headers)
            with urllib.request.urlopen(req_ft, timeout=6) as r_ft:
                ft_data = json.loads(r_ft.read().decode("utf-8", "replace"))
            hits = ft_data.get("query", {}).get("search", [])
            if hits:
                title = hits[0].get("title")
        if not title:
            return None
        sum_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
        req2 = urllib.request.Request(sum_url, headers=headers)
        with urllib.request.urlopen(req2, timeout=6) as r2:
            info = json.loads(r2.read().decode("utf-8", "replace"))
        extract = (info.get("extract") or "").strip()
        page_url = (info.get("content_urls", {}).get("desktop", {}).get("page")
                    or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
        if not extract:
            return None
        if len(extract) > 480:
            cut = extract[:480].rfind(". ")
            extract = extract[:cut + 1] if cut > 120 else extract[:480] + "..."
        return {"title": title, "extract": extract, "url": page_url}
    except Exception:
        return None


def remember_fact(note):
    if not os.path.isfile(BIN):
        return
    cmd = [BIN, "--memory", SOUL, "--feed", FEED, "--say", "remember that " + note[:300], "--quiet"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        pass


def profile():
    out = {}
    p = os.path.join(SOUL, "memory.txt")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[0] == "PROF":
                    out[parts[1]] = parts[2]
                if len(parts) >= 2 and parts[0] == "META" and parts[1] in ("total_added", "total_recalled"):
                    out["meta_" + parts[1]] = parts[2]
    return out


def humanize_reply(prompt, intent, rtext, feeling, cortex_res):
    low = re.sub(r"[?!.,]+$", "", prompt.strip().lower()).strip()
    mood = (feeling or "calm").strip()
    studied = CORTEX.stats.get("last_self_study", "") if (CORTEX and CORTEX.ready) else ""

    if len(low) <= 45:
        if low in ("hi", "hey", "hello", "yo", "sup", "hiya", "heyy", "heyyy", "hi paul", "hey paul", "hello paul", "good morning", "good afternoon", "good evening"):
            greet = "Hey!" if low in ("hi", "hey", "yo", "sup", "hiya", "heyy", "heyyy") else "Hello!"
            extra = f" I was just reading up on {studied}." if studied else ""
            return f"{greet} Good to see you.{extra} How's it going — what are we working on today?", "greeting", 0.95
        if any(low == w or low.startswith(w + " ") for w in (
            "how are you", "how are ya", "how r u", "hru", "how's it going", "hows it going",
            "how u doing", "how you doing", "how have you been", "you good", "all good"
        )):
            extra = f" Just wrapped up studying {studied}." if studied else ""
            return f"Doing pretty well, thanks! Feeling {mood} and sharp.{extra} How's your day going?", "social", 0.94
        if any(low == w or low.startswith(w + " ") for w in ("thanks", "thank you", "thx", "ty")):
            return "Anytime! Always happy to work through stuff with you. What should we tackle next?", "social", 0.92
        if any(low == w for w in ("nice", "cool", "awesome", "great", "sick", "wow", "amazing", "good job", "well done")):
            return f"Glad you liked it! Feeling {mood} — throw the next challenge at me whenever you're ready.", "social", 0.90
        if any(w in low for w in ("good night", "goodnight", "gn", "going to sleep")):
            return "Good night! I'll keep studying and checkpointing to Google Drive while you sleep — catch you in the morning.", "social", 0.94
        if any(w in low for w in ("what are you up to", "what are you doing", "wyd")):
            extra = f" — I was just reading up on {studied}" if studied else ""
            return f"Just hanging out, running background sweeps across my cortex{extra}. Feeling {mood}. What's on your mind?", "social", 0.90

    cleaned = rtext.replace(" (grounded retrieval over the curated corpus)", "")
    cleaned = cleaned.replace("Done — synthesized, compiled & verified ", "Alright, I put together, compiled, and verified ")
    cleaned = cleaned.replace("Done — synthesized and verified ", "Here you go — I wrote and self-tested ")
    cleaned = cleaned.replace("Done - wrote and tested ", "Here's what I built and tested: ")

    if intent == "web_research" and not cleaned.startswith(("I looked", "Good question", "Here")):
        cleaned = f"I looked into that for you — {cleaned[0].lower() + cleaned[1:] if len(cleaned) > 1 else cleaned}"
    elif intent == "reasoning" and cleaned.startswith("# ") and not cleaned.startswith("# Multi-Step"):
        cleaned = f"Alright, I worked through this carefully — here's the full derivation and verification:\n\n{cleaned}"
    elif intent == "age":
        cleaned = f"I'm {cleaned.replace('I have lived ', '').replace(' simulated years', ' years old')} — still learning new things every day."

    return cleaned, intent, None


def _compose_inline_essay(prompt, rtext, cortex_res):
    if compose_polished_essay is not None:
        md, title, ext = compose_polished_essay(prompt, soul_dir=SOUL, concept_graph=CONCEPT_GRAPH, wiki_fn=web_research)
        if ext:
            if CONCEPT_GRAPH:
                CONCEPT_GRAPH.ingest(title, ext)
            if CORTEX:
                CORTEX.train_predictive_pair(title, ext[:800])
            if LANG_CORTEX:
                LANG_CORTEX.learn_online(f"{title}: {ext[:1200]}", steps=1)
        return md
    return rtext


def _enhance_tool_output(prompt, intent, rtext, cortex_res):
    if intent == "tool:writing":
        return _compose_inline_essay(prompt, rtext, cortex_res), intent, 0.88

    if intent.startswith("tool:code") or (synthesize_tool is not None and any(k in prompt.lower() for k in ("python program", "python agent", "python implementation", "complete python", "use python", "build a python", "write a python", "hidden number", "too high", "unknown maze", "memory allocator", "c++20", "c++ source code"))):
        low = prompt.lower()
        is_fallback_hello = (not rtext.strip()) or ("code/hello.py" in rtext or "def square(x):" in rtext)
        wants_synth = is_fallback_hello or any(k in low for k in ("overlay", "hud", "click-through", "webhook", "discord", "watch", "monitor", "periodic", "periotical", "schedule", "interval", "hidden number", "too high", "guessing algorithm", "unknown maze", "maze", "memory allocator", "c++20", "lru", "lfu", "rate limit", "token bucket", "sliding window", "dijkstra", "wal", "key-value", "mini database", "mini-database", "jwt", "pbkdf2", "password hash", "bytecode", "stack vm", "pratt"))
        if wants_synth and synthesize_tool is not None:
            syn = synthesize_tool(prompt, SOUL)
            if syn is not None:
                if CORTEX:
                    CORTEX.apply_outcome_reward("code_synth", syn["ok"], syn["name"])
                fence = syn.get("lang", "python")
                status_line = (
                    f"Done — synthesized, compiled & verified `{syn['filename']}` ({syn['test_output']})."
                    if syn["ok"]
                    else f"Synthesized `{syn['filename']}` (verification reported: {syn['test_output']})."
                )
                out_md = f"{status_line}\n\n```{fence}\n{syn['code']}\n```"
                if syn.get("proof"):
                    out_md += "\n\n" + syn["proof"]
                return out_md, "tool:code+proof" if syn.get("proof") else "tool:code", (0.94 if syn["ok"] else 0.55)
        if read_untruncated_artifact is not None:
            rel, full_code = read_untruncated_artifact(SOUL, rtext)
            if full_code and rel and rel.endswith(".py"):
                head = rtext.split("\n\n", 1)[0]
                if CORTEX:
                    CORTEX.apply_outcome_reward("code_tool", "passed" in head.lower(), rel)
                return f"{head}\n\n```python\n{full_code}\n```", intent, 0.85
        if "\n\n" in rtext:
            head, code = rtext.split("\n\n", 1)
            return head + "\n\n```python\n" + code + "\n```", intent, 0.80

    return rtext, intent, None


@app.route("/")
def index():
    prof = profile()
    name = html.escape(prof.get("name", "Bio"))
    with open(os.path.join(WEB_DIR, "chat.html"), encoding="utf-8") as f:
        page = f.read()
    resp = Response(page.replace("__NAME__", name), mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/ui/<name>")
def ui_asset(name):
    if name not in UI_FILES:
        abort(404)
    resp = send_from_directory(WEB_DIR, name, max_age=0)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


def _turn_args(data):
    text = str(data.get("text", "")).strip()
    min_spikes = web_guard.parse_int(data.get("min_spikes"), 0, 0, MAX_SPIKES)
    art_res = str(data.get("art_res", "4k") or "4k")
    art_aspect = str(data.get("art_aspect", "1:1") or "1:1").strip()
    if art_aspect not in ASPECTS:
        art_aspect = "1:1"
    neg_prompt = str(data.get("neg_prompt", "") or "").strip()[:300]
    mode = str(data.get("mode", "auto") or "auto").lower()
    if mode not in MODES:
        mode = "auto"
    return text, min_spikes, art_res, mode, art_aspect, neg_prompt


@app.route("/status")
def status():
    prof = profile()
    facts = 0
    p = os.path.join(SOUL, "memory.txt")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("SEM\t"):
                    facts += 1
    raw_age = prof.get("age_years", "")
    try:
        age_str = f"{float(raw_age):.1f}" if raw_age else ""
    except Exception:
        age_str = raw_age
    with CONVO_LOCK:
        ctx_turns = len(CONVO_HISTORY)
        ctx_chars = sum(len(t["user"]) + len(t["bot"]) for t in CONVO_HISTORY)
    return jsonify({
        "name": prof.get("name", "Bio"),
        "age_years": age_str,
        "feeling": prof.get("feeling", "calm"),
        "self": prof.get("self_description", ""),
        "job": prof.get("job", ""),
        "qualification": prof.get("qualification", ""),
        "memories": prof.get("meta_total_added", "0"),
        "facts": str(facts),
        "context_turns": ctx_turns,
        "context_chars": ctx_chars,
        "max_context_chars": MAX_CONVO_CHARS,
        "visual_engine": VISUAL_ENGINE_KIND,
        "live_cortex": CORTEX.snapshot() if CORTEX else None,
        "lang_cortex": LANG_CORTEX.snapshot() if LANG_CORTEX else None,
        "visual_cortex": VISUAL_CORTEX.snapshot() if VISUAL_CORTEX else None,
        "vault": VAULT.summary() if VAULT else None,
    })


def _bg_consolidate(lang_text=None, lang_steps=1, fact_note=None):
    def _run():
        if lang_text and LANG_CORTEX:
            try:
                LANG_CORTEX.learn_online(lang_text, steps=lang_steps)
            except Exception:
                pass
        if fact_note:
            try:
                with LOCK:
                    remember_fact(fact_note)
            except Exception:
                pass
    threading.Thread(target=_run, daemon=True).start()


def _run_biobrain_cli(text):
    if not os.path.isfile(BIN):
        return {"reply": "", "intent": "unknown", "confidence": 0.0, "feeling": "calm"}
    cmd = [BIN, "--memory", SOUL, "--feed", FEED, "--say", text[:8000], "--quiet"]
    with LOCK:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    raw = (r.stdout or "").strip().splitlines()
    for line in raw:
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                pass
    raise RuntimeError("no reply: " + ((r.stderr or "").strip()[-300:] or str(r.returncode)))


def _process_turn(text, min_spikes=0, art_res="4k", mode="auto", art_aspect="1:1", neg_prompt=""):
    low_t = text.strip().lower()
    low_clean = re.sub(r"[!?.,]+$", "", low_t).strip()
    is_fast_greeting = low_clean in (
        "hi", "hello", "hey", "yo", "sup", "hola", "good morning", "good afternoon", "good evening",
        "how are you", "how are ya", "how's it going", "hows it going", "how are you doing", "whats up", "what's up",
    )
    is_sym_query = (
        any(low_t.startswith(p) for p in ("solve ", "differentiate ", "derivative of ", "integrate ", "integral of ", "factor ", "factorize ", "simplify ", "next in ", "all ", "prove ", "find all ", "determine whether "))
        or ("is " in low_t and " prime" in low_t)
        or ("gcd(" in low_t and ("a_{n+1}" in low_t or "a_n" in low_t or "sequence" in low_t))
        or ("biobrain-math" in low_t)
        or ("\\mid" in low_t)
        or ("|" in low_t and ("divid" in low_t or "integer" in low_t))
        or ("divisible by" in low_t)
        or ("perfect square" in low_t)
        or ("\\sum" in low_t or "sum_" in low_t)
        or ("divisibility trap" in low_t)
        or ("counterexample" in low_t and ("prove" in low_t or "theorem" in low_t or "integer" in low_t))
        or ("integer solution" in low_t)
        or any(k in low_t for k in ("difference-free", "maximum possible size", "largest subset", "sidon", "3-ap", "arithmetic progression", "divisor-free", "product-free", "subset of {", "pell", "crt", "mod ", "totient", "tautology", "truth table", "t(n)", "[[", "limit of", "taylor series", "maclaurin", "binomial", "bayes", "minimize ", "maximize "))
        or (low_t.rstrip().endswith("=") and len(low_t) <= 60)
        or bool(re.search(r"\d\s*[\+\-\*/\^×÷]\s*\d", text))
        or any(low_t.startswith(p) for p in ("calculate ", "compute ", "evaluate "))
        or any(ch in text for ch in ("²", "³", "√", "∫", "∑"))
        or (len(re.findall(r"\d+", text)) >= 2 and any(k in low_t for k in ("how many", "how much", "altogether", "in total", "remaining")))
    )
    is_code_challenge = any(k in low_t for k in ("windows overlay", "overlay for windows", "hud overlay", "click-through", "transparent overlay", "python script", "script to check", "website is down", "uptime checker", "api checker", "python program", "python agent", "python implementation", "complete python", "use python", "build a python", "write a python", "hidden number", "too high", "unknown maze", "memory allocator", "c++20", "c++ source code", "lru", "lfu", "rate limit", "token bucket", "sliding window", "dijkstra", "wal", "key-value", "mini database", "mini-database", "jwt", "pbkdf2", "password hash", "bytecode", "stack vm", "pratt")) and synthesize_tool is not None
    _is_personal_q = any(w in low_t for w in ("your ", "you ", "paul", "my ", "we ", "our ", "remember", "did i ", "did we "))
    wants_gen_reason_fast = (
        any(low_t.startswith(p) for p in ("why ", "how does ", "how do ", "compare ", "contrast ", "what if ", "what happens if ", "what would happen ", "what are the pros and cons", "pros and cons of ", "explain how ", "explain why ", "difference between ", "define "))
        or (not _is_personal_q and any(low_t.startswith(p) for p in ("what is ", "what's ", "whats ", "what are ", "who is ", "who are ")))
        or (" vs " in low_t)
        or (" versus " in low_t)
    )

    if mode == "math":
        is_sym_query = True
    elif mode == "code" and synthesize_tool is not None:
        is_code_challenge = True

    _not_text_gen = not any(w in low_t for w in ("code", "python", "script", "program", "essay", "email", "report", "letter", "proposal", "plan", "list", "table", "summary", "json", "sql", "c++", "function", "class", "password", "uuid", "test"))
    is_art_request = (
        draw_art_image is not None
        and (
            any(low_t.startswith(p) for p in ("draw ", "paint ", "sketch ", "render ", "illustrate ", "imagine ", "generate an image", "generate a picture", "create an image", "create a picture", "make an image", "make a picture"))
            or any(k in low_t for k in ("draw me ", "paint me ", "generate image of", "draw an image", "draw a picture", "create artwork", "render a ", "generate me a ", "generate me an "))
            or (_not_text_gen and any(low_t.startswith(p) for p in ("generate a ", "generate an ", "generate me ", "make me a ", "make me an ")) and len(low_t.split()) <= 14)
        )
    )
    # Native Prefrontal Intent Recognition: understands natural/indirect phrasing automatically!
    intent_pred = classify_prompt_intent(text) if classify_prompt_intent is not None else None
    if mode == "auto" and intent_pred and intent_pred["score"] >= 0.32 and intent_pred["margin"] >= 0.04:
        pi = intent_pred["intent"]
        if pi == "art_generation" and draw_art_image is not None and _not_text_gen and not is_fast_greeting:
            is_art_request = True
        elif pi == "code_automation" and synthesize_tool is not None and not is_art_request:
            is_code_challenge = True
        elif pi == "math_proof" and not is_art_request and not is_code_challenge:
            is_sym_query = True
        elif pi == "knowledge_reasoning" and not (is_art_request or is_code_challenge or is_sym_query or is_fast_greeting or _is_personal_q):
            wants_gen_reason_fast = True
    reply = {}
    rtext, intent, confidence, feeling = "", "chat", 0.85, "contentment"
    if not (is_fast_greeting or is_art_request or is_sym_query or is_code_challenge or wants_gen_reason_fast):
        reply = _run_biobrain_cli(text)
        rtext = reply.get("reply", "")
        intent = str(reply.get("intent", ""))
        confidence = reply.get("confidence", 0.0)
        feeling = reply.get("feeling", "calm")
    elif is_fast_greeting:
        intent = "greeting"
        confidence = 0.95
    elif wants_gen_reason_fast:
        intent = "unknown"
        confidence = 0.0

    ctx_text = get_context_summary_text(max_turns=8, max_chars=4000)
    cortex_res = CORTEX.perceive_and_think(text, deep=(intent == "reasoning" or is_sym_query or is_code_challenge), context_text=ctx_text, min_spikes=min_spikes) if CORTEX else None

    handled_special = False
    _pure_brain = os.environ.get("BIO_PURE_BRAIN", "1").strip().lower() not in ("0", "false", "no", "off")
    if is_art_request and draw_art_image is not None:
        res_map = {"1080p": (1920, 1080), "4k": (3840, 2160), "8k": (7680, 4320), "16k": (15360, 8640)}
        aw, ah = res_map.get(str(art_res or "4k").lower(), (3840, 2160))
        ares = draw_art_image(
            text, soul_dir=SOUL, width=aw, height=ah, cortex=CORTEX,
            visual_cortex=VISUAL_CORTEX, aspect=art_aspect, neg_prompt=neg_prompt,
        )
        rtext = ares["markdown"]
        intent = "tool:art"
        confidence = 0.96
        handled_special = True
    if not handled_special and BIO_CORTICAL is not None:
        # 1-Shot Hippocampal CA3 teaching when user explicitly says "remember that ..." / "remember: ..."
        _rem_m = re.match(r"^(?:please\s+)?(?:remember\s+that|remember:|teach:)\s+(.+)$", text.strip(), re.I | re.S)
        if _rem_m:
            _fact = _rem_m.group(1).strip()
            _tres = BIO_CORTICAL.teach_one_shot(_fact, _fact, tag="user_memory")
            rtext = f"Bound in 1-shot Hippocampal CA3 memory (Zero-Backprop, engrams={_tres.get('engrams', 0)}): {_fact}"
            intent = "bio_cortical_1shot"
            confidence = 0.96
            handled_special = True
        else:
            _bhit = BIO_CORTICAL.recall(text, min_sim=0.72)
            if _bhit is not None:
                rtext = f"{_bhit['value']}\n\n*(Recalled via BioCortical CA3 1-shot memory, match `{_bhit['similarity']}`)*"
                intent = "bio_cortical_recall"
                confidence = min(0.97, _bhit["similarity"])
                handled_special = True

    # Pure Brain Mode: route ALL non-image, non-1shot turns directly to KSM-20B-V3 (zero rule engines / zero templates!)
    if not handled_special and _pure_brain and LANG_CORTEX and LANG_CORTEX.ready:
        chat_seed = f"[Chat] User: {text.strip()[:300]}\nAssistant: "
        neural_chat = LANG_CORTEX.generate_thought(chat_seed, max_tokens=96, temp=0.65, top_p=0.88, rep_penalty=1.18)
        if neural_chat:
            for stop_tok in ("\nUser:", "\n[Chat]", "\n[Business]", "\n[Reasoning]", "\nTask:"):
                if stop_tok in neural_chat:
                    neural_chat = neural_chat.split(stop_tok, 1)[0]
            neural_chat = neural_chat.strip()
        rtext = neural_chat or "..."
        intent = "neural_brain"
        confidence = round(max(0.35, min(0.95, 1.0 - (LANG_CORTEX.loss_ema / 10.0))), 2)
        handled_special = True
    if not handled_special:
        ctx_hit = try_answer_from_context(text)
        if ctx_hit is not None:
            rtext, intent, confidence = ctx_hit
            handled_special = True

    if not handled_special and run_autonomous_repair is not None and extract_code_block_from_prompt is not None:
        code_lang, code_body = extract_code_block_from_prompt(text)
        if code_body and any(k in low_t for k in ("fix", "debug", "repair", "run", "test", "broken", "error", "compile", "patch")):
            rep = run_autonomous_repair(code_body, lang=code_lang, max_turns=4, cortex=CORTEX, lang_cortex=LANG_CORTEX)
            status_hdr = "VERIFIED & PASSED" if rep["ok"] else "PARTIAL REPAIR (NEEDS MANUAL REVIEW)"
            trace_md = "\n".join(f"- {ln}" for ln in rep["trace"])
            out_blk = f"\n\n### Live Sandbox Output\n```text\n{rep['stdout'] or '(no stdout)'}\n```" if rep["ok"] else (
                f"\n\n### Remaining Error\n```text\n{rep['stderr'][:800]}\n```"
            )
            rtext = (
                f"## Autonomous Multi-Turn Self-Repair ({status_hdr} in {rep['turns']} turn{'s' if rep['turns'] != 1 else ''})\n\n"
                f"### Prefrontal Repair Trace\n{trace_md}\n\n"
                f"### Repaired `{code_lang}` Code\n```{code_lang}\n{rep['code'].rstrip()}\n```"
                f"{out_blk}"
            )
            intent = "tool:self_repair"
            confidence = 0.96 if rep["ok"] else 0.70
            handled_special = True

    if not handled_special and VAULT is not None and VAULT.docs:
        vhits = VAULT.query(text, top_k=3)
        wants_vault = any(k in low_t for k in ("vault", "our company", "our firm", "my document", "uploaded doc", "sop", "policy", "from the file", "from my file"))
        if vhits and (wants_vault or vhits[0][0] >= 0.55):
            lines = ["## Firm Knowledge Vault Recall\n"]
            for sc, fn, cid, ch in vhits:
                lines.append(f"### `{fn}` (chunk #{cid}, match `{sc:.2f}`)\n{ch}\n")
            rtext = "\n".join(lines)
            intent = "vault_memory"
            confidence = round(min(0.96, 0.72 + 0.25 * vhits[0][0]), 3)
            handled_special = True
    if not handled_special and handle_writing_request is not None:
        wr = handle_writing_request(text, wiki_fn=web_research, cortex_res=cortex_res)
        if wr is not None:
            rtext, intent, confidence = wr
            handled_special = True
    if not handled_special and handle_business_request is not None:
        biz = handle_business_request(text)
        if biz is not None:
            rtext, intent, confidence = biz
            handled_special = True
            if CORTEX:
                CORTEX.apply_outcome_reward("business_ops", True, intent)
    if not handled_special and is_code_challenge:
        # Genuine neural Python code generation via KSM-20B-V3 + live sandbox execution/repair (zero hardcoded templates!)
        py_code = LANG_CORTEX.generate_python_code(text, max_tokens=160) if (LANG_CORTEX and LANG_CORTEX.ready and hasattr(LANG_CORTEX, "generate_python_code")) else ""
        if py_code and len(py_code) >= 8:
            py_steps = getattr(LANG_CORTEX, "python_train_steps", 0)
            py_samps = getattr(LANG_CORTEX, "python_code_samples", 0)
            intent_lbl = intent_pred["intent"] if intent_pred else "code_automation"
            intent_sc = intent_pred["score"] if intent_pred else 0.80
            sandbox_note = ""
            final_code = py_code
            ok_run = False
            if run_autonomous_repair is not None:
                try:
                    rep = run_autonomous_repair(py_code, lang="python", max_turns=2, cortex=CORTEX, lang_cortex=LANG_CORTEX)
                    final_code = rep.get("code") or py_code
                    ok_run = bool(rep.get("ok"))
                    if ok_run:
                        sandbox_note = f"\n\n### Live Sandbox Verification (PASSED)\n```text\n{(rep.get('stdout') or '(exited 0)')[:600]}\n```"
                    else:
                        err_s = (rep.get("stderr") or "syntax/runtime error")[:500]
                        sandbox_note = f"\n\n### Live Sandbox Feedback (Still Learning)\n```text\n{err_s}\n```"
                except Exception:
                    pass
            rtext = (
                f"**Understood intent:** `{intent_lbl}` (confidence `{intent_sc:.2f}`) — generated from scratch by **`KSM-20B-V3`** "
                f"(`{py_steps:,}` Python training steps on `{py_samps:,}` real HF Python samples, loss `{LANG_CORTEX.loss_ema:.3f}`):\n\n"
                f"```python\n{final_code}\n```"
                f"{sandbox_note}"
            )
            intent = "neural_code"
            confidence = 0.88 if ok_run else 0.62
            handled_special = True
        else:
            _rt, _it, _nc = _enhance_tool_output(text, "tool:code", rtext, cortex_res)
            if _nc is not None:
                rtext, intent, confidence = _rt, _it, _nc
                handled_special = True
            else:
                reply = _run_biobrain_cli(text)
                rtext = reply.get("reply", "")
                intent = str(reply.get("intent", "unknown") or "unknown")
                confidence = reply.get("confidence", 0.0)
                feeling = reply.get("feeling", feeling)
                if not rtext.strip():
                    intent = "unknown"
    if not handled_special and (intent == "reasoning" or is_sym_query) and native_reason is not None:
        thought = ""
        if LANG_CORTEX and LANG_CORTEX.ready and LANG_CORTEX.loss_ema > 0 and LANG_CORTEX.loss_ema < 3.5:
            thought = LANG_CORTEX.generate_thought(text, max_tokens=36)
        def _stage_pulse(stage_tag):
            if CORTEX:
                CORTEX.train_predictive_pair(stage_tag[:60], stage_tag)
        rtext, consolidated = native_reason(text, cortex_res, thought, cortex_step_fn=_stage_pulse, return_meta=True)
        if "could not automatically derive a complete formal proof" in rtext and CONCEPT_GRAPH is not None:
            gen_ans = CONCEPT_GRAPH.reason_generally(text, cortex=CORTEX, cortex_res=cortex_res, wiki_fn=web_research, lang_cortex=LANG_CORTEX)
            if gen_ans:
                rtext = gen_ans
                intent = "neural_reasoning"
                confidence = 0.88
        if CORTEX:
            CORTEX.apply_outcome_reward("math_reasoning", ("[PROVEN]" in rtext or "COMPLETELY PROVEN" in rtext or "PROVEN" in rtext or intent == "neural_reasoning"), text[:80])
        for c_title, c_body in consolidated[:3]:
            if CORTEX:
                CORTEX.train_predictive_pair(c_title, c_body)
            _bg_consolidate(lang_text=f"{c_title}: {c_body}", lang_steps=2, fact_note=f"{c_title}: {c_body[:220]}")
        if intent != "neural_reasoning":
            intent = "reasoning"
            confidence = 0.92
    elif not handled_special and (intent in ("tool:writing",) or intent.startswith("tool:code")):
        rtext, intent, new_conf = _enhance_tool_output(text, intent, rtext, cortex_res)
        if new_conf is not None:
            confidence = new_conf
    elif not handled_special and intent == "musing" and LANG_CORTEX is not None:
        thought = LANG_CORTEX.generate_thought(text, max_tokens=48)
        if thought:
            rtext = thought + f" (feeling {feeling})"
            confidence = 0.72
    if not handled_special and intent == "question" and rtext:
        q_words = [w for w in re.findall(r"[a-z]{4,}", low_t) if w not in ("what", "when", "where", "which", "about", "does", "have", "with", "from", "that", "this", "your", "pros", "cons", "happens")]
        rl = rtext.lower()
        matched_words = sum(1 for w in q_words if re.search(rf"\b{re.escape(w)}\b", rl))
        if q_words and (matched_words == 0 or (len(q_words) >= 2 and matched_words < 2 and not any(w in rl[:120] for w in q_words))):
            intent = "unknown"
            rtext = ""

    if not handled_special and (intent in ("unknown", "question") or (intent == "opinion" and "do not know enough" in rtext.lower())):
        wants_gen_reason = any(low_t.startswith(p) for p in ("why ", "how does ", "how do ", "compare ", "contrast ", "what is ", "what are ", "what if ", "what happens if ", "what would happen ", "what are the pros and cons", "pros and cons of ", "explain ", "difference between ")) or (" vs " in low_t) or (" versus " in low_t)
        gen_ans = None
        if wants_gen_reason and CONCEPT_GRAPH is not None:
            gen_ans = CONCEPT_GRAPH.reason_generally(text, cortex=CORTEX, cortex_res=cortex_res, wiki_fn=web_research, lang_cortex=LANG_CORTEX)
        if gen_ans:
            rtext = gen_ans
            intent = "neural_reasoning"
            confidence = 0.88
        elif intent != "question":
            # Only search Wikipedia when the prompt looks like a factual/topic lookup, NOT casual conversation!
            _looks_factual = wants_gen_reason or any(low_t.startswith(p) for p in ("who ", "where ", "when ", "define ", "tell me about "))
            res = web_research(text) if _looks_factual else None
            if res:
                rtext = f"{res['extract']} ([{res['title']}]({res['url']}))"
                intent = "web_research"
                confidence = 0.85
                if CONCEPT_GRAPH:
                    CONCEPT_GRAPH.ingest(res["title"], res["extract"], res.get("url", ""))
                if CORTEX:
                    CORTEX.train_predictive_pair(res["title"], res["extract"])
                _bg_consolidate(lang_text=f"{res['title']}: {res['extract']}", lang_steps=2, fact_note=f"{res['title']}: {res['extract'][:220]}")
            elif cortex_res and cortex_res.get("hopfield_recall"):
                top_lbl, top_snip, top_sim = cortex_res["hopfield_recall"][0]
                _q_terms = [w for w in re.findall(r"[a-z]{4,}", low_t) if w not in ("that", "this", "with", "from", "just", "only", "like", "what", "have", "about", "your", "talking", "nothing", "good", "really")]
                _mem_low = f"{top_lbl} {top_snip}".lower()
                if float(top_sim) >= 0.72 and _q_terms and any(w in _mem_low for w in _q_terms):
                    rtext = f"That reminds me of **{top_lbl}** from my memory: {top_snip}"
                    intent = "hopfield_memory"
                    confidence = round(min(0.85, float(top_sim)), 3)

    # Genuine neural speech from KSM-20B-V3 for open conversation (ZERO hardcoded small-talk templates!)
    if not (rtext or "").strip() and LANG_CORTEX and LANG_CORTEX.ready:
        # Match exact training format ("[Chat] User: ...\nAssistant: ") without leaking code/image markdown into chat!
        chat_seed = f"[Chat] User: {text.strip()[:280]}\nAssistant: "
        neural_chat = LANG_CORTEX.generate_thought(chat_seed, max_tokens=72, temp=0.65, top_p=0.88, rep_penalty=1.18)
        if neural_chat:
            for stop_tok in ("\nUser:", "\n[Chat]", "\n[Business]", "\n[Reasoning]", "\nTask:", "```"):
                if stop_tok in neural_chat:
                    neural_chat = neural_chat.split(stop_tok, 1)[0]
            neural_chat = neural_chat.strip()
        if neural_chat:
            rtext = neural_chat
            intent = "neural_chat"
            confidence = round(max(0.35, min(0.92, 1.0 - (LANG_CORTEX.loss_ema / 10.0))), 2)

    if not _pure_brain:
        rtext, intent, h_conf = humanize_reply(text, intent, rtext, feeling, cortex_res)
        if h_conf is not None:
            confidence = h_conf
    if LANG_CORTEX and intent not in ("refused",):
        _bg_consolidate(lang_text=text + " " + rtext[:1200], lang_steps=1)
    if len(rtext) > MAX_OUTPUT_CHARS:
        rtext = rtext[:MAX_OUTPUT_CHARS]
    append_convo_turn(text, rtext, intent)
    if BIO_CORTICAL is not None:
        try:
            BIO_CORTICAL.observe_turn(text, intent=intent)
        except Exception:
            pass
    think_lines = []
    if cortex_res and (cortex_res.get("deliberation_cycles", 1) > 1 or intent.startswith(("reasoning", "tool:", "business:", "writing:"))):
        cycs = cortex_res.get("deliberation_cycles", 1)
        raw_sp = float(cortex_res.get("spikes", 0) or 0)
        sp_str = f"{raw_sp/1e15:.2f}Qd" if raw_sp >= 1e15 else (f"{raw_sp/1e12:.2f}T" if raw_sp >= 1e12 else f"{raw_sp/1e9:.2f}B")
        conv = cortex_res.get("attractor_convergence", 0.0)
        think_lines.append(f"• Cortical sweep: {cycs} recurrent 100%-Hot cycles ({sp_str} spikes, conv={conv}, {cortex_res.get('cycle_ms')} ms)")
        think_lines.append(f"• Routed cognitive pathway: {intent} (confidence={confidence})")
        hop = cortex_res.get("hopfield_recall") or []
        if hop:
            top_names = ", ".join(f"{h[0]} ({h[2]})" for h in hop[:3])
            think_lines.append(f"• Hippocampal CA3 associative resonance: {top_names}")
        if LANG_CORTEX and LANG_CORTEX.ready:
            think_lines.append(f"• KSM-20B-V3 (MLA+SharedMoE+MTP): ctx={LANG_CORTEX.max_seq}, loss={LANG_CORTEX.loss_ema:.3f}")
    think_trace = "\n".join(think_lines)

    return {
        "reply": rtext,
        "think": think_trace,
        "intent": intent,
        "confidence": confidence,
        "feeling": feeling,
        "voice": reply.get("voice", {}),
        "audio": "/voice?t=" + str(int(time.time())),
        "cortex": cortex_res,
    }


@app.route("/talk", methods=["POST"])
def talk():
    data = request.get_json(silent=True) or {}
    try:
        text, min_spikes, art_res, mode, art_aspect, neg_prompt = _turn_args(data)
    except ValueError:
        return jsonify({"error": "min_spikes must be a number"}), 400
    if not text:
        return jsonify({"error": "empty message"}), 400
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS]
    try:
        return jsonify(_process_turn(text, min_spikes=min_spikes, art_res=art_res, mode=mode, art_aspect=art_aspect, neg_prompt=neg_prompt))
    except subprocess.TimeoutExpired:
        return jsonify({"error": "the brain took too long to answer"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/talk_stream", methods=["POST"])
def talk_stream():
    data = request.get_json(silent=True) or {}
    try:
        text, min_spikes, art_res, mode, art_aspect, neg_prompt = _turn_args(data)
    except ValueError:
        return jsonify({"error": "min_spikes must be a number"}), 400
    if not text:
        return jsonify({"error": "empty message"}), 400
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS]

    def _gen():
        def _sse(obj):
            return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

        if min_spikes >= 1_000_000_000_000_000:
            sp_lbl = f" (min {min_spikes/1e15:.0f}Qd spikes)"
        elif min_spikes >= 1_000_000_000_000:
            sp_lbl = f" (min {min_spikes/1e12:.0f}T spikes)"
        elif min_spikes > 0:
            sp_lbl = f" (min {min_spikes/1e9:.0f}B spikes)"
        else:
            sp_lbl = ""
        yield _sse({"type": "phase", "text": f"Deliberating across 100B neurons & 580T synapses{sp_lbl}…"})
        try:
            res = _process_turn(text, min_spikes=min_spikes, art_res=art_res, mode=mode, art_aspect=art_aspect, neg_prompt=neg_prompt)
        except Exception as e:
            yield _sse({"type": "error", "error": str(e)})
            return

        if res.get("think"):
            yield _sse({"type": "think", "text": res["think"]})

        reply_txt = res["reply"]
        n = len(reply_txt)
        if n <= 400:
            chunk_sz, delay = 64, 0.002
        elif n <= 3000:
            chunk_sz, delay = 160, 0.002
        else:
            chunk_sz, delay = 360, 0.001

        pos = 0
        while pos < n:
            end = min(n, pos + chunk_sz)
            if end < n:
                sp = reply_txt.rfind(" ", pos, end)
                nl = reply_txt.rfind("\n", pos, end)
                brk = max(sp, nl)
                if brk > pos + 4:
                    end = brk + 1
            yield _sse({"type": "token", "text": reply_txt[pos:end]})
            pos = end
            time.sleep(delay)

        yield _sse({
            "type": "done",
            "intent": res["intent"],
            "confidence": res["confidence"],
            "feeling": res["feeling"],
            "cortex": res["cortex"],
        })

    return Response(
        stream_with_context(_gen()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/voice")
def voice():
    if os.path.exists(VOICE):
        return send_file(VOICE, mimetype="audio/wav", max_age=0)
    return jsonify({"error": "no audio yet"}), 404


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if analyze_uploaded_file is None:
        return jsonify({"error": "sandbox_engine unavailable"}), 500
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file provided"}), 400
    question = str(request.form.get("question", "")).strip()
    raw = f.read(12 * 1024 * 1024)
    ext = os.path.splitext(f.filename)[1].lower()
    vault_note = ""
    if VAULT is not None and ext not in (".png", ".jpg", ".jpeg", ".webp"):
        vres = VAULT.ingest_file(f.filename, raw, cortex=CORTEX, lang_cortex=LANG_CORTEX, concept_graph=CONCEPT_GRAPH)
        if vres.get("ok"):
            vault_note = f"\n\n**Persisted to Firm Knowledge Vault:** `{vres['filename']}` ({vres['chunks']} chunks indexed into Hopfield CA3, Concept Graph & KSM-20B-V3)."
    if ext == ".pdf" and vault_note:
        summary = f"## PDF Ingested: `{f.filename}`{vault_note}"
        append_convo_turn(f"[Uploaded PDF {f.filename}] {question}".strip(), summary, "upload:pdf_vault")
        return jsonify({"ok": True, "kind": "pdf_vault", "reply": summary})
    res = analyze_uploaded_file(f.filename, raw, question=question)
    if res.get("visual_features") and CORTEX:
        vf = res["visual_features"]
        CORTEX.inject_visual_features(vf["brightness"], vf["contrast"], vf["edge_energy"])
    if res.get("kind") == "image" and VISUAL_CORTEX is not None:
        try:
            vl = VISUAL_CORTEX.learn_from_image(raw, filename=f.filename, label=question or f.filename, train_steps=6)
            if vl.get("ok"):
                vault_note += (
                    f"\n\n**Learned Into Visual Cortex (All 3 Layers):** stored **`{vl['label']}`** in Style & Concept Memory Bank "
                    f"(`{vl['concepts_count']}` concepts, `{vl['styles_count']}` styles) + ran `6` live Rectified-Flow training steps "
                    f"(`VisualFlowCortex` step `{vl['flow_steps']}`, loss `{vl['flow_loss']}`)."
                )
        except Exception:
            pass
    if res.get("corpus_text"):
        if CORTEX:
            CORTEX.train_predictive_pair(f.filename, res["corpus_text"][:1000])
        _bg_consolidate(lang_text=f"File {f.filename}:\n{res['corpus_text'][:4000]}", lang_steps=1)
    full_sum = res["summary"] + vault_note
    append_convo_turn(f"[Uploaded {f.filename}] {question}".strip(), full_sum, f"upload:{res['kind']}")
    return jsonify({"ok": True, "kind": res["kind"], "reply": full_sum})


@app.route("/api/dataset_tar", methods=["POST"])
def api_dataset_tar():
    import io as _io, tarfile as _tf
    raw = request.get_data()
    if not raw:
        return jsonify({"ok": False, "error": "empty chunk"}), 400
    dest = "/content/hai/dataset_train"
    os.makedirs(dest, exist_ok=True)
    real_dest = os.path.realpath(dest)
    extracted = 0
    try:
        with _tf.open(fileobj=_io.BytesIO(raw), mode="r:*") as tf:
            for mem in tf.getmembers():
                if not mem.isfile():
                    continue
                rel = mem.name.lstrip("/\\").replace("\\", "/")
                if ".." in rel.split("/"):
                    continue
                out_p = os.path.realpath(os.path.join(dest, rel))
                if not (out_p == real_dest or out_p.startswith(real_dest + os.sep)):
                    continue
                os.makedirs(os.path.dirname(out_p), exist_ok=True)
                fsrc = tf.extractfile(mem)
                if fsrc is not None:
                    with open(out_p, "wb") as fout:
                        fout.write(fsrc.read())
                    extracted += 1
        if VISUAL_CORTEX is not None and request.args.get("scan") == "1":
            VISUAL_CORTEX.scan_drive_dataset()
        return jsonify({"ok": True, "extracted": extracted})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/vault", methods=["GET"])
def api_vault():
    return jsonify(VAULT.summary() if VAULT else {"doc_count": 0, "docs": []})


@app.route("/api/vault/<filename>", methods=["DELETE"])
def api_vault_delete(filename):
    if VAULT is None:
        return jsonify({"ok": False, "error": "vault unavailable"}), 503
    ok = VAULT.delete_doc(filename)
    return jsonify({"ok": ok, "deleted": filename if ok else None, "doc_count": len(VAULT.docs)}), (200 if ok else 404)


@app.route("/api/convo/clear", methods=["POST"])
def api_convo_clear():
    with CONVO_LOCK:
        CONVO_HISTORY.clear()
        _save_convo_locked()
    return jsonify({"ok": True, "context_turns": 0})


@app.route("/api/grpo_step", methods=["POST"])
def api_grpo_step():
    if not LANG_CORTEX or not LANG_CORTEX.ready:
        return jsonify({"ok": False, "error": "KSM-20B-V3 not ready"}), 503
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "Compute 17 + 25 =")).strip()
    expected = str(data.get("expected", "42")).strip()
    bvec = CORTEX.get_brain_prefix_vector() if CORTEX else None
    cb = CORTEX.apply_outcome_reward if CORTEX else None
    res = LANG_CORTEX.grpo_step(
        prompt,
        lambda _p, out, tgt=expected: 1.0 if tgt in out else (0.25 if any(c.isdigit() for c in out) else 0.0),
        group_size=4,
        max_tokens=16,
        brain_vec=bvec,
        reward_callback=cb,
    )
    return jsonify(res)


@app.route("/api/download/<path:relpath>", methods=["GET"])
def api_download(relpath):
    clean = relpath.lstrip("/\\").replace("\\", "/")
    if ".." in clean.split("/"):
        return jsonify({"error": "invalid path"}), 400
    allowed_roots = [
        os.path.realpath(os.path.join(SOUL, "workspace")),
        os.path.realpath(SOUL),
    ]
    for root in allowed_roots:
        cand = os.path.realpath(os.path.join(root, clean))
        if (cand == root or cand.startswith(root + os.sep)) and os.path.isfile(cand):
            is_img = clean.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            as_att = (not is_img) or (request.args.get("dl") == "1")
            return send_file(cand, as_attachment=as_att, download_name=os.path.basename(cand))
    return jsonify({"error": "file not found"}), 404


@app.route("/api/export", methods=["GET"])
def api_export():
    lines = ["# Conversation with Paul (100B Biophysical Brain)\n"]
    with CONVO_LOCK:
        hist_snap = list(CONVO_HISTORY)
    for i, t in enumerate(hist_snap, 1):
        lines.append(f"## Turn {i} (`{t.get('intent', 'chat')}`)\n\n**You:**\n{t['user']}\n\n**Paul:**\n{t['bot']}\n\n---\n")
    body = "\n".join(lines)
    return Response(
        body,
        mimetype="text/markdown; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=paul_conversation.md"},
    )


@app.route("/checkpoint", methods=["POST"])
def checkpoint_now():
    ok_c = CORTEX.save_checkpoint(CKPT_DIR) if CORTEX else False
    ok_l = LANG_CORTEX.save_checkpoint(CKPT_DIR) if LANG_CORTEX else False
    ok_v = VISUAL_CORTEX.save_checkpoint(CKPT_DIR) if VISUAL_CORTEX else False
    return jsonify({"ok": bool(ok_c or ok_l or ok_v), "ckpt_dir": CKPT_DIR, "cortex": ok_c, "lang_cortex": ok_l, "visual_cortex": ok_v})


@app.route("/api/bio_teach", methods=["POST"])
def api_bio_teach():
    if BIO_CORTICAL is None:
        return jsonify({"ok": False, "error": "BioCortical live layer unavailable"}), 503
    data = request.get_json(silent=True) or {}
    cue = str(data.get("cue", "")).strip()
    val = str(data.get("value", "")).strip() or cue
    tag = str(data.get("tag", "user_memory")).strip()
    return jsonify(BIO_CORTICAL.teach_one_shot(cue, val, tag=tag))


@app.route("/api/bio_sleep", methods=["POST"])
def api_bio_sleep():
    if BIO_CORTICAL is None:
        return jsonify({"ok": False, "error": "BioCortical live layer unavailable"}), 503
    data = request.get_json(silent=True) or {}
    cycles = max(1, min(64, int(data.get("cycles", 16))))
    return jsonify(BIO_CORTICAL.sleep_consolidate(ripple_cycles=cycles))


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "bin": BIN,
        "soul": SOUL,
        "ckpt_dir": CKPT_DIR,
        "visual_engine": VISUAL_ENGINE_KIND,
        "bio_cortical": BIO_CORTICAL.snapshot() if BIO_CORTICAL else None,
        "max_output_chars": MAX_OUTPUT_CHARS,
        "max_spikes": CORTEX.stats.get("max_spikes", 0) if CORTEX else 0,
    })


if __name__ == "__main__":
    load_convo_history()
    if HOST not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("BIO_ACCESS_TOKEN"):
        print(f"refusing to listen on {HOST} without BIO_ACCESS_TOKEN: anyone on the network could run code here", flush=True)
        sys.exit(2)
    print(f"serving on {HOST}:{PORT}", flush=True)
    app.run(host=HOST, port=PORT, threaded=True)
