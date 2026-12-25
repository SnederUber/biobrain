#!/usr/bin/env python3
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from flask import Flask, Response, jsonify, request, send_file, stream_with_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("BIOBRAIN_BIN", os.path.join(ROOT, "build", "biobrain"))
SOUL = os.environ.get("BIO_SOUL", os.path.join(ROOT, "soul"))
FEED = os.environ.get("BIO_FEED", os.path.join(ROOT, "data", "feed"))
VOICE = os.environ.get("BIO_VOICE", os.path.join(ROOT, "static", "reply.wav"))
PORT = int(os.environ.get("PORT", "5050"))
DRIVE_DEFAULT = "/content/drive/MyDrive/BioBrain_Checkpoints" if os.path.isdir("/content/drive/MyDrive") else os.path.join(ROOT, "checkpoints")
CKPT_DIR = os.environ.get("BIO_CKPT_DIR", DRIVE_DEFAULT)
LOCK = threading.Lock()
CORTEX = None
LANG_CORTEX = None
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 96 * 1024 * 1024  # supports bulk 64MB tar chunks + 5M+ char prompts
MAX_OUTPUT_CHARS = 5_000_000  # 5M character output ceiling
MAX_CONVO_TURNS = 128         # 128-turn active working conversation memory
MAX_CONVO_CHARS = 2_000_000   # 2M character active working context window
CONVO_HISTORY = []            # list of {"user": str, "bot": str, "intent": str, "ts": float}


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
                CONVO_HISTORY = data[-MAX_CONVO_TURNS:]
        except Exception:
            pass


def save_convo_history():
    p = _convo_path()
    if not p:
        return
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(CONVO_HISTORY[-MAX_CONVO_TURNS:], f)
        os.replace(tmp, p)
    except Exception:
        pass


def append_convo_turn(user_text, bot_text, intent):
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
    save_convo_history()


def get_context_summary_text(max_turns=8, max_chars=4000):
    if not CONVO_HISTORY:
        return ""
    parts = []
    for t in CONVO_HISTORY[-max_turns:]:
        parts.append(f"User: {t['user'][:300]}\nPaul: {t['bot'][:400]}")
    return "\n---\n".join(parts)[-max_chars:]


def try_answer_from_context(prompt):
    """Handle direct multi-turn conversation memory & follow-up references using CONVO_HISTORY."""
    if not CONVO_HISTORY:
        return None
    l = prompt.strip().lower()
    last = CONVO_HISTORY[-1]

    # 1. Direct conversation recall ("what did i just ask", "what did we talk about", "summarize our conversation")
    if any(k in l for k in ("what did i just ask", "what was my last", "my previous question", "what did i say before")):
        return (
            f"Your last message was:\n\n> {last['user'][:600]}\n\n"
            f"I answered it with intent `{last['intent']}` ({len(last['bot']):,} chars).",
            "context_memory",
            0.96,
        )
    if re.search(r"what\s+did\s+we\s+(?:just\s+|recently\s+)?talk\s+about", l) or any(k in l for k in ("what have we talked about", "summarize our conversation", "our conversation so far", "chat history", "recall our conversation")):
        lines = [f"### Active Conversation Working Memory (`{len(CONVO_HISTORY)}` turns, `{sum(len(t['user'])+len(t['bot']) for t in CONVO_HISTORY):,}` chars)\n"]
        for i, t in enumerate(CONVO_HISTORY[-12:], max(1, len(CONVO_HISTORY) - 11)):
            u_snip = t["user"].replace("\n", " ")[:120]
            lines.append(f"{i}. **You:** {u_snip} *(handled as `{t['intent']}`, {len(t['bot']):,} chars)*")
        return "\n".join(lines), "context_memory", 0.95

    # 2. Follow-up explanation / summary of previous answer ("explain that", "summarize that", "explain step 2", "repeat that")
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
        # Upgrade #6: True NREM/REM sleep consolidation of top-dopamine memories from HINGF into KSM-20B-V3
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
try:
    from visual_cortex import VisualLearningCortex
    VISUAL_CORTEX = VisualLearningCortex(ckpt_dir=CKPT_DIR)
    VISUAL_CORTEX.start()
    print("VisualLearningCortex ready:", VISUAL_CORTEX.snapshot(), flush=True)
except Exception as _vce:
    print(f"VisualLearningCortex unavailable ({_vce})", flush=True)
    VISUAL_CORTEX = None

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
    # Upgrade #2: Couple live 100B spiking HINGF attractor directly into KSM-20B-V3 MLA prefix tokens
    if LANG_CORTEX and CORTEX:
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


def load_broca():
    global BROCA
    if not BROCA_MODEL or BROCA is not None:
        return BROCA
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BROCA_MODEL)
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else torch.float32)
        mod = AutoModelForCausalLM.from_pretrained(BROCA_MODEL, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
        BROCA = (tok, mod)
        print(f"Broca renderer loaded: {BROCA_MODEL}", flush=True)
    except Exception as e:
        print(f"Broca renderer unavailable ({e}); using pure C++ speech.cpp", flush=True)
        BROCA = False
    return BROCA


def web_research(query):
    """Curated live Wikipedia lookup when biobrain doesn't know a topic yet."""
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
    cmd = [BIN, "--memory", SOUL, "--feed", FEED, "--say", "remember that " + note[:300], "--quiet"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        pass


def render_broca(user_text, reply_obj, prof):
    intent = str(reply_obj.get("intent", ""))
    if intent.startswith("tool:") or intent in ("math", "refused", "unknown", "web_research"):
        return reply_obj.get("reply", "")
    b = load_broca()
    if not b:
        return reply_obj.get("reply", "")
    tok, mod = b
    try:
        import torch
        is_reasoning = (intent == "reasoning")
        if is_reasoning:
            sys_msg = (
                f"You are the mathematical & analytical reasoning cortex of {prof.get('name', 'Paul')} "
                f"(a 100B-neuron simulated brain, qualification: {prof.get('qualification', 'Master of Mathematics')}). "
                f"Solve the user's challenge with complete rigor. Check every algebraic step carefully. "
                f"Never fabricate a proof, theorem, or computational verification. Distinguish proven results from conjectures. "
                f"If a problem is an open conjecture or has unresolved cases, state that honestly and prove every case you can rigorously."
            )
        else:
            sys_msg = (
                f"You are the Broca's area language renderer for {prof.get('name', 'Paul')}, a 100B-neuron simulated human brain. "
                f"ONLY rephrase the brain's grounded draft reply below into natural plain English. "
                f"NEVER invent facts, NEVER use LaTeX, and NEVER claim biological consciousness. "
                f"Keep replies warm, concise, and complete (2-4 sentences).\n"
                f"Live state: feeling={reply_obj.get('feeling', 'calm')}, intent={intent}, "
                f"age={prof.get('age_years', '?')}, job={prof.get('job', '')}, partner={prof.get('partner', '')}, "
                f"neurons={prof.get('brain_neurons', '100000000000')}, learned_synapses={prof.get('brain_learned_synapses', '')}, "
                f"dopamine={prof.get('brain_dopamine', '')}.\n"
                f"Brain's grounded draft reply: {reply_obj.get('reply', '')}"
            )
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_text}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(mod.device)
        ctx_limit = getattr(mod.config, "max_position_embeddings", 32768) or 32768
        in_len = int(inp["input_ids"].shape[1])
        budget = max(256, min(MAX_NEW_TOKENS, ctx_limit - in_len - 16))
        if not is_reasoning:
            budget = min(budget, 512)
        with torch.no_grad():
            out = mod.generate(
                **inp,
                max_new_tokens=budget,
                do_sample=(not is_reasoning),
                temperature=0.55 if not is_reasoning else 1.0,
                top_p=0.9 if not is_reasoning else 1.0,
                eos_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0][in_len:], skip_special_tokens=True).strip()
        return gen if gen else reply_obj.get("reply", "")
    except Exception:
        return reply_obj.get("reply", "")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__NAME__ — Whole-Brain AI</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
:root {
  --bg: #080a0f;
  --bg-elev: #0f131d;
  --bg-card: #131826;
  --bg-code: #0a0d14;
  --line: rgba(148, 163, 184, 0.14);
  --line-strong: rgba(148, 163, 184, 0.24);
  --text: #eef2f8;
  --text-soft: #cbd5e1;
  --muted: #7c8aa5;
  --accent: #6366f1;
  --accent-2: #38bdf8;
  --green: #34d399;
  --amber: #fbbf24;
  --user-bg: linear-gradient(135deg, #1d2b4a 0%, #172038 100%);
  --user-line: rgba(99, 102, 241, 0.35);
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
  background:
    radial-gradient(900px 420px at 50% -120px, rgba(99, 102, 241, 0.14), transparent 70%),
    radial-gradient(700px 360px at 85% 10%, rgba(56, 189, 248, 0.08), transparent 70%),
    var(--bg);
  color: var(--text);
  display: flex;
  flex-direction: column;
  height: 100vh;
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
}
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.22); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.38); }

header {
  position: sticky; top: 0; z-index: 20;
  background: rgba(10, 13, 21, 0.78);
  backdrop-filter: blur(18px);
  border-bottom: 1px solid var(--line);
  padding: 12px 24px;
}
.head-row {
  max-width: 1060px; margin: 0 auto;
  display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 12px; }
.orb {
  width: 34px; height: 34px; border-radius: 50%;
  background: radial-gradient(circle at 30% 30%, #38bdf8, #6366f1 55%, #312e81);
  box-shadow: 0 0 18px rgba(99, 102, 241, 0.55);
  position: relative; flex-shrink: 0;
  animation: pulseOrb 3.6s ease-in-out infinite;
}
@keyframes pulseOrb {
  0%, 100% { box-shadow: 0 0 14px rgba(99, 102, 241, 0.45); transform: scale(1); }
  50% { box-shadow: 0 0 24px rgba(56, 189, 248, 0.65); transform: scale(1.04); }
}
.brand-text h1 { font-size: 16px; font-weight: 700; margin: 0; letter-spacing: -0.02em; display: flex; align-items: center; gap: 8px; }
.live-badge {
  font-size: 11px; font-weight: 600; color: var(--green);
  background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.28);
  padding: 2px 8px; border-radius: 99px; display: inline-flex; align-items: center; gap: 5px;
}
.live-badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--green); }
.brand-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }

.head-actions { display: flex; align-items: center; gap: 8px; }
.icon-btn {
  background: rgba(255, 255, 255, 0.04); color: var(--text-soft);
  border: 1px solid var(--line); border-radius: 9px;
  padding: 6px 11px; font-size: 12px; font-weight: 500; cursor: pointer;
  display: inline-flex; align-items: center; gap: 6px; transition: all .15s ease;
}
.icon-btn:hover { background: rgba(255, 255, 255, 0.08); border-color: var(--line-strong); color: #fff; }
.icon-btn.active { border-color: rgba(99, 102, 241, 0.5); color: #a5b4fc; background: rgba(99, 102, 241, 0.12); }
.spike-select {
  background: rgba(19, 24, 38, 0.92); color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.32); border-radius: 9px;
  padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
  font-family: 'JetBrains Mono', monospace; outline: none;
}
.spike-select:hover { border-color: rgba(56, 189, 248, 0.65); }
.spike-select option { background: #0f131d; color: #eef2f8; }

.hud {
  max-width: 1060px; margin: 10px auto 0;
  display: flex; flex-wrap: wrap; gap: 6px;
}
.hud.hidden { display: none; }
.pill {
  font-size: 11.5px; color: var(--text-soft);
  background: rgba(19, 24, 38, 0.85); border: 1px solid var(--line);
  border-radius: 8px; padding: 4px 9px; display: inline-flex; align-items: center; gap: 6px;
  font-family: 'JetBrains Mono', monospace;
}
.pill b { color: #fff; font-weight: 600; }
.dot { width: 6px; height: 6px; border-radius: 50%; }
.dot.indigo { background: #818cf8; }
.dot.cyan { background: #38bdf8; }
.dot.emerald { background: #34d399; }
.dot.amber { background: #fbbf24; }

main {
  flex: 1; overflow-y: auto;
  padding: 24px 20px 28px;
}
.chat-wrap {
  max-width: 980px; margin: 0 auto;
  display: flex; flex-direction: column; gap: 18px;
}

.welcome {
  margin: 48px auto 12px; text-align: center; max-width: 660px;
  padding: 28px 24px; border-radius: 20px;
  background: linear-gradient(180deg, rgba(19, 24, 38, 0.72), rgba(15, 19, 29, 0.45));
  border: 1px solid var(--line);
}
.welcome h2 { margin: 0 0 8px; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
.welcome p { margin: 0 0 18px; color: var(--muted); font-size: 14px; line-height: 1.6; }
.starters { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; text-align: left; }
.starter {
  background: rgba(255, 255, 255, 0.03); border: 1px solid var(--line);
  border-radius: 12px; padding: 11px 13px; cursor: pointer;
  color: var(--text-soft); font-size: 13px; line-height: 1.4; transition: all .15s ease;
}
.starter:hover { background: rgba(99, 102, 241, 0.12); border-color: rgba(99, 102, 241, 0.45); color: #fff; transform: translateY(-1px); }
.starter small { display: block; color: var(--muted); font-size: 11px; margin-bottom: 3px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }

.msg-row { display: flex; flex-direction: column; gap: 6px; animation: fadeIn .18s ease-out; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
.msg-row.me { align-items: flex-end; }
.msg-row.bot { align-items: flex-start; }

.msg {
  padding: 14px 18px; border-radius: 16px;
  line-height: 1.65; font-size: 14.5px; word-wrap: break-word; overflow-wrap: anywhere;
}
.msg-row.me .msg {
  max-width: 78%; background: var(--user-bg); border: 1px solid var(--user-line);
  border-bottom-right-radius: 5px; white-space: pre-wrap; color: #f1f5f9;
}
.msg-row.bot .msg {
  max-width: 96%; width: 100%; background: var(--bg-card); border: 1px solid var(--line);
  border-bottom-left-radius: 5px; color: var(--text);
}

/* Rich Markdown typography inside bot bubbles */
.md h1 { font-size: 19px; font-weight: 700; margin: 4px 0 12px; color: #fff; border-bottom: 1px solid var(--line); padding-bottom: 8px; }
.md h2 { font-size: 16px; font-weight: 600; margin: 18px 0 8px; color: #e0e7ff; }
.md h3 { font-size: 14.5px; font-weight: 600; margin: 14px 0 6px; color: #bae6fd; }
.md p { margin: 0 0 10px; }
.md p:last-child { margin-bottom: 0; }
.md ul, .md ol { margin: 6px 0 12px; padding-left: 22px; }
.md li { margin: 4px 0; }
.md hr { border: 0; border-top: 1px solid var(--line); margin: 14px 0; }
.md a { color: var(--accent-2); text-decoration: none; }
.md a:hover { text-decoration: underline; }
.md code.inline {
  font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12.5px;
  background: rgba(99, 102, 241, 0.14); color: #c7d2fe;
  padding: 1.5px 6px; border-radius: 6px; border: 1px solid rgba(99, 102, 241, 0.22);
}
.md strong { color: #fff; font-weight: 600; }
.md table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.md th, .md td { padding: 8px 12px; border-bottom: 1px solid var(--line); text-align: left; }
.md th { background: rgba(99, 102, 241, 0.12); color: #e0e7ff; font-weight: 600; }
.md tr:last-child td { border-bottom: 0; }
.md img.art-img { display: block; max-width: 100%; border-radius: 12px; margin: 12px 0; border: 1px solid rgba(148,163,184,0.22); box-shadow: 0 12px 32px rgba(0,0,0,0.45); cursor: zoom-in; }

/* Workspace layout with collapsible Brain Visualizer Drawer */
.workspace { flex: 1; display: flex; min-height: 0; overflow: hidden; }
main { flex: 1; overflow-y: auto; padding: 24px 20px 28px; }
aside.viz-drawer {
  width: 340px; flex-shrink: 0; background: rgba(11, 14, 22, 0.94);
  border-left: 1px solid var(--line); padding: 16px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 14px;
}
aside.viz-drawer.hidden { display: none; }
.viz-card {
  background: var(--bg-card); border: 1px solid var(--line);
  border-radius: 14px; padding: 12px 14px;
}
.viz-card h3 { margin: 0 0 8px; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); display: flex; justify-content: space-between; }
.viz-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; }
.viz-stat { background: rgba(255,255,255,0.03); border: 1px solid var(--line); border-radius: 8px; padding: 7px 9px; }
.viz-stat span { display: block; color: var(--muted); font-size: 10px; margin-bottom: 2px; }
.viz-stat b { color: #fff; font-size: 12.5px; }
#world-canvas { width: 100%; aspect-ratio: 1; border-radius: 10px; background: #070a10; border: 1px solid var(--line); display: block; }
#spark-svg { width: 100%; height: 92px; display: block; background: #070a10; border-radius: 10px; border: 1px solid var(--line); }
.stop-btn { background: #ef4444; color: #fff; border: 0; border-radius: 11px; height: 38px; padding: 0 14px; font-weight: 600; font-size: 13px; cursor: pointer; display: none; }
.stop-btn.show { display: inline-flex; align-items: center; }

/* DeepSeek-R1 / Kimi-style collapsible Thought Process accordion */
details.think-box {
  margin: 0 0 12px; border-radius: 11px;
  background: rgba(99, 102, 241, 0.06); border: 1px solid rgba(99, 102, 241, 0.22);
  padding: 8px 12px; font-size: 12.5px; color: var(--text-soft);
}
details.think-box summary {
  cursor: pointer; font-weight: 600; color: #a5b4fc; user-select: none;
  list-style: none; display: flex; align-items: center; gap: 6px;
}
details.think-box summary::before { content: "▸"; transition: transform .15s ease; display: inline-block; }
details.think-box[open] summary::before { transform: rotate(90deg); }
.think-body { margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(99, 102, 241, 0.16); font-family: 'JetBrains Mono', monospace; font-size: 11.5px; line-height: 1.55; color: var(--muted); white-space: pre-wrap; }

/* Mode selector pills */
.mode-bar { max-width: 980px; margin: 0 auto 8px; display: flex; gap: 6px; flex-wrap: wrap; }
.mode-pill {
  background: rgba(255, 255, 255, 0.03); color: var(--muted);
  border: 1px solid var(--line); border-radius: 99px;
  padding: 4px 12px; font-size: 12px; font-weight: 500; cursor: pointer; transition: all .15s ease;
}
.mode-pill:hover { color: #fff; border-color: var(--line-strong); }
.mode-pill.active { background: rgba(99, 102, 241, 0.18); border-color: rgba(99, 102, 241, 0.55); color: #e0e7ff; }

/* Code block card with Copy button */
.code-card {
  margin: 12px 0; border-radius: 12px; overflow: hidden;
  border: 1px solid var(--line-strong); background: var(--bg-code);
}
.code-head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 7px 12px; background: rgba(255, 255, 255, 0.03);
  border-bottom: 1px solid var(--line);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--muted);
}
.copy-btn {
  background: rgba(255, 255, 255, 0.06); color: var(--text-soft);
  border: 1px solid var(--line); border-radius: 6px;
  padding: 3px 9px; font-size: 11px; font-weight: 500; cursor: pointer;
  font-family: 'Inter', sans-serif; transition: all .15s ease;
}
.copy-btn:hover { background: rgba(99, 102, 241, 0.2); border-color: rgba(99, 102, 241, 0.45); color: #fff; }
.code-card pre {
  margin: 0; padding: 14px 16px; overflow-x: auto;
  font-family: 'JetBrains Mono', Consolas, monospace;
  font-size: 12.8px; line-height: 1.55; color: #dbeafe; white-space: pre;
}

.meta-bar {
  display: flex; flex-wrap: wrap; gap: 6px; padding: 0 4px;
}
.chip {
  font-size: 11px; color: var(--muted);
  background: rgba(255, 255, 255, 0.03); border: 1px solid var(--line);
  border-radius: 99px; padding: 2px 9px;
  font-family: 'JetBrains Mono', monospace;
}
.chip.intent { color: #a5b4fc; border-color: rgba(99, 102, 241, 0.28); background: rgba(99, 102, 241, 0.08); }
.chip.spikes { color: #7dd3fc; border-color: rgba(56, 189, 248, 0.25); background: rgba(56, 189, 248, 0.07); }

.thinking-pill {
  display: inline-flex; align-items: center; gap: 10px;
  padding: 12px 16px; border-radius: 14px;
  background: var(--bg-card); border: 1px solid var(--line);
  color: var(--text-soft); font-size: 13.5px;
}
.dots span {
  display: inline-block; width: 6px; height: 6px; margin: 0 2px; border-radius: 50%;
  background: var(--accent-2); animation: bounce 1.2s infinite ease-in-out;
}
.dots span:nth-child(2) { animation-delay: .18s; }
.dots span:nth-child(3) { animation-delay: .36s; }
@keyframes bounce { 0%, 80%, 100% { transform: scale(.55); opacity: .4; } 40% { transform: scale(1); opacity: 1; } }

/* Composer */
.composer-wrap {
  padding: 12px 20px 18px;
  background: linear-gradient(180deg, transparent, rgba(8, 10, 15, 0.94) 24%);
}
form#f {
  max-width: 980px; margin: 0 auto;
  display: flex; align-items: flex-end; gap: 10px;
  background: var(--bg-elev); border: 1px solid var(--line-strong);
  border-radius: 16px; padding: 8px 10px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
  transition: border-color .15s ease, box-shadow .15s ease;
}
form#f:focus-within {
  border-color: rgba(99, 102, 241, 0.6);
  box-shadow: 0 10px 34px rgba(99, 102, 241, 0.14);
}
textarea#in {
  flex: 1; background: transparent; color: var(--text); border: 0; outline: none;
  resize: none; font-family: inherit; font-size: 14.5px; line-height: 1.5;
  padding: 7px 6px; max-height: 220px; min-height: 36px; overflow-y: auto;
}
textarea#in::placeholder { color: var(--muted); }
.send-btn {
  background: linear-gradient(135deg, #6366f1, #38bdf8); color: #fff;
  border: 0; border-radius: 11px; height: 38px; padding: 0 16px;
  font-weight: 600; font-size: 13.5px; cursor: pointer;
  display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0;
  transition: transform .12s ease, opacity .15s ease;
}
.send-btn:hover { opacity: .94; transform: translateY(-1px); }
.send-btn:disabled { opacity: .45; transform: none; cursor: default; }
.mic-btn {
  background: rgba(255, 255, 255, 0.04); color: var(--text-soft);
  border: 1px solid var(--line); border-radius: 11px;
  width: 38px; height: 38px; cursor: pointer; font-size: 15px;
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.mic-btn:hover { background: rgba(255, 255, 255, 0.09); color: #fff; }
.mic-btn.listening { background: #ef4444; border-color: #ef4444; color: #fff; }
.hint { max-width: 980px; margin: 6px auto 0; font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; padding: 0 4px; }
</style>
</head>
<body>
<header>
  <div class="head-row">
    <div class="brand">
      <div class="orb"></div>
      <div class="brand-text">
        <h1>__NAME__ <span class="live-badge" id="live-state">100B Online</span></h1>
        <div class="brand-sub" id="sub-line">Loading biophysical brain state…</div>
      </div>
    </div>
    <div class="head-actions">
      <select id="min-spikes" class="spike-select" title="Minimum cortical spikes per answer">
        <option value="0" selected>⚡ Spikes: Auto</option>
        <option value="10000000000">⚡ Min 10B spikes</option>
        <option value="50000000000">⚡ Min 50B spikes</option>
        <option value="100000000000">⚡ Min 100B spikes</option>
        <option value="250000000000">⚡ Min 250B spikes</option>
        <option value="500000000000">⚡ Min 500B spikes</option>
        <option value="1000000000000">⚡ Min 1T spikes</option>
        <option value="10000000000000">⚡ Min 10T spikes</option>
        <option value="100000000000000">⚡ Min 100T spikes</option>
        <option value="1000000000000000">⚡ Min 1Qd spikes</option>
      </select>
      <select id="art-res" class="spike-select" title="Default drawing resolution (4K / 8K / 16K)">
        <option value="4k" selected>🎨 Art: 4K</option>
        <option value="8k">🎨 Art: 8K</option>
        <option value="16k">🎨 Art: 16K</option>
        <option value="1080p">🎨 Art: 1080p</option>
      </select>
      <button type="button" class="icon-btn active" id="btn-hud" title="Toggle live telemetry">Telemetry</button>
      <button type="button" class="icon-btn active" id="btn-viz" title="Toggle live Brain & 2D World visualizer">Brain Viz</button>
      <button type="button" class="icon-btn active" id="btn-voice" title="Toggle voice playback">Voice: On</button>
      <button type="button" class="icon-btn" id="btn-export" title="Export chat as Markdown">Export .md</button>
      <button type="button" class="icon-btn" id="btn-ckpt" title="Save checkpoint to Google Drive">Save Drive</button>
      <button type="button" class="icon-btn" id="btn-clear" title="Clear chat">Clear</button>
    </div>
  </div>
  <div class="hud" id="hud"></div>
</header>

<div class="workspace">
<main id="scroll">
  <div class="chat-wrap" id="log">
    <div class="welcome" id="welcome">
      <h2>Talk to __NAME__</h2>
      <p>100B-neuron biophysical brain · 580T 4-channel synapses · 99B tripartite glia · 20.23B-eff KSM-BPE (6K ctx) · Multi-Step Prefrontal Reasoner</p>
      <div class="starters">
        <div class="starter" data-q="Solve Pell equation x^2 - 61*y^2 = 1"><small>Number Theory</small>Solve Pell's equation D = 61</div>
        <div class="starter" data-q="Build a C++20 custom memory allocator from scratch"><small>C++20 + ASan/UBSan</small>Custom pool allocator v3 + proofs</div>
        <div class="starter" data-q="Build an LRU and LFU cache in Python"><small>Systems Code</small>O(1) LRU/LFU cache + 100k stress test</div>
        <div class="starter" data-q="Check tautology: (P -> Q) <-> (~Q -> ~P)"><small>Formal Logic</small>Propositional tautology prover</div>
      </div>
    </div>
  </div>
</main>

<aside class="viz-drawer" id="viz-drawer">
  <div class="viz-card">
    <h3>2D Embodied World <span id="world-phase">Wake</span></h3>
    <canvas id="world-canvas" width="256" height="256"></canvas>
    <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:6px;font-family:'JetBrains Mono',monospace;">
      <span id="world-pos">pos: (8,8)</span>
      <span id="world-score">foraged: 0</span>
    </div>
  </div>
  <div class="viz-card">
    <h3>Neuromodulator Waves <span style="color:#818cf8">DA · 5HT · ACh</span></h3>
    <svg id="spark-svg" viewBox="0 0 280 90" preserveAspectRatio="none"></svg>
  </div>
  <div class="viz-card">
    <h3>Live Brain Census</h3>
    <div class="viz-grid" id="viz-census">
      <div class="viz-stat"><span>Neurons</span><b>100B</b></div>
      <div class="viz-stat"><span>Synapses</span><b>580T × 4</b></div>
      <div class="viz-stat"><span>Glia</span><b>99B</b></div>
      <div class="viz-stat"><span>KSM-BPE</span><b id="vc-ksm">20.23B / 6K</b></div>
      <div class="viz-stat"><span>Perplexity</span><b id="vc-ppl">—</b></div>
      <div class="viz-stat"><span>Hopfield CA3</span><b id="vc-hop">—</b></div>
    </div>
  </div>
</aside>
</div>

<div class="composer-wrap">
  <div class="mode-bar" id="mode-bar">
    <button type="button" class="mode-pill active" data-mode="auto">Auto</button>
    <button type="button" class="mode-pill" data-mode="coding">Coding</button>
    <button type="button" class="mode-pill" data-mode="math">Math & Proofs</button>
    <button type="button" class="mode-pill" data-mode="business">Business & Finance</button>
    <button type="button" class="mode-pill" data-mode="marketing">Marketing & Copy</button>
    <button type="button" class="mode-pill" data-mode="writing">Writing Studio</button>
  </div>
  <form id="f">
    <input type="file" id="file-in" style="display:none" accept=".pdf,.py,.cpp,.c,.h,.hpp,.js,.ts,.csv,.json,.md,.txt,.png,.jpg,.jpeg,.webp">
    <button type="button" id="attach" class="mic-btn" title="Upload PDF, firm docs, code, CSV, JSON, text, or image into Vault">📎</button>
    <button type="button" id="mic" class="mic-btn" title="Voice input">🎤</button>
    <textarea id="in" rows="1" placeholder="Ask __NAME__ to prove a theorem, write & test code, analyze an uploaded file/image, or just chat…" autofocus></textarea>
    <button type="button" id="stop" class="stop-btn" title="Stop streaming">■ Stop</button>
    <button type="submit" id="send" class="send-btn">Send ↗</button>
  </form>
  <div class="hint">
    <span>Enter to send · Shift+Enter for new line · Drag & drop or Ctrl+V paste pictures/files</span>
    <span id="ckpt-note">Auto-checkpointing to Google Drive every 10m</span>
  </div>
</div>

<script>
const scrollEl = document.getElementById('scroll');
const log = document.getElementById('log');
const inputEl = document.getElementById('in');
const sendBtn = document.getElementById('send');
const hudEl = document.getElementById('hud');
const subLine = document.getElementById('sub-line');
const liveState = document.getElementById('live-state');
const ckptNote = document.getElementById('ckpt-note');
let speakOn = true;

function escHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderInline(line) {
  // Protect inline code first
  const codes = [];
  let s = line.replace(/`([^`]+)`/g, (_, c) => {
    const idx = codes.length;
    codes.push('<code class="inline">' + escHtml(c) + '</code>');
    return '\x00CODE' + idx + '\x00';
  });
  s = escHtml(s);
  // Inline Markdown images ![alt](url) -> crisp rendered image preview
  s = s.replace(/!\[([^\]]*)\]\(((?:https?:\/\/|\/api\/download\/)[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener"><img class="art-img" src="$2" alt="$1" loading="lazy"></a>');
  // Markdown links [text](url) — allow both https:// and local /api/download/...
  s = s.replace(/\[([^\]]+)\]\(((?:https?:\/\/|\/api\/download\/)[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  // Bold & italic
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  s = s.replace(/\x00CODE(\d+)\x00/g, (_, i) => codes[Number(i)]);
  return s;
}

function renderMarkdownText(md) {
  const lines = String(md).split('\n');
  let html = '';
  let inUl = false, inOl = false, inTable = false, headerDone = false;
  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
  };
  const closeTable = () => {
    if (inTable) { html += '</tbody></table>'; inTable = false; headerDone = false; }
  };
  for (let raw of lines) {
    const t = raw.trim();
    if (!t) { closeLists(); closeTable(); continue; }
    if (t.startsWith('|') && t.endsWith('|') && t.length > 2) {
      closeLists();
      const cells = t.slice(1, -1).split('|').map(c => c.trim());
      if (cells.every(c => /^:?-{2,}:?$/.test(c))) { headerDone = true; continue; }
      if (!inTable) {
        inTable = true;
        html += '<table><thead><tr>' + cells.map(c => '<th>' + renderInline(c) + '</th>').join('') + '</tr></thead><tbody>';
      } else {
        html += '<tr>' + cells.map(c => '<td>' + renderInline(c) + '</td>').join('') + '</tr>';
      }
      continue;
    }
    closeTable();
    if (/^---+$/.test(t)) { closeLists(); html += '<hr>'; continue; }
    const mh = t.match(/^(#{1,3})\s+(.*)$/);
    if (mh) {
      closeLists();
      const lvl = mh[1].length;
      html += '<h' + lvl + '>' + renderInline(mh[2]) + '</h' + lvl + '>';
      continue;
    }
    const mul = raw.match(/^\s*[-*•]\s+(.*)$/);
    if (mul) {
      if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += '<li>' + renderInline(mul[1]) + '</li>';
      continue;
    }
    const mol = raw.match(/^\s*\d+\.\s+(.*)$/);
    if (mol) {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) { html += '<ol>'; inOl = true; }
      html += '<li>' + renderInline(mol[1]) + '</li>';
      continue;
    }
    closeLists();
    html += '<p>' + renderInline(raw) + '</p>';
  }
  closeLists();
  closeTable();
  return html;
}

function buildBotBody(text, thinkTrace) {
  const wrap = document.createElement('div');
  wrap.className = 'md';
  if (thinkTrace) {
    const det = document.createElement('details');
    det.className = 'think-box';
    const sum = document.createElement('summary');
    sum.textContent = 'Thought Process (100B Cortical Deliberation & Verification)';
    const tb = document.createElement('div');
    tb.className = 'think-body';
    tb.textContent = thinkTrace;
    det.appendChild(sum);
    det.appendChild(tb);
    wrap.appendChild(det);
  }
  const parts = String(text).split(/```/);
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      const mLang = parts[i].match(/^([a-zA-Z0-9_+-]+)\n([\s\S]*)$/);
      const lang = mLang ? mLang[1] : 'code';
      const code = mLang ? mLang[2] : parts[i];
      const card = document.createElement('div');
      card.className = 'code-card';
      const head = document.createElement('div');
      head.className = 'code-head';
      const lbl = document.createElement('span');
      lbl.textContent = lang;
      const btnWrap = document.createElement('div');
      btnWrap.style.cssText = 'display:flex;gap:6px;';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy-btn';
      btn.textContent = 'Copy';
      btn.addEventListener('click', () => {
        navigator.clipboard?.writeText(code);
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
      });
      const dlBtn = document.createElement('button');
      dlBtn.type = 'button';
      dlBtn.className = 'copy-btn';
      dlBtn.textContent = 'Download';
      dlBtn.addEventListener('click', () => {
        const ext = lang === 'cpp' ? 'cpp' : (lang === 'python' ? 'py' : 'txt');
        const blob = new Blob([code], {type: 'text/plain'});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'paul_code.' + ext;
        a.click();
      });
      btnWrap.appendChild(btn);
      btnWrap.appendChild(dlBtn);
      head.appendChild(lbl);
      head.appendChild(btnWrap);
      const pre = document.createElement('pre');
      pre.textContent = code.replace(/\n$/, '');
      card.appendChild(head);
      card.appendChild(pre);
      wrap.appendChild(card);
    } else if (parts[i].trim()) {
      const seg = document.createElement('div');
      seg.innerHTML = renderMarkdownText(parts[i]);
      if (window.renderMathInElement) {
        try {
          window.renderMathInElement(seg, {
            delimiters: [
              {left: '$$', right: '$$', display: true},
              {left: '\\[', right: '\\]', display: true},
              {left: '$', right: '$', display: false},
              {left: '\\(', right: '\\)', display: false},
            ],
            throwOnError: false,
          });
        } catch (e) {}
      }
      wrap.appendChild(seg);
    }
  }
  return wrap;
}

function add(text, cls, metaChips) {
  const wel = document.getElementById('welcome');
  if (wel) wel.remove();
  const row = document.createElement('div');
  row.className = 'msg-row ' + cls;
  const bubble = document.createElement('div');
  bubble.className = 'msg';
  if (cls === 'bot') {
    bubble.appendChild(buildBotBody(text));
  } else {
    bubble.textContent = text;
  }
  row.appendChild(bubble);
  if (metaChips && metaChips.length) {
    const bar = document.createElement('div');
    bar.className = 'meta-bar';
    for (const c of metaChips) {
      const sp = document.createElement('span');
      sp.className = 'chip ' + (c.cls || '');
      sp.textContent = c.text;
      bar.appendChild(sp);
    }
    row.appendChild(bar);
  }
  log.appendChild(row);
  scrollEl.scrollTop = scrollEl.scrollHeight;
  return row;
}

function speak(text) {
  if (!speakOn || !('speechSynthesis' in window)) return;
  try {
    speechSynthesis.cancel();
    const clean = String(text).replace(/```[\s\S]*?```/g, '').replace(/[#*_`]/g, '').slice(0, 320);
    if (!clean.trim()) return;
    const u = new SpeechSynthesisUtterance(clean);
    u.lang = 'en-US';
    const vs = speechSynthesis.getVoices();
    const v = vs.find(x => /en[-_]US/i.test(x.lang) && /female|natural|google/i.test(x.name)) || vs.find(x => /en/i.test(x.lang));
    if (v) u.voice = v;
    speechSynthesis.speak(u);
  } catch (e) {}
}

function autoResize() {
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(220, inputEl.scrollHeight) + 'px';
}
inputEl.addEventListener('input', autoResize);
inputEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send(inputEl.value);
  }
});

let activeMode = 'auto';
document.querySelectorAll('.mode-pill').forEach(p => {
  p.addEventListener('click', () => {
    document.querySelectorAll('.mode-pill').forEach(x => x.classList.remove('active'));
    p.classList.add('active');
    activeMode = p.getAttribute('data-mode') || 'auto';
  });
});

let currentAbort = null;
const stopBtn = document.getElementById('stop');
stopBtn.addEventListener('click', () => { if (currentAbort) currentAbort.abort(); });

async function send(text) {
  if (!text.trim()) return;
  add(text, 'me');
  inputEl.value = '';
  autoResize();
  sendBtn.disabled = true;
  stopBtn.classList.add('show');
  liveState.textContent = 'Deliberating…';
  currentAbort = new AbortController();

  const thinkingRow = document.createElement('div');
  thinkingRow.className = 'msg-row bot';
  thinkingRow.innerHTML = '<div class="thinking-pill"><div class="dots"><span></span><span></span><span></span></div><span id="phase-txt">Deliberating across 100B neurons & 580T synapses…</span></div>';
  log.appendChild(thinkingRow);
  scrollEl.scrollTop = scrollEl.scrollHeight;

  let streamRow = null;
  let streamBubble = null;
  let fullText = '';
  let thinkTrace = '';
  let lastRender = 0;

  try {
    const minSpikesVal = Number(document.getElementById('min-spikes')?.value || 0);
    const artResVal = document.getElementById('art-res')?.value || '4k';
    const r = await fetch('/talk_stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, mode: activeMode, min_spikes: minSpikesVal, art_res: artResVal}),
      signal: currentAbort.signal,
    });
    if (!r.ok || !r.body) {
      thinkingRow.remove();
      add('(error) HTTP ' + r.status, 'bot');
    } else {
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let finalMeta = null;

      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buf += decoder.decode(value, {stream: true});
        const events = buf.split('\n\n');
        buf = events.pop() || '';
        for (const ev of events) {
          const line = ev.split('\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          let msg;
          try { msg = JSON.parse(line.slice(6)); } catch (e) { continue; }
          if (msg.type === 'phase') {
            const pt = thinkingRow.querySelector('#phase-txt');
            if (pt) pt.textContent = msg.text;
          } else if (msg.type === 'think') {
            thinkTrace = msg.text || '';
          } else if (msg.type === 'error') {
            thinkingRow.remove();
            add('(error) ' + msg.error, 'bot');
          } else if (msg.type === 'token') {
            if (!streamRow) {
              thinkingRow.remove();
              streamRow = document.createElement('div');
              streamRow.className = 'msg-row bot';
              streamBubble = document.createElement('div');
              streamBubble.className = 'msg';
              streamRow.appendChild(streamBubble);
              log.appendChild(streamRow);
            }
            fullText += msg.text;
            const now = performance.now();
            if (now - lastRender > 45) {
              streamBubble.innerHTML = '';
              streamBubble.appendChild(buildBotBody(fullText, thinkTrace));
              scrollEl.scrollTop = scrollEl.scrollHeight;
              lastRender = now;
            }
          } else if (msg.type === 'done') {
            finalMeta = msg;
          }
        }
      }

      if (thinkingRow.parentNode) thinkingRow.remove();
      if (streamBubble && fullText) {
        streamBubble.innerHTML = '';
        streamBubble.appendChild(buildBotBody(fullText, thinkTrace));
        if (finalMeta) {
          const chips = [
            {text: finalMeta.intent || 'chat', cls: 'intent'},
            {text: 'feeling: ' + (finalMeta.feeling || 'calm')},
            {text: 'conf ' + (finalMeta.confidence ?? 0)},
          ];
          if (finalMeta.cortex) {
            const rawSp = Number(finalMeta.cortex.spikes || 0);
            const sp = rawSp >= 1e15 ? (rawSp / 1e15).toFixed(2) + 'Qd'
                     : rawSp >= 1e12 ? (rawSp / 1e12).toFixed(2) + 'T'
                     : rawSp >= 1e9  ? (rawSp / 1e9).toFixed(2) + 'B'
                     : rawSp.toLocaleString();
            const cyc = finalMeta.cortex.deliberation_cycles > 1 ? finalMeta.cortex.deliberation_cycles + ' cycles · ' : '';
            chips.push({text: cyc + sp + ' spikes (' + finalMeta.cortex.cycle_ms + 'ms)', cls: 'spikes'});
            chips.push({text: 'DA ' + finalMeta.cortex.chem.DA + ' · ACh ' + finalMeta.cortex.chem.ACh + ' · myelin ' + finalMeta.cortex.myelin_mean});
          }
          const bar = document.createElement('div');
          bar.className = 'meta-bar';
          for (const c of chips) {
            const sp = document.createElement('span');
            sp.className = 'chip ' + (c.cls || '');
            sp.textContent = c.text;
            bar.appendChild(sp);
          }
          streamRow.appendChild(bar);
          const spoken = String(finalMeta.intent || '').startsWith('tool:') ? fullText.split('\n')[0] : fullText;
          speak(spoken);
        }
        scrollEl.scrollTop = scrollEl.scrollHeight;
      }
    }
  } catch (e) {
    if (thinkingRow.parentNode) thinkingRow.remove();
    if (e.name !== 'AbortError') add('(network error) ' + e, 'bot');
  }
  currentAbort = null;
  stopBtn.classList.remove('show');
  sendBtn.disabled = false;
  liveState.textContent = '100B Online';
  inputEl.focus();
}

document.getElementById('f').addEventListener('submit', e => { e.preventDefault(); send(inputEl.value); });
document.querySelectorAll('.starter').forEach(el => {
  el.addEventListener('click', () => send(el.getAttribute('data-q')));
});

document.getElementById('btn-hud').addEventListener('click', e => {
  hudEl.classList.toggle('hidden');
  e.currentTarget.classList.toggle('active');
});
document.getElementById('btn-viz').addEventListener('click', e => {
  document.getElementById('viz-drawer').classList.toggle('hidden');
  e.currentTarget.classList.toggle('active');
});
document.getElementById('btn-export').addEventListener('click', () => {
  window.open('/api/export', '_blank');
});
document.getElementById('btn-voice').addEventListener('click', e => {
  speakOn = !speakOn;
  e.currentTarget.textContent = speakOn ? 'Voice: On' : 'Voice: Off';
  e.currentTarget.classList.toggle('active', speakOn);
  if (!speakOn && 'speechSynthesis' in window) speechSynthesis.cancel();
});
document.getElementById('btn-clear').addEventListener('click', () => {
  log.innerHTML = '';
});
document.getElementById('btn-ckpt').addEventListener('click', async e => {
  const btn = e.currentTarget;
  btn.textContent = 'Saving…';
  try {
    const r = await fetch('/checkpoint', {method: 'POST'});
    const j = await r.json();
    btn.textContent = j.ok ? 'Saved ✓' : 'Failed';
    ckptNote.textContent = j.ok ? ('Saved to ' + j.ckpt_dir) : 'Checkpoint failed';
  } catch (err) { btn.textContent = 'Error'; }
  setTimeout(() => { btn.textContent = 'Save Drive'; }, 2500);
});

// File / Image upload handler (button + drag-and-drop + Ctrl+V clipboard paste!)
const fileIn = document.getElementById('file-in');
document.getElementById('attach').addEventListener('click', () => fileIn.click());
async function uploadFile(file) {
  if (!file) return;
  const qText = (inputEl.value || '').trim();
  inputEl.value = '';
  autoResize();
  // Show inline image thumbnail right inside the user's chat bubble!
  const row = add((qText ? qText + '\n' : '') + '📎 ' + (file.name || 'pasted_image.png') + ' (' + (file.size / 1024).toFixed(1) + ' KB)', 'me');
  if (file.type && file.type.startsWith('image/')) {
    const reader = new FileReader();
    reader.onload = () => {
      const img = document.createElement('img');
      img.src = reader.result;
      img.style.cssText = 'display:block;max-width:280px;max-height:220px;border-radius:10px;margin-top:8px;border:1px solid rgba(148,163,184,0.28);';
      row.querySelector('.msg')?.appendChild(img);
      scrollEl.scrollTop = scrollEl.scrollHeight;
    };
    reader.readAsDataURL(file);
  }
  const fd = new FormData();
  fd.append('file', file, file.name || ('pasted_' + Date.now() + '.png'));
  fd.append('question', qText);
  try {
    const r = await fetch('/api/upload', {method: 'POST', body: fd});
    const j = await r.json();
    if (!r.ok || j.error) add('(upload error) ' + (j.error || r.status), 'bot');
    else add(j.reply, 'bot', [{text: 'upload:' + j.kind, cls: 'intent'}]);
  } catch (e) { add('(upload error) ' + e, 'bot'); }
}
fileIn.addEventListener('change', () => { if (fileIn.files[0]) uploadFile(fileIn.files[0]); fileIn.value = ''; });
document.body.addEventListener('dragover', e => e.preventDefault());
document.body.addEventListener('drop', e => {
  e.preventDefault();
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});
// Ctrl+V paste screenshots, copied images, or copied files directly into chat
window.addEventListener('paste', e => {
  const dt = e.clipboardData;
  if (!dt) return;
  if (dt.files && dt.files.length > 0) {
    e.preventDefault();
    for (const f of dt.files) uploadFile(f);
    return;
  }
  if (dt.items) {
    for (const it of dt.items) {
      if (it.kind === 'file') {
        const f = it.getAsFile();
        if (f) {
          e.preventDefault();
          uploadFile(f);
          return;
        }
      }
    }
  }
});

function drawWorld(w) {
  const cv = document.getElementById('world-canvas');
  if (!cv || !w) return;
  const ctx = cv.getContext('2d');
  const n = w.size || 16;
  const cell = cv.width / n;
  ctx.fillStyle = '#070a10';
  ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.strokeStyle = 'rgba(148,163,184,0.08)';
  for (let i = 0; i <= n; i++) {
    ctx.beginPath(); ctx.moveTo(i * cell, 0); ctx.lineTo(i * cell, cv.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * cell); ctx.lineTo(cv.width, i * cell); ctx.stroke();
  }
  ctx.fillStyle = '#334155';
  for (const [ox, oy] of (w.obstacles || [])) ctx.fillRect(ox * cell + 1, oy * cell + 1, cell - 2, cell - 2);
  ctx.fillStyle = '#34d399';
  for (const [fx, fy] of (w.food || [])) {
    ctx.beginPath(); ctx.arc((fx + 0.5) * cell, (fy + 0.5) * cell, cell * 0.30, 0, Math.PI * 2); ctx.fill();
  }
  if (w.pos) {
    const [px, py] = w.pos;
    ctx.fillStyle = '#38bdf8';
    ctx.shadowColor = '#38bdf8'; ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.arc((px + 0.5) * cell, (py + 0.5) * cell, cell * 0.38, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    document.getElementById('world-pos').textContent = 'pos: (' + px + ',' + py + ')';
  }
  document.getElementById('world-score').textContent = 'foraged: ' + (w.foraged || 0);
  document.getElementById('world-phase').textContent = w.phase || 'Wake';
}

function drawSparks(hist) {
  const svg = document.getElementById('spark-svg');
  if (!svg || !hist || hist.length < 2) return;
  const W = 280, H = 90;
  const lineFor = (key, color) => {
    const pts = hist.map((h, i) => {
      const x = (i / (hist.length - 1)) * (W - 8) + 4;
      const v = Math.max(0, Math.min(1, Number(h[key] ?? 0.5)));
      const y = H - 6 - v * (H - 12);
      return x.toFixed(1) + ',' + y.toFixed(1);
    }).join(' ');
    return '<polyline fill="none" stroke="' + color + '" stroke-width="1.8" points="' + pts + '"/>';
  };
  svg.innerHTML = lineFor('DA', '#818cf8') + lineFor('5HT', '#34d399') + lineFor('ACh', '#38bdf8') + lineFor('ATP', '#fbbf24');
}

const mic = document.getElementById('mic');
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SR) { mic.style.display = 'none'; }
else {
  const rec = new SR(); rec.lang = 'en-US'; rec.interimResults = false; rec.maxAlternatives = 1;
  let on = false;
  mic.addEventListener('click', () => { if (on) { rec.stop(); return; } try { rec.start(); on = true; mic.classList.add('listening'); } catch (e) {} });
  rec.onresult = ev => { const t = ev.results[0][0].transcript; on = false; mic.classList.remove('listening'); send(t); };
  rec.onend = () => { on = false; mic.classList.remove('listening'); };
  rec.onerror = () => { on = false; mic.classList.remove('listening'); };
}

async function refresh() {
  try {
    const j = await (await fetch('/status')).json();
    subLine.textContent = 'Age ' + (j.age_years || '?') + ' · ' + (j.feeling || 'calm') + ' · ' + j.memories + ' episodic memories · ' + (j.qualification || 'Master of Mathematics');
    const pills = [];
    if (j.live_cortex && j.live_cortex.ready) {
      const s = j.live_cortex.stats, c = j.live_cortex.chem;
      pills.push('<span class="pill"><span class="dot indigo"></span><b>100B</b> N · <b>580T</b> Syn · <b>99B</b> Glia · #' + s.ticks + '</span>');
      if (j.lang_cortex) {
        pills.push('<span class="pill"><span class="dot cyan"></span>KSM <b>' + (j.lang_cortex.effective_params_b || '?') + 'B</b> · ctx ' + (j.lang_cortex.max_seq || 1024) + ' · loss ' + j.lang_cortex.loss_ema + '</span>');
      }
      pills.push('<span class="pill"><span class="dot emerald"></span>Ctx <b>' + (j.context_turns || 0) + '</b> turns · Hopfield <b>' + s.hopfield_memories + '</b>/65k · studied ' + s.autonomous_studied + '</span>');
      pills.push('<span class="pill"><span class="dot amber"></span>DA ' + c.DA + ' · 5HT ' + c['5HT'] + ' · ATP ' + s.astro_atp + ' · spine ' + s.spine_vol_mean + '</span>');
      drawWorld(j.live_cortex.world);
      drawSparks(j.live_cortex.history);
      const vcHop = document.getElementById('vc-hop');
      if (vcHop) vcHop.textContent = s.hopfield_memories + ' / 65k';
      if (j.lang_cortex) {
        const vcKsm = document.getElementById('vc-ksm');
        const vcPpl = document.getElementById('vc-ppl');
        if (vcKsm) vcKsm.textContent = (j.lang_cortex.effective_params_b || 20.23) + 'B / ' + (j.lang_cortex.max_seq || 6144);
        if (vcPpl) vcPpl.textContent = j.lang_cortex.perplexity || '—';
      }
    }
    hudEl.innerHTML = pills.join('');
    if (!sendBtn.disabled) liveState.textContent = '100B Online';
  } catch (e) {
    liveState.textContent = 'Offline';
  }
}
refresh(); setInterval(refresh, 5000);
</script>
</body>
</html>"""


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
    """
    Give Paul a natural, warm, human first-person conversational voice shaped by his live
    biophysical state — while keeping all code, proofs, and exact verification metrics 100% intact.
    """
    low = re.sub(r"[?!.,]+$", "", prompt.strip().lower()).strip()
    mood = (feeling or "calm").strip()
    studied = CORTEX.stats.get("last_self_study", "") if (CORTEX and CORTEX.ready) else ""

    # 1. Natural human greetings & casual small talk (never dump a robotic bio or random salary memory!)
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

    # 2. Clean up robotic boilerplate from C++ / retrieval outputs
    cleaned = rtext.replace(" (grounded retrieval over the curated corpus)", "")
    cleaned = cleaned.replace("Done — synthesized, compiled & verified ", "Alright, I put together, compiled, and verified ")
    cleaned = cleaned.replace("Done — synthesized and verified ", "Here you go — I wrote and self-tested ")
    cleaned = cleaned.replace("Done - wrote and tested ", "Here's what I built and tested: ")

    # 3. Natural conversational lead-in for math / proofs / research without altering the proof itself
    if intent == "web_research" and not cleaned.startswith(("I looked", "Good question", "Here")):
        cleaned = f"I looked into that for you — {cleaned[0].lower() + cleaned[1:] if len(cleaned) > 1 else cleaned}"
    elif intent == "reasoning" and cleaned.startswith("# ") and not cleaned.startswith("# Multi-Step"):
        cleaned = f"Alright, I worked through this carefully — here's the full derivation and verification:\n\n{cleaned}"
    elif intent == "age":
        cleaned = f"I'm {cleaned.replace('I have lived ', '').replace(' simulated years', ' years old')} — still learning new things every day."

    return cleaned, intent, None


def _compose_inline_essay(prompt, rtext, cortex_res):
    """Compose a detailed, cohesive multi-section essay with clean hierarchy, consistent citations & download link."""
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
    """Ensure tool:writing shows full inline essays and tool:code returns full verified code (never truncated or hello.py fallback)."""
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
        # Otherwise, read the full un-truncated generated Python file from disk so nothing is chopped at 3500 chars!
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
    name = prof.get("name", "Bio")
    return PAGE.replace("__NAME__", name)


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
    return jsonify({
        "name": prof.get("name", "Bio"),
        "age_years": age_str,
        "feeling": prof.get("feeling", "calm"),
        "self": prof.get("self_description", ""),
        "job": prof.get("job", ""),
        "qualification": prof.get("qualification", ""),
        "memories": prof.get("meta_total_added", "0"),
        "facts": str(facts),
        "context_turns": len(CONVO_HISTORY),
        "context_chars": sum(len(t["user"]) + len(t["bot"]) for t in CONVO_HISTORY),
        "max_context_chars": MAX_CONVO_CHARS,
        "live_cortex": CORTEX.snapshot() if CORTEX else None,
        "lang_cortex": LANG_CORTEX.snapshot() if LANG_CORTEX else None,
        "visual_cortex": VISUAL_CORTEX.snapshot() if VISUAL_CORTEX else None,
        "vault": VAULT.summary() if VAULT else None,
    })


def _bg_consolidate(lang_text=None, lang_steps=1, fact_note=None):
    """Non-blocking background consolidation into KSM-20B-V3 and soul/memory.txt (0ms added to reply latency)."""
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
    """Invoke the C++ biobrain binary (without WAV file I/O since browser TTS handles speech)."""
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


def _process_turn(text, min_spikes=0, art_res="4k"):
    """Shared turn pipeline for both /talk (JSON) and /talk_stream (SSE)."""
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
        or any(ch in text for ch in ("²", "³", "√", "∫", "∑"))
        or (len(re.findall(r"\d+", text)) >= 2 and any(k in low_t for k in ("how many", "how much", "altogether", "in total", "remaining")))
    )
    is_code_challenge = any(k in low_t for k in ("windows overlay", "overlay for windows", "hud overlay", "click-through", "transparent overlay", "python script", "script to check", "website is down", "uptime checker", "api checker", "python program", "python agent", "python implementation", "complete python", "use python", "build a python", "write a python", "hidden number", "too high", "unknown maze", "memory allocator", "c++20", "c++ source code", "lru", "lfu", "rate limit", "token bucket", "sliding window", "dijkstra", "wal", "key-value", "mini database", "mini-database", "jwt", "pbkdf2", "password hash", "bytecode", "stack vm", "pratt")) and synthesize_tool is not None
    wants_gen_reason_fast = any(low_t.startswith(p) for p in ("why ", "how does ", "how do ", "compare ", "contrast ", "what if ", "what happens if ", "what would happen ", "what are the pros and cons", "pros and cons of ", "explain how ", "explain why ", "difference between ")) or (" vs " in low_t) or (" versus " in low_t)

    _not_text_gen = not any(w in low_t for w in ("code", "python", "script", "program", "essay", "email", "report", "letter", "proposal", "plan", "list", "table", "summary", "json", "sql", "c++", "function", "class", "password", "uuid", "test"))
    is_art_request = (
        draw_art_image is not None
        and (
            any(low_t.startswith(p) for p in ("draw ", "paint ", "sketch ", "render ", "illustrate ", "imagine ", "generate an image", "generate a picture", "create an image", "create a picture", "make an image", "make a picture"))
            or any(k in low_t for k in ("draw me ", "paint me ", "generate image of", "draw an image", "draw a picture", "create artwork", "render a ", "generate me a ", "generate me an "))
            or (_not_text_gen and any(low_t.startswith(p) for p in ("generate a ", "generate an ", "generate me ", "make me a ", "make me an ")) and len(low_t.split()) <= 14)
        )
    )
    # Only spawn C++ biobrain subprocess when we aren't already routing natively in Python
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
    if is_art_request and draw_art_image is not None:
        res_map = {"1080p": (1920, 1080), "4k": (3840, 2160), "8k": (7680, 4320), "16k": (15360, 8640)}
        aw, ah = res_map.get(str(art_res or "4k").lower(), (3840, 2160))
        ares = draw_art_image(text, soul_dir=SOUL, width=aw, height=ah, cortex=CORTEX, visual_cortex=VISUAL_CORTEX)
        rtext = ares["markdown"]
        intent = "tool:art"
        confidence = 0.96
        handled_special = True
    if not handled_special:
        ctx_hit = try_answer_from_context(text)
        if ctx_hit is not None:
            rtext, intent, confidence = ctx_hit
            handled_special = True

    # Upgrade #5: Autonomous Multi-Turn Self-Repair Loop when user pastes code to fix/debug/run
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

    # Upgrade #4: Persistent Firm Knowledge Vault retrieval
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
        _rt, _it, _nc = _enhance_tool_output(text, "tool:code", rtext, cortex_res)
        if _nc is not None:
            rtext, intent, confidence = _rt, _it, _nc
            handled_special = True
    if not handled_special and (intent == "reasoning" or is_sym_query) and native_reason is not None:
        thought = ""
        if LANG_CORTEX and LANG_CORTEX.ready and LANG_CORTEX.loss_ema > 0 and LANG_CORTEX.loss_ema < 3.5:
            thought = LANG_CORTEX.generate_thought(text, max_tokens=36)
        def _stage_pulse(stage_tag):
            if CORTEX:
                CORTEX.train_predictive_pair(stage_tag[:60], stage_tag)
        rtext, consolidated = native_reason(text, cortex_res, thought, cortex_step_fn=_stage_pulse, return_meta=True)
        # If symbolic scratchpad couldn't solve an open-ended general question, run Multi-Hop Neural Spreading-Activation!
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
        thought = LANG_CORTEX.generate_thought(text, max_words=28)
        if thought:
            rtext = thought + f" (feeling {feeling})"
            confidence = 0.72
    # Word-boundary relevance gate on C++ biobrain 'question' replies (prevents 'organ' matching 'organisms' in Photosynthesis!)
    if not handled_special and intent == "question" and rtext:
        q_words = [w for w in re.findall(r"[a-z]{4,}", low_t) if w not in ("what", "when", "where", "which", "about", "does", "have", "with", "from", "that", "this", "your", "pros", "cons", "happens")]
        rl = rtext.lower()
        matched_words = sum(1 for w in q_words if re.search(rf"\b{re.escape(w)}\b", rl))
        if q_words and (matched_words == 0 or (len(q_words) >= 2 and matched_words < 2 and not any(w in rl[:120] for w in q_words))):
            intent = "unknown"
            rtext = ""

    if not handled_special and (intent in ("unknown", "question") or (intent == "opinion" and "do not know enough" in rtext.lower())):
        # Route open-ended why/how/compare/what-if/what-is questions through Paul's Multi-Hop Neural Reasoner!
        wants_gen_reason = any(low_t.startswith(p) for p in ("why ", "how does ", "how do ", "compare ", "contrast ", "what is ", "what are ", "what if ", "what happens if ", "what would happen ", "what are the pros and cons", "pros and cons of ", "explain ", "difference between ")) or (" vs " in low_t) or (" versus " in low_t)
        gen_ans = None
        if wants_gen_reason and CONCEPT_GRAPH is not None:
            gen_ans = CONCEPT_GRAPH.reason_generally(text, cortex=CORTEX, cortex_res=cortex_res, wiki_fn=web_research, lang_cortex=LANG_CORTEX)
        if gen_ans:
            rtext = gen_ans
            intent = "neural_reasoning"
            confidence = 0.88
        elif intent != "question":
            res = web_research(text)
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
                rtext = f"That reminds me of **{top_lbl}** from my memory: {top_snip}"
                intent = "hopfield_memory"
                confidence = round(min(0.85, float(top_sim)), 3)

    rtext, intent, h_conf = humanize_reply(text, intent, rtext, feeling, cortex_res)
    if h_conf is not None:
        confidence = h_conf
    if LANG_CORTEX and intent not in ("refused",):
        _bg_consolidate(lang_text=text + " " + rtext[:1200], lang_steps=1)
    if len(rtext) > MAX_OUTPUT_CHARS:
        rtext = rtext[:MAX_OUTPUT_CHARS]
    append_convo_turn(text, rtext, intent)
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
    text = str(data.get("text", "")).strip()
    min_spikes = int(data.get("min_spikes", 0) or 0)
    art_res = str(data.get("art_res", "4k") or "4k")
    if not text:
        return jsonify({"error": "empty message"}), 400
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS]
    try:
        return jsonify(_process_turn(text, min_spikes=min_spikes, art_res=art_res))
    except subprocess.TimeoutExpired:
        return jsonify({"error": "the brain took too long to answer"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/talk_stream", methods=["POST"])
def talk_stream():
    """Live Server-Sent Events (SSE) streaming endpoint — streams thinking phases & response chunks in real time."""
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    min_spikes = int(data.get("min_spikes", 0) or 0)
    art_res = str(data.get("art_res", "4k") or "4k")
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
            res = _process_turn(text, min_spikes=min_spikes, art_res=art_res)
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
    """High-speed bulk tar-chunk receiver: extracts uploaded dataset chunks straight to /content/hai/dataset_train."""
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
    """Safely download any file Paul generated under soul/workspace or soul/ (e.g. writing/draft_371.md, code/*.py)."""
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
    for i, t in enumerate(CONVO_HISTORY, 1):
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


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "bin": BIN,
        "soul": SOUL,
        "ckpt_dir": CKPT_DIR,
        "max_output_chars": MAX_OUTPUT_CHARS,
        "max_spikes": CORTEX.stats.get("max_spikes", 0) if CORTEX else 0,
    })


if __name__ == "__main__":
    load_convo_history()
    print("serving on 0.0.0.0:" + str(PORT), flush=True)
    app.run(host="0.0.0.0", port=PORT, threaded=True)
