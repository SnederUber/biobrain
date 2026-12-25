#!/usr/bin/env python3
"""
self_repair_agent.py — Autonomous Multi-Turn Prefrontal Self-Repair Loop (#5) & Persistent Firm Knowledge Vault (#4).

Pure native BioBrain module:
1. AutonomousRepairLoop: Plan -> Execute in Sandbox -> Parse Compiler/Traceback Error -> Auto-Patch -> Re-Verify (up to 4 turns),
   delivering real dopamine (+DA/-DA) to HINGF and consolidating verified fixes into Hopfield CA3 & KSM-20B-V3.
2. FirmKnowledgeVault: Persistent company document vault (Google Drive + local fallback) supporting .txt, .md, .csv,
   .json, .py, .cpp, and .pdf — chunking, indexing, and answering queries over the user's private firm docs.
"""

import ast
import json
import os
import re
import subprocess
import tempfile
import time


COMMON_STDLIB_IMPORTS = {
    "math": "import math",
    "json": "import json",
    "os": "import os",
    "sys": "import sys",
    "re": "import re",
    "time": "import time",
    "random": "import random",
    "collections": "import collections",
    "itertools": "import itertools",
    "functools": "import functools",
    "heapq": "import heapq",
    "bisect": "import bisect",
    "statistics": "import statistics",
    "datetime": "import datetime",
    "pathlib": "import pathlib",
    "csv": "import csv",
    "hashlib": "import hashlib",
    "urllib": "import urllib.request",
    "threading": "import threading",
    "defaultdict": "from collections import defaultdict",
    "Counter": "from collections import Counter",
    "deque": "from collections import deque",
    "Path": "from pathlib import Path",
}

CPP_HEADER_MAP = {
    "cout": "#include <iostream>",
    "cerr": "#include <iostream>",
    "endl": "#include <iostream>",
    "vector": "#include <vector>",
    "string": "#include <string>",
    "map": "#include <map>",
    "unordered_map": "#include <unordered_map>",
    "set": "#include <set>",
    "algorithm": "#include <algorithm>",
    "sort": "#include <algorithm>",
    "max": "#include <algorithm>",
    "min": "#include <algorithm>",
    "sqrt": "#include <cmath>",
    "pow": "#include <cmath>",
    "cstdint": "#include <cstdint>",
    "uint64_t": "#include <cstdint>",
    "size_t": "#include <cstddef>",
    "unique_ptr": "#include <memory>",
    "shared_ptr": "#include <memory>",
    "numeric": "#include <numeric>",
    "accumulate": "#include <numeric>",
    "assert": "#include <cassert>",
}


def _run_python_sandbox(code, timeout=8):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="biobrain_rep_") as td:
        fp = os.path.join(td, "script.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            r = subprocess.run(["python3", fp], capture_output=True, text=True, timeout=timeout, cwd=td)
            return {
                "ok": r.returncode == 0,
                "rc": r.returncode,
                "stdout": (r.stdout or "").strip()[:3000],
                "stderr": (r.stderr or "").strip()[:3000],
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "rc": -1, "stdout": "", "stderr": "TimeoutError: execution exceeded limit", "ms": timeout * 1000.0}


def _run_cpp_sandbox(code, timeout=12):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="biobrain_cpp_") as td:
        src = os.path.join(td, "main.cpp")
        exe = os.path.join(td, "main_bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            c = subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", src, "-o", exe], capture_output=True, text=True, timeout=timeout, cwd=td)
            if c.returncode != 0:
                return {"ok": False, "rc": c.returncode, "stage": "compile", "stdout": "", "stderr": (c.stderr or "").strip()[:3000], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            r = subprocess.run([exe], capture_output=True, text=True, timeout=timeout, cwd=td)
            return {"ok": r.returncode == 0, "rc": r.returncode, "stage": "run", "stdout": (r.stdout or "").strip()[:3000], "stderr": (r.stderr or "").strip()[:3000], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except subprocess.TimeoutExpired:
            return {"ok": False, "rc": -1, "stage": "timeout", "stdout": "", "stderr": "TimeoutError", "ms": timeout * 1000.0}


def _patch_python_code(code, stderr):
    """Apply deterministic AST & traceback-guided repairs to broken Python code."""
    patched = code
    notes = []

    # 1. Missing stdlib import: NameError: name 'X' is not defined
    m_name = re.search(r"NameError:\s*name\s+'([A-Za-z_][A-Za-z0-9_]*)'\s+is not defined", stderr)
    if m_name:
        sym = m_name.group(1)
        if sym in COMMON_STDLIB_IMPORTS:
            imp = COMMON_STDLIB_IMPORTS[sym]
            if imp not in patched:
                patched = imp + "\n" + patched
                notes.append(f"Added missing `{imp}`")
                return patched, notes

    # 2. Missing colon on def/if/for/while/class/else/elif/try/except
    all_lines = re.findall(r"line\s+(\d+)", stderr)
    last_ln = int(all_lines[-1]) if all_lines else 0
    if "SyntaxError" in stderr and last_ln:
        ln_no = last_ln
        lines = patched.splitlines()
        if 1 <= ln_no <= len(lines):
            raw = lines[ln_no - 1]
            stripped = raw.rstrip()
            if re.match(r"^\s*(def|class|if|elif|else|for|while|try|except|finally|with)\b", stripped) and not stripped.endswith(":"):
                lines[ln_no - 1] = stripped + ":"
                notes.append(f"Added missing `:` on line {ln_no}")
                return "\n".join(lines) + "\n", notes
            # Unclosed parenthesis on line
            if stripped.count("(") > stripped.count(")"):
                lines[ln_no - 1] = stripped + ")" * (stripped.count("(") - stripped.count(")"))
                notes.append(f"Closed unbalanced `(` on line {ln_no}")
                return "\n".join(lines) + "\n", notes

    # 3. Python 2 print statement -> print(...)
    if "Missing parentheses in call to 'print'" in stderr:
        patched = re.sub(r"(?m)^(\s*)print\s+(.+)$", r"\1print(\2)", patched)
        notes.append("Converted Python 2 `print` to `print(...)`")
        return patched, notes

    # 4. ZeroDivisionError guard on innermost offending line (supports variables AND calls like len(xs))
    if "ZeroDivisionError" in stderr and last_ln:
        ln_no = last_ln
        lines = patched.splitlines()
        if 1 <= ln_no <= len(lines):
            orig = lines[ln_no - 1]
            m_div = re.search(r"/\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)", orig)
            if m_div:
                denom = m_div.group(1)
                lines[ln_no - 1] = re.sub(rf"/\s*{re.escape(denom)}", f"/ (({denom}) or 1)", orig, count=1)
                notes.append(f"Guarded division by zero on `{denom}` (line {ln_no})")
                return "\n".join(lines) + "\n", notes

    # 5. IndentationError normalization (tabs -> 4 spaces)
    if "IndentationError" in stderr or "TabError" in stderr:
        if "\t" in patched:
            patched = patched.replace("\t", "    ")
            notes.append("Normalized tab indentation to 4 spaces")
            return patched, notes

    return patched, notes


def _patch_cpp_code(code, stderr):
    """Apply deterministic compiler-guided repairs to C++20 code."""
    patched = code
    notes = []
    # 1. Missing standard headers
    for sym, hdr in CPP_HEADER_MAP.items():
        if (f"'{sym}'" in stderr or f"std::{sym}" in stderr) and hdr not in patched:
            patched = hdr + "\n" + patched
            notes.append(f"Added missing `{hdr}`")
    if notes:
        return patched, notes

    # 2. Missing semicolon before '}' or next token
    m_semi = re.search(r"main\.cpp:(\d+):\d+:\s*error:\s*expected\s*';'", stderr)
    if m_semi:
        ln_no = int(m_semi.group(1))
        lines = patched.splitlines()
        target_idx = max(0, min(len(lines) - 1, ln_no - 2 if lines[ln_no - 1].strip().startswith("}") else ln_no - 1))
        if not lines[target_idx].rstrip().endswith(";"):
            lines[target_idx] = lines[target_idx].rstrip() + ";"
            notes.append(f"Added missing `;` on line {target_idx + 1}")
            return "\n".join(lines) + "\n", notes

    return patched, notes


def run_autonomous_repair(code, lang="python", max_turns=4, cortex=None, lang_cortex=None):
    """
    Upgrade #5: Multi-Turn Prefrontal Self-Repair Loop:
    Plan -> Execute in Sandbox -> Read Error -> Patch -> Re-Verify (up to max_turns).
    """
    cur = code.strip() + "\n"
    trace = []
    is_cpp = lang.lower() in ("cpp", "c++", "c++20")
    runner = _run_cpp_sandbox if is_cpp else _run_python_sandbox
    patcher = _patch_cpp_code if is_cpp else _patch_python_code

    last_res = None
    for turn in range(1, max_turns + 1):
        res = runner(cur)
        last_res = res
        if res["ok"]:
            trace.append(f"Turn {turn}: Executed in {res['ms']} ms — **PASSED** (rc=0).")
            if cortex:
                cortex.apply_outcome_reward("self_repair", True, f"{lang} turn={turn}")
                cortex.train_predictive_pair(f"verified_{lang}_repair", cur[:600])
            if lang_cortex:
                lang_cortex.ingest_vault_text(f"verified_{lang}", cur[:2000])
            return {
                "ok": True,
                "turns": turn,
                "code": cur,
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "trace": trace,
            }
        err_head = (res["stderr"].splitlines()[-1] if res["stderr"] else f"rc={res['rc']}")[:180]
        new_code, notes = patcher(cur, res["stderr"])
        if not notes or new_code == cur:
            trace.append(f"Turn {turn}: Failed (`{err_head}`). No further safe automatic patch found.")
            break
        trace.append(f"Turn {turn}: Caught `{err_head}` → Applied repair: {', '.join(notes)}.")
        cur = new_code

    if cortex:
        cortex.apply_outcome_reward("self_repair", False, f"{lang} failed")
    return {
        "ok": False,
        "turns": len(trace),
        "code": cur,
        "stdout": last_res["stdout"] if last_res else "",
        "stderr": last_res["stderr"] if last_res else "",
        "trace": trace,
    }


def extract_code_block_from_prompt(text):
    """Detect if the user pasted code (fenced or unfenced) asking Paul to fix/debug/repair/run it."""
    m = re.search(r"```(python|py|cpp|c\+\+)?\s*\n([\s\S]+?)```", text, re.I)
    if m:
        lang = (m.group(1) or "python").lower()
        return ("cpp" if "c" in lang else "python"), m.group(2).strip()
    return None, None


class FirmKnowledgeVault:
    """
    Upgrade #4: Persistent Firm Knowledge Vault (stored on Google Drive or local fallback).
    Ingests uploaded PDFs, Markdown, CSVs, JSON, TXT, and code into chunked long-term memory,
    syncing directly with Hopfield CA3, CorticalConceptGraph, and KSM-20B-V3.
    """

    def __init__(self, vault_dir):
        self.vault_dir = vault_dir
        os.makedirs(self.vault_dir, exist_ok=True)
        self.index_path = os.path.join(self.vault_dir, "vault_index.json")
        self.docs = self._load_index()

    def _load_index(self):
        if os.path.isfile(self.index_path):
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_index(self):
        tmp = self.index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.index_path)

    def _extract_pdf_text(self, raw_bytes):
        try:
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            return "\n".join((p.extract_text() or "") for p in reader.pages[:60]).strip()
        except Exception:
            pass
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tf.write(raw_bytes)
                tmp_pdf = tf.name
            r = subprocess.run(["pdftotext", tmp_pdf, "-"], capture_output=True, text=True, timeout=10)
            os.unlink(tmp_pdf)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass
        return ""

    def ingest_file(self, filename, raw_bytes, cortex=None, lang_cortex=None, concept_graph=None):
        safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", os.path.basename(filename))
        ext = os.path.splitext(safe)[1].lower()
        if ext == ".pdf":
            text = self._extract_pdf_text(raw_bytes)
        else:
            text = raw_bytes.decode("utf-8", "replace")
        text = text.strip()
        if not text:
            return {"ok": False, "reason": "No readable text extracted", "chunks": 0}

        # Persist raw extracted text in the Drive Vault directory
        out_txt = os.path.join(self.vault_dir, safe + ".txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(text[:200000])

        # Split into overlapping semantic chunks (900 chars)
        chunks = []
        for i in range(0, min(len(text), 120000), 800):
            ch = text[i : i + 950].strip()
            if len(ch) >= 30:
                chunks.append(ch)

        self.docs[safe] = {
            "filename": safe,
            "chars": len(text),
            "chunks": len(chunks),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "preview": text[:280],
        }
        self._save_index()

        # Sync into all 3 brain layers (Hopfield CA3 + CorticalConceptGraph + KSM-20B-V3)
        for idx, ch in enumerate(chunks[:32]):
            lbl = f"Vault:{safe}#{idx + 1}"
            if cortex:
                cortex.train_predictive_pair(lbl, ch)
            if concept_graph:
                concept_graph.ingest(lbl, ch, "")
        if lang_cortex:
            lang_cortex.ingest_vault_text(safe, text)

        return {"ok": True, "filename": safe, "chars": len(text), "chunks": len(chunks)}

    def bootstrap_into_brain(self, cortex=None, lang_cortex=None, concept_graph=None):
        """Reload all persisted Drive Vault documents into Paul's brain on startup."""
        loaded = 0
        for safe in list(self.docs.keys()):
            fp = os.path.join(self.vault_dir, safe + ".txt")
            if not os.path.isfile(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                for idx, i in enumerate(range(0, min(len(text), 48000), 800)):
                    ch = text[i : i + 950].strip()
                    if len(ch) >= 30:
                        lbl = f"Vault:{safe}#{idx + 1}"
                        if cortex:
                            cortex.hopfield_store(lbl, ch)
                        if concept_graph:
                            concept_graph.ingest(lbl, ch, "")
                if lang_cortex:
                    lang_cortex.ingest_vault_text(safe, text)
                loaded += 1
            except Exception:
                pass
        return loaded

    def query(self, question, top_k=3):
        """Search all persisted Vault documents for relevant passages."""
        if not self.docs:
            return []
        q_toks = set(re.findall(r"[a-zA-Z0-9]{3,}", question.lower())) - {"the", "and", "for", "that", "this", "what", "from", "with", "about", "our", "your", "vault", "document", "file"}
        if not q_toks:
            return []
        hits = []
        for safe in self.docs:
            fp = os.path.join(self.vault_dir, safe + ".txt")
            if not os.path.isfile(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                for idx, i in enumerate(range(0, min(len(text), 100000), 800)):
                    ch = text[i : i + 950].strip()
                    ch_low = ch.lower()
                    score = sum(1 for tk in q_toks if tk in ch_low)
                    if score >= 2 or (len(q_toks) <= 2 and score >= 1):
                        hits.append((score / max(1, len(q_toks)), safe, idx + 1, ch))
            except Exception:
                pass
        hits.sort(key=lambda x: -x[0])
        return hits[:top_k]

    def summary(self):
        return {
            "vault_dir": self.vault_dir,
            "doc_count": len(self.docs),
            "docs": list(self.docs.values()),
        }
