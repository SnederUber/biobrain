#!/usr/bin/env python3
"""
self_repair_agent.py — Autonomous Multi-Turn Prefrontal Self-Repair Loop (#5) & Persistent Firm Knowledge Vault (#4).

Pure native BioBrain module:
1. AutonomousRepairLoop: Plan -> Execute in Sandbox -> Parse Compiler/Traceback Error -> Auto-Patch -> Re-Verify (up to 4 turns),
   delivering real dopamine (+DA/-DA) to HINGF and consolidating verified fixes into Hopfield CA3 & KSM-20B-V3.
2. FirmKnowledgeVault: Persistent company document vault (Google Drive + local fallback) supporting .txt, .md, .csv,
   .json, .py, .cpp, and .pdf — chunking, BM25 + bigram/phrase hybrid indexing, document deletion, and brain syncing.
"""

import ast
import collections
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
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
    "copy": "import copy",
    "enum": "import enum",
    "base64": "import base64",
    "hmac": "import hmac",
    "secrets": "import secrets",
    "struct": "import struct",
    "string": "import string",
    "sqlite3": "import sqlite3",
    "operator": "import operator",
    "defaultdict": "from collections import defaultdict",
    "Counter": "from collections import Counter",
    "deque": "from collections import deque",
    "namedtuple": "from collections import namedtuple",
    "Path": "from pathlib import Path",
    "dataclass": "from dataclasses import dataclass",
    "field": "from dataclasses import field",
    "lru_cache": "from functools import lru_cache",
    "reduce": "from functools import reduce",
    "Decimal": "from decimal import Decimal",
    "Fraction": "from fractions import Fraction",
    "Optional": "from typing import Optional",
    "List": "from typing import List",
    "Dict": "from typing import Dict",
    "Tuple": "from typing import Tuple",
    "Set": "from typing import Set",
    "Any": "from typing import Any",
    "Union": "from typing import Union",
    "Callable": "from typing import Callable",
}

CPP_HEADER_MAP = {
    "cout": "#include <iostream>",
    "cerr": "#include <iostream>",
    "cin": "#include <iostream>",
    "endl": "#include <iostream>",
    "vector": "#include <vector>",
    "array": "#include <array>",
    "string": "#include <string>",
    "string_view": "#include <string_view>",
    "map": "#include <map>",
    "unordered_map": "#include <unordered_map>",
    "set": "#include <set>",
    "unordered_set": "#include <unordered_set>",
    "queue": "#include <queue>",
    "priority_queue": "#include <queue>",
    "stack": "#include <stack>",
    "deque": "#include <deque>",
    "pair": "#include <utility>",
    "move": "#include <utility>",
    "tuple": "#include <tuple>",
    "optional": "#include <optional>",
    "algorithm": "#include <algorithm>",
    "sort": "#include <algorithm>",
    "max": "#include <algorithm>",
    "min": "#include <algorithm>",
    "find": "#include <algorithm>",
    "reverse": "#include <algorithm>",
    "sqrt": "#include <cmath>",
    "pow": "#include <cmath>",
    "abs": "#include <cmath>",
    "cstdint": "#include <cstdint>",
    "uint64_t": "#include <cstdint>",
    "int64_t": "#include <cstdint>",
    "uint32_t": "#include <cstdint>",
    "size_t": "#include <cstddef>",
    "unique_ptr": "#include <memory>",
    "shared_ptr": "#include <memory>",
    "make_unique": "#include <memory>",
    "make_shared": "#include <memory>",
    "numeric": "#include <numeric>",
    "accumulate": "#include <numeric>",
    "gcd": "#include <numeric>",
    "assert": "#include <cassert>",
    "stringstream": "#include <sstream>",
    "ifstream": "#include <fstream>",
    "ofstream": "#include <fstream>",
    "iomanip": "#include <iomanip>",
    "function": "#include <functional>",
    "chrono": "#include <chrono>",
    "runtime_error": "#include <stdexcept>",
    "numeric_limits": "#include <limits>",
}


def _run_python_sandbox(code, timeout=8):
    t0 = time.perf_counter()
    py_exe = sys.executable or shutil.which("python3") or shutil.which("python") or "python3"
    with tempfile.TemporaryDirectory(prefix="biobrain_rep_") as td:
        fp = os.path.join(td, "script.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            r = subprocess.run([py_exe, fp], capture_output=True, text=True, timeout=timeout, cwd=td)
            return {
                "ok": r.returncode == 0,
                "rc": r.returncode,
                "stdout": (r.stdout or "").strip()[:3000],
                "stderr": (r.stderr or "").strip()[:3000],
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "rc": -1, "stdout": "", "stderr": "TimeoutError: execution exceeded limit", "ms": timeout * 1000.0}
        except OSError as e:
            return {"ok": False, "rc": -1, "stdout": "", "stderr": f"SandboxExecError: {e}", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def _run_cpp_sandbox(code, timeout=12):
    t0 = time.perf_counter()
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        return {"ok": False, "rc": -1, "stage": "compile", "stdout": "", "stderr": "CompilerError: neither g++ nor clang++ found on PATH", "ms": 0.0}
    with tempfile.TemporaryDirectory(prefix="biobrain_cpp_") as td:
        src = os.path.join(td, "main.cpp")
        exe = os.path.join(td, "main_bin.exe" if os.name == "nt" else "main_bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            c = subprocess.run([compiler, "-std=c++20", "-O2", "-Wall", src, "-o", exe], capture_output=True, text=True, timeout=timeout, cwd=td)
            if c.returncode != 0:
                return {"ok": False, "rc": c.returncode, "stage": "compile", "stdout": "", "stderr": (c.stderr or "").strip()[:3000], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            r = subprocess.run([exe], capture_output=True, text=True, timeout=timeout, cwd=td)
            return {"ok": r.returncode == 0, "rc": r.returncode, "stage": "run", "stdout": (r.stdout or "").strip()[:3000], "stderr": (r.stderr or "").strip()[:3000], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except subprocess.TimeoutExpired:
            return {"ok": False, "rc": -1, "stage": "timeout", "stdout": "", "stderr": "TimeoutError", "ms": timeout * 1000.0}
        except OSError as e:
            return {"ok": False, "rc": -1, "stage": "error", "stdout": "", "stderr": str(e), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def _defined_python_names(code):
    """Collect locally defined variable/function/class/arg names from Python AST for typo repair."""
    names = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
    except SyntaxError:
        pass
    return names


def _patch_python_code(code, stderr):
    """Apply deterministic AST & traceback-guided repairs to broken Python code."""
    patched = code
    notes = []

    all_lines = re.findall(r"line\s+(\d+)", stderr)
    last_ln = int(all_lines[-1]) if all_lines else 0

    # 1. Missing stdlib import or identifier typo: NameError: name 'X' is not defined
    m_name = re.search(r"NameError:\s*name\s+'([A-Za-z_][A-Za-z0-9_]*)'\s+is not defined", stderr)
    if m_name:
        sym = m_name.group(1)
        if sym in COMMON_STDLIB_IMPORTS:
            imp = COMMON_STDLIB_IMPORTS[sym]
            if imp not in patched:
                patched = imp + "\n" + patched
                notes.append(f"Added missing `{imp}`")
                return patched, notes
        # Check for close spelling typo against defined identifiers in the file
        defined = _defined_python_names(patched)
        if defined and last_ln:
            close = difflib.get_close_matches(sym, sorted(defined), n=1, cutoff=0.75)
            if close and close[0] != sym:
                lines = patched.splitlines()
                if 1 <= last_ln <= len(lines):
                    new_ln = re.sub(rf"\b{re.escape(sym)}\b", close[0], lines[last_ln - 1])
                    if new_ln != lines[last_ln - 1]:
                        lines[last_ln - 1] = new_ln
                        notes.append(f"Fixed likely identifier typo `{sym}` -> `{close[0]}` on line {last_ln}")
                        return "\n".join(lines) + "\n", notes

    # 2. Missing colon or unclosed delimiter on SyntaxError
    if "SyntaxError" in stderr and last_ln:
        ln_no = last_ln
        lines = patched.splitlines()
        if 1 <= ln_no <= len(lines):
            raw = lines[ln_no - 1]
            stripped = raw.rstrip()
            if re.match(r"^\s*(def|class|if|elif|else|for|while|try|except|finally|with|match|case)\b", stripped) and not stripped.endswith(":"):
                lines[ln_no - 1] = stripped + ":"
                notes.append(f"Added missing `:` on line {ln_no}")
                return "\n".join(lines) + "\n", notes
            for op, cl in (("(", ")"), ("[", "]"), ("{", "}")):
                if stripped.count(op) > stripped.count(cl):
                    lines[ln_no - 1] = stripped + cl * (stripped.count(op) - stripped.count(cl))
                    notes.append(f"Closed unbalanced `{op}` on line {ln_no}")
                    return "\n".join(lines) + "\n", notes

    # 3. Python 2 print statement -> print(...)
    if "Missing parentheses in call to 'print'" in stderr:
        patched = re.sub(r"(?m)^(\s*)print\s+(.+)$", r"\1print(\2)", patched)
        notes.append("Converted Python 2 `print` to `print(...)`")
        return patched, notes

    # 4. ZeroDivisionError guard on innermost offending line (supports /, //, %)
    if "ZeroDivisionError" in stderr and last_ln:
        ln_no = last_ln
        lines = patched.splitlines()
        if 1 <= ln_no <= len(lines):
            orig = lines[ln_no - 1]
            m_div = re.search(r"(//|/|%)\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?|\d+(?:\.\d+)?)", orig)
            if m_div:
                op_tok, denom = m_div.group(1), m_div.group(2)
                lines[ln_no - 1] = re.sub(
                    rf"{re.escape(op_tok)}\s*{re.escape(denom)}",
                    f"{op_tok} (({denom}) or 1)",
                    orig,
                    count=1,
                )
                notes.append(f"Guarded division by zero on `{denom}` (line {ln_no})")
                return "\n".join(lines) + "\n", notes

    # 5. KeyError -> safe .get(...) lookup on offending line
    m_key = re.search(r"KeyError:\s*(['\"][^'\"]+['\"]|\d+)", stderr)
    if m_key and last_ln:
        lines = patched.splitlines()
        if 1 <= last_ln <= len(lines):
            orig = lines[last_ln - 1]
            key_lit = m_key.group(1)
            m_sub = re.search(rf"([A-Za-z_][A-Za-z0-9_]*)\[\s*{re.escape(key_lit)}\s*\]", orig)
            if m_sub and not re.search(rf"{re.escape(m_sub.group(0))}\s*=", orig):
                var = m_sub.group(1)
                lines[last_ln - 1] = orig.replace(m_sub.group(0), f"{var}.get({key_lit})", 1)
                notes.append(f"Replaced unsafe `{m_sub.group(0)}` with `{var}.get({key_lit})` (line {last_ln})")
                return "\n".join(lines) + "\n", notes

    # 6. IndentationError normalization (tabs -> 4 spaces)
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

    # 2. Missing std:: qualifier (e.g., error: 'cout' was not declared in this scope; did you mean 'std::cout'?)
    m_std = re.search(r"'([A-Za-z_][A-Za-z0-9_]*)' was not declared in this scope;\s*did you mean 'std::\1'", stderr)
    if m_std:
        sym = m_std.group(1)
        patched = re.sub(rf"(?<!::)\b{re.escape(sym)}\b", f"std::{sym}", patched)
        notes.append(f"Qualified `{sym}` as `std::{sym}`")
        return patched, notes

    # 3. Missing semicolon before '}' or next token
    m_semi = re.search(r"main\.cpp:(\d+):\d+:\s*error:\s*expected\s*';'", stderr)
    if m_semi:
        ln_no = int(m_semi.group(1))
        lines = patched.splitlines()
        target_idx = max(0, min(len(lines) - 1, ln_no - 2 if lines[ln_no - 1].strip().startswith("}") else ln_no - 1))
        if not lines[target_idx].rstrip().endswith(";"):
            lines[target_idx] = lines[target_idx].rstrip() + ";"
            notes.append(f"Added missing `;` on line {target_idx + 1}")
            return "\n".join(lines) + "\n", notes

    # 4. Missing closing brace at EOF
    if "expected '}' at end of input" in stderr:
        patched = patched.rstrip() + "\n}\n"
        notes.append("Added missing closing `}` at EOF")
        return patched, notes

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
    """Detect if the user pasted code (fenced) asking Paul to fix/debug/repair/run it."""
    m = re.search(r"```(python3?|py|cpp|c\+\+(?:20)?|cxx|cc)?\s*\n([\s\S]+?)```", text, re.I)
    if m:
        lang = (m.group(1) or "python").lower()
        return ("cpp" if lang.startswith("c") else "python"), m.group(2).strip()
    return None, None


_VAULT_STOP = {
    "the", "and", "for", "that", "this", "what", "from", "with", "about", "our", "your",
    "vault", "document", "file", "into", "have", "does", "where", "when", "which", "are",
    "was", "were", "been", "being", "will", "would", "could", "should", "they", "them",
}


def _vault_words(text):
    return [w for w in re.findall(r"[a-z0-9_]{2,}", (text or "").lower()) if w not in _VAULT_STOP]


class FirmKnowledgeVault:
    """
    Upgrade #4: Persistent Firm Knowledge Vault (stored on Google Drive or local fallback).
    Ingests uploaded PDFs, Markdown, CSVs, JSON, TXT, and code into chunked long-term memory,
    ranked via BM25 + exact-phrase + bigram hybrid scoring, syncing directly with Hopfield CA3,
    CorticalConceptGraph, and KSM-20B-V3.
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
        tmp = f"{self.index_path}.{os.getpid()}.tmp"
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

        out_txt = os.path.join(self.vault_dir, safe + ".txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(text[:200000])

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

        for idx, ch in enumerate(chunks[:32]):
            lbl = f"Vault:{safe}#{idx + 1}"
            if cortex:
                cortex.train_predictive_pair(lbl, ch)
            if concept_graph:
                concept_graph.ingest(lbl, ch, "")
        if lang_cortex:
            lang_cortex.ingest_vault_text(safe, text)

        return {"ok": True, "filename": safe, "chars": len(text), "chunks": len(chunks)}

    def delete_doc(self, filename):
        """Delete a document cleanly from the Vault index and disk."""
        safe = re.sub(r"[^A-Za-z0-9._\-]+", "_", os.path.basename(filename or ""))
        if safe not in self.docs:
            return False
        del self.docs[safe]
        self._save_index()
        fp = os.path.join(self.vault_dir, safe + ".txt")
        try:
            if os.path.isfile(fp):
                os.remove(fp)
        except OSError:
            pass
        return True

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
        """Hybrid BM25 + exact-bigram + coverage retrieval across all persisted Vault chunks."""
        if not self.docs:
            return []
        q_list = _vault_words(question)
        if not q_list:
            return []
        q_set = set(q_list)
        q_bigrams = {f"{q_list[i]} {q_list[i+1]}" for i in range(len(q_list) - 1)}

        corpus = []  # (safe, chunk_id, chunk_text, Counter(words), doc_len)
        df = collections.Counter()
        for safe in self.docs:
            fp = os.path.join(self.vault_dir, safe + ".txt")
            if not os.path.isfile(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                for idx, i in enumerate(range(0, min(len(text), 100000), 800)):
                    ch = text[i : i + 950].strip()
                    if len(ch) < 20:
                        continue
                    words = _vault_words(ch)
                    if not words:
                        continue
                    tf = collections.Counter(words)
                    for w in tf:
                        df[w] += 1
                    corpus.append((safe, idx + 1, ch, tf, len(words)))
            except Exception:
                pass

        if not corpus:
            return []

        N = float(len(corpus))
        avgdl = sum(c[4] for c in corpus) / N
        k1, b = 1.5, 0.75
        raw_hits = []
        max_bm25 = 0.0

        for safe, cid, ch, tf, dlen in corpus:
            matched = [w for w in q_set if tf.get(w, 0) > 0]
            if not matched:
                continue
            if len(q_set) >= 3 and len(matched) < 2:
                # Single-term hit on multi-term query only allowed if rare (high IDF) or exact filename match
                if df.get(matched[0], 0) > max(1.0, 0.5 * N) and matched[0] not in safe.lower():
                    continue
            bm25 = 0.0
            for w in matched:
                f_w = float(tf[w])
                idf = math.log(1.0 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
                bm25 += idf * (f_w * (k1 + 1.0)) / (f_w + k1 * (1.0 - b + b * (dlen / max(1.0, avgdl))))
            ch_low = ch.lower()
            bigram_bonus = sum(0.35 for bg in q_bigrams if bg in ch_low)
            cov = len(matched) / float(len(q_set))
            combined = bm25 + bigram_bonus
            if combined > max_bm25:
                max_bm25 = combined
            raw_hits.append((combined, cov, safe, cid, ch))

        if not raw_hits:
            return []

        # Normalize score cleanly into [0, 1] combining relative BM25 rank + query term coverage
        denom = max(1e-6, max_bm25)
        hits = []
        for combined, cov, safe, cid, ch in raw_hits:
            norm_score = round(min(1.0, 0.55 * (combined / denom) + 0.45 * cov), 4)
            hits.append((norm_score, safe, cid, ch))
        hits.sort(key=lambda x: -x[0])
        return hits[:top_k]

    def summary(self):
        return {
            "vault_dir": self.vault_dir,
            "doc_count": len(self.docs),
            "docs": list(self.docs.values()),
        }
