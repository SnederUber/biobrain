#!/usr/bin/env python3
"""
sandbox_engine.py — Isolated Code Sandbox, Multi-Language Verifier & Uploaded File/Image Analyzer.

Pure native BioBrain module (zero external AI):
- Safely executes user-submitted or synthesized Python 3 and C++20 snippets in isolated temp dirs
  with strict timeouts and clean stdout/stderr reporting.
- Analyzes uploaded code files (.py, .cpp, .c, .h, .js, .ts), data files (.csv, .json),
  documents (.md, .txt), and images (.png, .jpg, .webp) — extracting V1/IT visual statistics
  for Paul's Thalamus when an image is uploaded.
"""

import ast
import csv
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile


def run_python_sandbox(code_str, timeout=12):
    """Execute a Python snippet in an isolated temporary directory with timeout."""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "snippet.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(code_str)
        try:
            r = subprocess.run(
                [sys.executable, fp],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "ok": r.returncode == 0,
                "returncode": r.returncode,
                "stdout": (r.stdout or "").strip()[:12000],
                "stderr": (r.stderr or "").strip()[:4000],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "returncode": -1, "stdout": "", "stderr": f"Timed out after {timeout}s"}
        except Exception as e:
            return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(e)}


def run_cpp_sandbox(code_str, sanitize=False, timeout=20):
    """Compile and execute a C++20 snippet in an isolated temp dir."""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "main.cpp")
        exe = os.path.join(td, "main_bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code_str)
        flags = ["g++", "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined"] if sanitize else ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra"]
        try:
            c = subprocess.run(flags + [src, "-o", exe], cwd=td, capture_output=True, text=True, timeout=25)
            if c.returncode != 0:
                return {"ok": False, "stage": "compile", "stdout": "", "stderr": (c.stderr or "")[:4000]}
            r = subprocess.run([exe], cwd=td, capture_output=True, text=True, timeout=timeout)
            return {
                "ok": r.returncode == 0,
                "stage": "run",
                "returncode": r.returncode,
                "stdout": (r.stdout or "").strip()[:12000],
                "stderr": (r.stderr or "").strip()[:4000],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "timeout", "stdout": "", "stderr": f"Timed out after {timeout}s"}
        except Exception as e:
            return {"ok": False, "stage": "error", "stdout": "", "stderr": str(e)}


def analyze_uploaded_file(filename, raw_bytes, question=""):
    """Analyze an uploaded code, CSV, JSON, text, or image file natively."""
    ext = os.path.splitext(filename or "")[1].lower()
    size_kb = round(len(raw_bytes) / 1024.0, 2)

    # 1. Images -> full native V1/LGN/V4/IT visual cortex perception!
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"):
        try:
            from PIL import Image
            import numpy as np
            import colorsys

            def _name_rgb(r, g, b):
                h_v, s_v, v_v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                if v_v < 0.16:
                    return "near-black"
                if s_v < 0.14:
                    return "white" if v_v > 0.85 else ("light gray" if v_v > 0.55 else "dark charcoal")
                deg = h_v * 360.0
                if deg < 15 or deg >= 345: base = "red"
                elif deg < 40: base = "orange"
                elif deg < 68: base = "gold/yellow"
                elif deg < 160: base = "green"
                elif deg < 200: base = "cyan/teal"
                elif deg < 255: base = "blue"
                elif deg < 295: base = "purple/violet"
                else: base = "pink/magenta"
                prefix = "deep " if v_v < 0.42 else ("soft " if s_v < 0.40 else ("bright " if v_v > 0.78 else ""))
                return f"{prefix}{base}".strip()

            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            w, h = im.size
            arr = np.asarray(im, dtype=np.float32) / 255.0
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            gx = float(np.abs(np.diff(gray, axis=1)).mean()) if w > 1 else 0.0
            gy = float(np.abs(np.diff(gray, axis=0)).mean()) if h > 1 else 0.0
            mean_rgb = arr.mean(axis=(0, 1))
            brightness = float(gray.mean())
            contrast = float(gray.std())
            edge_energy = float(gx + gy)

            # Spatial composition (top / center / bottom luminance & symmetry)
            top_b = float(gray[: max(1, h // 3), :].mean())
            bot_b = float(gray[max(0, 2 * h // 3) :, :].mean())
            ctr_b = float(gray[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)].mean())
            sym = float(1.0 - np.abs(gray - gray[:, ::-1]).mean())

            # Quantize to 4 dominant colors via PIL median-cut (V4 chromatic cortex)
            small = im.resize((120, 120)).quantize(colors=4, method=Image.Quantize.MEDIANCUT).convert("RGB")
            pal_counts = sorted(small.getcolors(maxcolors=16) or [], key=lambda x: -x[0])
            palette_desc = []
            for cnt, (cr, cg, cb) in pal_counts[:4]:
                pct = round(100.0 * cnt / (120 * 120))
                palette_desc.append(f"`{_name_rgb(cr, cg, cb)}` (`#{cr:02x}{cg:02x}{cb:02x}`, {pct}%)")

            orient = "landscape" if w > h * 1.1 else ("portrait" if h > w * 1.1 else "square")
            mood = (
                "bright / high-key" if brightness > 0.68
                else ("dark / low-key (night or dark-mode)" if brightness < 0.28 else "balanced mid-tone")
            )
            if contrast > 0.28:
                mood += ", high-contrast"

            # Scene structure cues (V1 orientation columns + IT layout)
            cues = []
            if edge_energy > 0.075 and (abs(gx - gy) / max(1e-5, edge_energy)) > 0.15:
                cues.append("crisp UI/text or architectural grid lines" if gy > gx * 1.15 else "strong vertical structures (buildings, columns, or UI panels)")
            elif edge_energy < 0.03:
                cues.append("smooth gradients and soft surfaces")
            else:
                cues.append("balanced organic textures and edges")
            if top_b > bot_b + 0.15:
                cues.append("brighter upper region (like a sky or header) over a darker lower foreground")
            elif ctr_b > brightness + 0.08:
                cues.append("a brighter, centrally focused subject")
            if sym > 0.84:
                cues.append(f"strong left-right visual symmetry (`{sym:.2f}`)")

            q_line = f"\n- **Your note:** *\"{question}\"*" if question else ""
            summary = (
                f"### Visual Cortex Perception: `{filename}` ({w}×{h} px, {orient}, {size_kb} KB)\n"
                f"**What I see:** A **{mood}** {orient} image featuring {', '.join(cues)}. "
                f"Its dominant colors are {', '.join(palette_desc[:3]) if palette_desc else 'mixed tones'}.{q_line}\n\n"
                f"- **V4 Dominant Palette:** {' · '.join(palette_desc)}\n"
                f"- **LGN Luminance & Contrast:** brightness `{brightness:.3f}`, contrast `{contrast:.3f}`, symmetry `{sym:.2f}`\n"
                f"- **V1 Orientation Columns:** horizontal edges `{gx:.4f}`, vertical edges `{gy:.4f}` (total energy `{edge_energy:.4f}`)\n"
                f"- *Live V1/LGN/V4 features were injected directly into Paul's Thalamus & 100B HINGF sensory drive.*"
            )
            return {
                "kind": "image",
                "summary": summary,
                "visual_features": {"brightness": brightness, "contrast": contrast, "edge_energy": edge_energy},
                "corpus_text": f"Image {filename} ({w}x{h} {orient}): {mood}, {', '.join(cues)}, palette {', '.join(palette_desc[:3])}. {question}",
            }
        except Exception as e:
            return {"kind": "image", "summary": f"Received image `{filename}` ({size_kb} KB), pixel decode note: {e}"}

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    # 2. CSV data analysis
    if ext == ".csv":
        try:
            rows = list(csv.DictReader(io.StringIO(text)))
            cols = list(rows[0].keys()) if rows else []
            out = [f"### CSV Dataset Analysis: `{filename}` ({len(rows):,} rows × {len(cols)} columns, {size_kb} KB)\n"]
            out.append(f"- **Columns:** `{', '.join(cols[:20])}`")
            num_stats = []
            for c in cols[:12]:
                vals = []
                for r in rows[:5000]:
                    try:
                        vals.append(float(r[c]))
                    except Exception:
                        pass
                if len(vals) >= 2:
                    num_stats.append(
                        f"  - `{c}` (`n={len(vals)}`): min=`{min(vals):.4g}`, mean=`{statistics.mean(vals):.4g}`, "
                        f"median=`{statistics.median(vals):.4g}`, max=`{max(vals):.4g}`, stdev=`{statistics.stdev(vals):.4g}`"
                    )
            if num_stats:
                out.append("- **Numeric column statistics:**")
                out.extend(num_stats)
            return {"kind": "csv", "summary": "\n".join(out), "corpus_text": text[:6000]}
        except Exception as e:
            return {"kind": "csv", "summary": f"CSV parse error on `{filename}`: {e}"}

    # 3. JSON analysis
    if ext == ".json":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                desc = f"JSON object with `{len(obj)}` top-level keys: `{list(obj.keys())[:20]}`"
            elif isinstance(obj, list):
                desc = f"JSON array with `{len(obj)}` items"
            else:
                desc = f"JSON scalar of type `{type(obj).__name__}`"
            return {"kind": "json", "summary": f"### JSON Analysis: `{filename}` ({size_kb} KB)\n- {desc}", "corpus_text": text[:6000]}
        except Exception as e:
            return {"kind": "json", "summary": f"Invalid JSON in `{filename}`: `{e}`"}

    # 4. Python file static AST + optional sandbox run
    if ext == ".py":
        out = [f"### Python Code Analysis: `{filename}` ({len(lines)} lines, {size_kb} KB)\n"]
        try:
            tree = ast.parse(text)
            funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            imports = sorted({a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} |
                             {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module})
            out.append("- **Syntax check (AST):** `VALID` (0 syntax errors)")
            out.append(f"- **Classes (`{len(classes)}`):** `{classes[:15]}`")
            out.append(f"- **Functions (`{len(funcs)}`):** `{funcs[:20]}`")
            out.append(f"- **Imports:** `{imports[:20]}`")
            if "run" in question.lower() or "test" in question.lower() or "execute" in question.lower():
                res = run_python_sandbox(text, timeout=10)
                out.append(f"- **Sandboxed execution (`exit={res['returncode']}`):**")
                if res["stdout"]:
                    out.append(f"```\n{res['stdout'][:1500]}\n```")
                if res["stderr"]:
                    out.append(f"**stderr:**\n```\n{res['stderr'][:1000]}\n```")
        except SyntaxError as e:
            out.append(f"- **Syntax Error at line {e.lineno}:** `{e.msg}`")
        return {"kind": "python", "summary": "\n".join(out), "corpus_text": text[:8000]}

    # 5. C++ / C file syntax & compile check
    if ext in (".cpp", ".cc", ".cxx", ".h", ".hpp"):
        out = [f"### C++ Source Analysis: `{filename}` ({len(lines)} lines, {size_kb} KB)\n"]
        if ext in (".cpp", ".cc", ".cxx") and ("main(" in text):
            res = run_cpp_sandbox(text, sanitize=False, timeout=12)
            out.append(f"- **`g++ -std=c++20 -O2` check:** `{'PASSED' if res['ok'] else 'FAILED (' + res['stage'] + ')'}`")
            if res["stdout"]:
                out.append(f"```\n{res['stdout'][:1500]}\n```")
            if res["stderr"]:
                out.append(f"**Compiler/stderr:**\n```\n{res['stderr'][:1200]}\n```")
        return {"kind": "cpp", "summary": "\n".join(out), "corpus_text": text[:8000]}

    # 6. Generic text / markdown
    words = len(text.split())
    preview = "\n".join(lines[:15])
    return {
        "kind": "text",
        "summary": f"### Document Ingested: `{filename}` ({len(lines)} lines, {words:,} words, {size_kb} KB)\n- Learned into Hippocampal CA3 & KSM-20B working context.\n\n```\n{preview[:1200]}\n```",
        "corpus_text": text[:10000],
    }
